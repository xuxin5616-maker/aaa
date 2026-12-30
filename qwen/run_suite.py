"""Compare local Qwen checkpoints on MVTec v0 and MuSc mask review."""

import argparse
import json
import multiprocessing
import os
from itertools import count
from pathlib import Path

import run_mask_review as review
from four_class import four_class_metrics, write_four_class, write_overall_matrices
from score_localization import load_reference_locations
from score_mask_review import index_rows, match_labels, read_rows, write_json
from suite_report import write_report
from zero_shot import PROMPTS, image_samples, run_zero_shot


CHECKPOINTS = Path("/home/yz/xxy/data/checkpoints/qwen")
MODELS = {
    "7b": CHECKPOINTS / "Qwen2.5-VL-7B-Instruct",
    "8b": CHECKPOINTS / "Qwen3-VL-8B-Instruct-FP8",
    "9b": CHECKPOINTS / "Qwen3.5-9B",
    "27b": review.DEFAULT_MODEL,
}
DIRECT_BBOX_MODES = (("none", "direct"), ("bbox", "direct"))
MODES = DIRECT_BBOX_MODES + (("grid", "direct"), ("bbox", "two-stage"), ("grid", "two-stage"))
OUTPUTS = Path(__file__).resolve().parent / "outputs"


def run_name(args):
    models = "_".join(args.models)
    if args.four_class_bbox:
        name = f"mvtec_musc_4class_vs_4class_with_bbox_{models}"
    elif args.four_class_only:
        name = f"mvtec_musc_4class_{models}"
    else:
        name = f"mvtec_zero_shot_v0_{models}_musc_review_{'_'.join(args.review_models)}"
    if args.limit is not None:
        name += f"_limit{args.limit}"
    return name


def create_run_dir(args):
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True)
        return args.out_dir
    name = run_name(args)
    for version in count(1):
        path = OUTPUTS / (name if version == 1 else f"{name}_v{version}")
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            continue
        return path


def has_weights(path):
    if not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        return bool(shards) and all((path / shard).is_file() for shard in shards)
    return (path / "model.safetensors").is_file()


def check_models(args):
    paths = {tag: getattr(args, f"model_{tag}") for tag in args.models}
    if len({path.resolve() for path in paths.values()}) != len(args.models):
        raise SystemExit("Choose distinct models and checkpoint paths.")
    if args.download_9b and "9b" in paths and not has_weights(args.model_9b):
        try:
            from modelscope import snapshot_download
        except ImportError:
            raise SystemExit("The 9B download requires ModelScope. Run python -m pip install modelscope") from None
        print(f"Downloading Qwen/Qwen3.5-9B to {args.model_9b}", flush=True)
        snapshot_download("Qwen/Qwen3.5-9B", local_dir=str(args.model_9b))
    missing = [f"{tag.upper()}: {path}" for tag, path in paths.items() if not has_weights(path)]
    if missing:
        raise SystemExit("Missing model config or weights:\n" + "\n".join(missing))


def reuse_classification(args, tag, rows):
    """Only reuse completed, matching one-letter predictions from an explicit run."""
    path = args.reuse / tag / "shuffled" / "qwen_mvtec_musc_predictions.json"
    if not path.is_file():
        return None
    config = json.loads((args.reuse / "run.json").read_text(encoding="utf-8"))
    if (config.get(f"model_{tag}") != str(getattr(args, f"model_{tag}"))
            or config.get("data_root") != str(args.data_root)
            or config.get("shuffle_seed") != args.shuffle_seed):
        raise ValueError(f"Model, data root or shuffle seed differs in {path}")
    previous = index_rows(read_rows(path))
    samples = index_rows(rows)
    if previous.keys() != samples.keys():
        raise ValueError(f"Sample keys differ in {path}")
    for key, row in samples.items():
        cached = previous[key]
        choices = review.choice_order(row, args.shuffle_seed)
        expected_map = {letter: review.CLASS_LABELS[code] for letter, code in choices.items()}
        answer = choices.get(review.parse_answer(cached["raw_ans"]), "INVALID")
        if (cached["image"] != row["image"] or cached["choice_map"] != expected_map
                or cached["ans"] != answer):
            raise ValueError(f"Incompatible prediction at {key} in {path}")
    print(f"Reusing {len(rows)} classification predictions from {path}", flush=True)
    return [previous[key] for key in samples]


def run_reviews(args, model, rows, labels, references, out_dir, classified=None):
    reports = {}
    modes = MODES[:1] if args.four_class_only else MODES
    if args.four_class_bbox:
        modes = DIRECT_BBOX_MODES
    for mode, style in modes:
        args.localization, args.question_style = mode, style
        reuse = style == "two-stage"
        if mode == "none" and classified is not None:
            batch_rows = classified
        else:
            # Direct BBox always gets a fresh request, never the first experiment's answer.
            batch_rows = [row.copy() for row in (classified if reuse else rows)]
            review.run_model(args, batch_rows, model, reuse_classification=reuse)
        if mode == "none":
            classified = batch_rows
        name = review.review_name(args)
        if args.four_class_bbox:
            write_json(out_dir / name / "qwen_mvtec_musc_predictions.json", batch_rows)
            metrics = four_class_metrics(index_rows(batch_rows), labels)
            reports[name] = metrics["confusion_matrix"]
            if metrics["invalid_answers"]:
                print(f"{out_dir.name}/{name}: {metrics['invalid_answers']} invalid answers "
                      "excluded from the 4x4 matrix.", flush=True)
            continue
        reports[name] = review.save_review(
            args, index_rows(batch_rows), labels, references, out_dir / name
        )
    write_json(out_dir / "reviews.json", reports)


def worker(args, tag, images, rows=None, labels=None, references=None, classified=None):
    # Set visibility before importing vLLM. Each model lives in its own process.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)
    args.tensor_parallel_size = len(args.gpus)
    args.model_path = getattr(args, f"model_{tag}")
    # An older suite process may still be spawning the next model during an update.
    args.four_class_bbox = getattr(args, "four_class_bbox", False)
    out_dir = args.out_dir / tag
    model = review.load_model(args, image_limit=2 if rows is not None else 1)
    if not (args.four_class_only or args.four_class_bbox):
        run_zero_shot(args, model, images, out_dir / "zero_shot_v0")
    if rows is not None:
        run_reviews(args, model, rows, labels, references, out_dir, classified)


def run_workers(args, images, rows, labels):
    spawn = multiprocessing.get_context("spawn")
    # Compute the ground-truth boxes once for the whole comparison.
    references = None
    if not args.review_only:
        references = load_reference_locations(
            index_rows(rows), labels, args.data_root, args.ground_truth_root
        )
    # Validate any cached responses before loading the first model.
    cached = {}
    if args.reuse is not None:
        cached = {tag: reuse_classification(args, tag, rows) for tag in args.review_models}
    # Each process releases its weights and KV cache before the next model starts.
    for tag in args.models:
        extra = (rows, labels, references, cached.get(tag)) if tag in args.review_models else ()
        job = spawn.Process(name=f"Qwen-{tag}", target=worker, args=(args, tag, images, *extra))
        job.start()
        job.join()
        if job.exitcode != 0:
            raise SystemExit(f"Failed: {job.name}. Completed outputs remain in {args.out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    review.add_data_arguments(parser)
    parser.add_argument("--models", nargs="+", type=str.lower, choices=tuple(MODELS),
                        help="Run all tasks for each specified model, e.g. --models 7b 8b 9b. "
                             "Omit to keep the original 9B suite plus 27B zero-shot test.")
    for tag, path in MODELS.items():
        parser.add_argument(f"--model-{tag}", type=Path, default=path,
                            help=f"Local {tag.upper()} checkpoint (default: {path})")
    parser.add_argument("--download-9b", action="store_true",
                        help="Download missing Qwen3.5-9B files from ModelScope")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--gpus", type=review.gpu_list,
                        help="Shared GPU indices, e.g. 2,3. Models run sequentially.")
    action.add_argument("--summarize", type=Path, metavar="RUN_DIR",
                        help="Rebuild the previous run's four-class tables without GPUs")
    action.add_argument("--visualize", type=Path, metavar="RUN_DIR",
                        help="Render triptychs from saved --four-class-bbox predictions without GPUs")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--four-class-only", action="store_true",
                       help="Run just the original image + mask A/B/C/D task, without zero-shot or localization")
    scope.add_argument("--four-class-bbox", action="store_true",
                       help="Compare classification alone with single-turn classification + BBox. "
                            "Default models: 7b 8b 9b 27b. Report only overall 4x4 matrices.")
    parser.add_argument("--reuse", type=Path, metavar="RUN_DIR",
                        help="Reuse matching classification-only predictions in --four-class-bbox")
    parser.add_argument("--out-dir", type=Path,
                        help="New directory. Defaults to dataset, task and models under qwen/outputs, "
                             "with _v2, _v3, etc. for repeated experiments.")
    args = parser.parse_args()
    if args.reuse is not None and (not args.four_class_bbox or args.gpus is None
                                  or not (args.reuse / "run.json").is_file()):
        parser.error("--reuse requires --four-class-bbox, --gpus and a prior suite directory with run.json")
    if args.visualize is not None:
        from bbox_gallery import render_run
        render_run(args.visualize)
        return
    if args.summarize is not None:
        config = args.summarize / "run.json"
        run = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
        if run.get("four_class_bbox"):
            write_overall_matrices(args.summarize, run["models"])
        else:
            write_four_class(args.summarize)
        return
    args.review_only = args.four_class_only or args.four_class_bbox
    if args.four_class_bbox and args.models is None:
        args.models = ["7b", "8b", "9b", "27b"]
    if args.four_class_only and args.models is None:
        args.models = ["7b", "8b", "9b"]
    args.review_models = args.models or ["9b"]
    args.models = args.models or ["9b", "27b"]
    args.input = args.input or args.data_root / "question_musc.jsonl"
    rows = read_rows(args.input)[:args.limit]
    images = [] if args.review_only else image_samples(rows)
    labels = match_labels(index_rows(rows), read_rows(args.labels), allow_subset=args.limit is not None)
    check_models(args)
    try:
        args.out_dir = create_run_dir(args)
    except FileExistsError:
        parser.error(f"Output directory already exists: {args.out_dir}. Choose a new directory.")
    print(f"Run: {args.out_dir} | {len({r['origin_path'] for r in rows})} images, {len(rows)} masks", flush=True)
    print(f"Models: {' -> '.join(args.models)} | GPUs: {','.join(args.gpus)}", flush=True)
    write_json(args.out_dir / "run.json", {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "prompts_v0": {name: PROMPTS[name] for name in sorted({r["subset"] for r in images})},
    })
    run_workers(args, images, rows, labels)
    if args.four_class_bbox:
        write_overall_matrices(args.out_dir, args.models)
        # Load only saved predictions after the last model worker releases its GPUs.
        from bbox_gallery import render_run
        render_run(args.out_dir)
    else:
        write_report(args.out_dir, args.models, args.review_models, labels, four_class_only=args.four_class_only)


if __name__ == "__main__":
    main()
