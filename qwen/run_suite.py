"""Compare local Qwen checkpoints on MVTec v0 and MuSc mask review."""

import argparse
import json
import multiprocessing
import os
from datetime import datetime
from pathlib import Path

import run_mask_review as review
from four_class import write_four_class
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
MODES = (("none", "direct"), ("bbox", "direct"), ("grid", "direct"),
         ("bbox", "two-stage"), ("grid", "two-stage"))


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


def run_reviews(args, model, rows, labels, references, out_dir):
    classified = None
    reports = {}
    for mode, style in (MODES[:1] if args.four_class_only else MODES):
        args.localization, args.question_style = mode, style
        reuse = style == "two-stage"
        # Keep independent prediction and visualization fields for each experiment.
        batch_rows = [row.copy() for row in (classified if reuse else rows)]
        review.run_model(args, batch_rows, model, reuse_classification=reuse)
        if mode == "none":
            classified = batch_rows
        name = review.review_name(args)
        reports[name] = review.save_review(
            args, index_rows(batch_rows), labels, references, out_dir / name
        )
    write_json(out_dir / "reviews.json", reports)


def worker(args, tag, images, rows=None, labels=None, references=None):
    # Set visibility before importing vLLM. Each model lives in its own process.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)
    args.tensor_parallel_size = len(args.gpus)
    args.model_path = getattr(args, f"model_{tag}")
    out_dir = args.out_dir / tag
    model = review.load_model(args, image_limit=2 if rows is not None else 1)
    if not args.four_class_only:
        run_zero_shot(args, model, images, out_dir / "zero_shot_v0")
    if rows is not None:
        run_reviews(args, model, rows, labels, references, out_dir)


def run_workers(args, images, rows, labels):
    spawn = multiprocessing.get_context("spawn")
    # Compute the ground-truth boxes once for the whole comparison.
    references = None
    if not args.four_class_only:
        references = load_reference_locations(
            index_rows(rows), labels, args.data_root, args.ground_truth_root
        )
    # Each process releases its weights and KV cache before the next model starts.
    for tag in args.models:
        extra = (rows, labels, references) if tag in args.review_models else ()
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
                        help="Rebuild four-class tables from a previous mask_review_comparison.csv without GPUs")
    parser.add_argument("--four-class-only", action="store_true",
                        help="Run just the original image + mask A/B/C/D task, without zero-shot or localization")
    parser.add_argument("--out-dir", type=Path, help="New run directory, default qwen/outputs/compare_<timestamp>")
    args = parser.parse_args()
    if args.summarize is not None:
        write_four_class(args.summarize)
        return
    if args.four_class_only and args.models is None:
        args.models = ["7b", "8b", "9b"]
    args.review_models = args.models or ["9b"]
    args.models = args.models or ["9b", "27b"]
    args.input = args.input or args.data_root / "question_musc.jsonl"
    rows = read_rows(args.input)[:args.limit]
    images = [] if args.four_class_only else image_samples(rows)
    labels = match_labels(index_rows(rows), read_rows(args.labels), allow_subset=args.limit is not None)
    check_models(args)
    if args.out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.out_dir = Path(__file__).resolve().parent / "outputs" / f"compare_{stamp}"
    if args.out_dir.exists():
        parser.error(f"Output directory already exists: {args.out_dir}. Choose a new directory.")
    args.out_dir.mkdir(parents=True)
    print(f"Run: {args.out_dir} | {len({r['origin_path'] for r in rows})} images, {len(rows)} masks", flush=True)
    print(f"Models: {' -> '.join(args.models)} | GPUs: {','.join(args.gpus)}", flush=True)
    write_json(args.out_dir / "run.json", {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "prompts_v0": {name: PROMPTS[name] for name in sorted({r["subset"] for r in images})},
    })
    run_workers(args, images, rows, labels)
    write_report(args.out_dir, args.models, args.review_models, labels, four_class_only=args.four_class_only)


if __name__ == "__main__":
    main()
