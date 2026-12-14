"""One command for the Qwen 9B MuSc reviews and paired 9B/27B MVTec v0 test."""

import argparse
import json
import multiprocessing
import os
from datetime import datetime
from pathlib import Path

import run_mask_review as review
from score_localization import load_reference_locations
from score_mask_review import index_rows, match_labels, read_rows, write_json
from suite_report import write_report
from zero_shot import PROMPTS, image_samples, run_zero_shot


MODEL_9B = Path("/home/yz/xxy/data/checkpoints/qwen/Qwen3.5-9B")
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
    if args.model_9b.resolve() == args.model_27b.resolve():
        raise SystemExit("Choose different 9B and 27B checkpoints.")
    if not has_weights(args.model_27b):
        raise SystemExit(f"Missing 27B config or weights: {args.model_27b}")
    if args.download_9b and not has_weights(args.model_9b):
        try:
            from modelscope import snapshot_download
        except ImportError:
            raise SystemExit("The 9B download requires ModelScope. Run python -m pip install modelscope") from None
        print(f"Downloading Qwen/Qwen3.5-9B to {args.model_9b}", flush=True)
        snapshot_download("Qwen/Qwen3.5-9B", local_dir=str(args.model_9b))
    if not has_weights(args.model_9b):
        raise SystemExit(f"Missing 9B config or weights: {args.model_9b}. Use --download-9b for ModelScope.")


def run_reviews(args, model, rows, labels, references, out_dir):
    classified = None
    reports = {}
    for mode, style in MODES:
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


def worker(args, tag, images, rows=None, labels=None):
    # Set visibility before importing vLLM. Each model lives in its own process.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)
    args.tensor_parallel_size = len(args.gpus)
    args.model_path = args.model_9b if tag == "9b" else args.model_27b
    out_dir = args.out_dir / tag
    if tag == "9b":
        references = load_reference_locations(
            index_rows(rows), labels, args.data_root, args.ground_truth_root
        )
    model = review.load_model(args, image_limit=2 if tag == "9b" else 1)
    run_zero_shot(args, model, images, out_dir / "zero_shot_v0")
    if tag == "9b":
        run_reviews(args, model, rows, labels, references, out_dir)


def run_workers(args, images, rows, labels):
    spawn = multiprocessing.get_context("spawn")
    # Wait for the first process to release its model and KV cache before loading 27B.
    for tag, extra in (("9b", (rows, labels)), ("27b", ())):
        job = spawn.Process(name=f"Qwen-{tag}", target=worker, args=(args, tag, images, *extra))
        job.start()
        job.join()
        if job.exitcode != 0:
            raise SystemExit(f"Failed: {job.name}. Completed outputs remain in {args.out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    review.add_data_arguments(parser)
    parser.add_argument("--model-9b", type=Path, default=MODEL_9B)
    parser.add_argument("--model-27b", type=Path, default=review.DEFAULT_MODEL)
    parser.add_argument("--download-9b", action="store_true",
                        help="Download missing Qwen3.5-9B files from ModelScope")
    parser.add_argument("--gpus", type=review.gpu_list, required=True,
                        help="Shared GPU indices, e.g. 2,3. Models run sequentially.")
    parser.add_argument("--out-dir", type=Path, help="New run directory, default qwen/outputs/compare_<timestamp>")
    args = parser.parse_args()
    args.input = args.input or args.data_root / "question_musc.jsonl"
    rows = read_rows(args.input)[:args.limit]
    images = image_samples(rows)
    labels = match_labels(index_rows(rows), read_rows(args.labels), allow_subset=args.limit is not None)
    check_models(args)
    if args.out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.out_dir = Path(__file__).resolve().parent / "outputs" / f"compare_{stamp}"
    if args.out_dir.exists():
        parser.error(f"Output directory already exists: {args.out_dir}. Choose a new directory.")
    args.out_dir.mkdir(parents=True)
    print(f"Run: {args.out_dir} | {len(images)} images, {len(rows)} masks", flush=True)
    print(f"9B then 27B on GPUs: {','.join(args.gpus)}", flush=True)
    write_json(args.out_dir / "run.json", {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "prompts_v0": {name: PROMPTS[name] for name in sorted({r["subset"] for r in images})},
    })
    run_workers(args, images, rows, labels)
    write_report(args.out_dir)


if __name__ == "__main__":
    main()
