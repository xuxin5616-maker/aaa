"""Sequential single-GPU VisA LoRA training and paired MVTec evaluation."""

import argparse
import json
import os
import random
import subprocess
import sys
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from run_mask_review import DATA_ROOT
from run_suite import MODELS, OUTPUTS, has_weights
from score_mask_review import DEFAULT_LABELS, index_rows, match_labels, read_rows, write_json
from sft_data import ROOT


HERE = Path(__file__).resolve().parent
SEED = 42
SIZES = {"smoke": (16, 4, 8), "pilot": (1024, 128, 300), "full": (None, None, None)}
SWIFT = [os.environ.get("SFT_PYTHON", sys.executable), "-m", "swift.cli.main"]


def run(*command):
    command = list(map(str, command))
    print("\n+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def new_directory(name):
    for v in count(1):
        path = OUTPUTS / (name if v == 1 else f"{name}_v{v}")
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            continue
        return path


def prepare(root, sizes):
    train_size, val_size, test_size = sizes
    data = root / "data"
    limits = ["--limit", train_size, "--val-limit", val_size] if train_size else []
    run(sys.executable, HERE / "sft_data.py", "--data-root", ROOT, "--out-dir", data,
        "--seed", SEED, *limits)
    # Freeze one MVTec subset for every model, task and checkpoint. Never pass
    # this file or the MVTec labels to the training command.
    rows = read_rows(DATA_ROOT / "question_musc.jsonl")
    match_labels(index_rows(rows), read_rows(DEFAULT_LABELS))
    if test_size:
        rows = random.Random(SEED).sample(rows, test_size)
    write_json(data / "mvtec_test.json", rows)
    return data


def train(model, data, task, folder, previous=None):
    # --adapters resumes the parameters but starts a new optimizer and epoch.
    init = ["--adapters", previous] if previous else []
    run(*SWIFT, "sft", "--model", model, "--tuner_type", "lora", *init,
        "--dataset", data / f"train_{task}.jsonl", "--val_dataset", data / f"val_{task}.jsonl",
        "--output_dir", folder, "--add_version", "false", "--seed", SEED,
        "--torch_dtype", "bfloat16", "--bf16", "true", "--attn_impl", "sdpa", "--gradient_checkpointing", "true",
        "--target_modules", "all-linear", "--freeze_vit", "true", "--freeze_aligner", "true",
        "--lora_rank", 16, "--lora_alpha", 32, "--learning_rate", "5e-5" if previous else "1e-4",
        "--num_train_epochs", 1, "--per_device_train_batch_size", 1,
        "--per_device_eval_batch_size", 1, "--gradient_accumulation_steps", 8,
        "--max_length", 2048, "--max_pixels", 401408, "--eval_strategy", "epoch",
        "--save_strategy", "epoch", "--save_only_model", "true", "--save_total_limit", 1,
        "--logging_steps", 5, "--report_to", "none")
    checkpoints = [p.parent for p in folder.glob("checkpoint-*/adapter_config.json")]
    if len(checkpoints) != 1 or not any(checkpoints[0].glob("adapter_model.*")):
        raise RuntimeError(f"Expected one completed LoRA checkpoint in {folder}")
    return checkpoints[0]


def evaluate(model, data, task, output, test_size):
    limit = ["--limit", test_size] if test_size else []
    run(sys.executable, "-u", HERE / "run_mask_review.py", "--model-path", model,
        "--input", data / "mvtec_test.json", "--out-dir", output,
        "--tensor-parallel-size", 1, "--batch-size", 2, "--low-memory",
        "--shuffle-seed", SEED, "--question-style", "direct", "--no-visualizations",
        "--localization", "bbox" if task == "bbox" else "none", *limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=("7b", "9b"), nargs="+", default=["7b", "9b"])
    parser.add_argument("--size", choices=SIZES, default="pilot", help="Default 1024 train / 128 val / 300 test")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("Choose each model only once")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    for tag in args.models:
        if not has_weights(MODELS[tag]):
            parser.error(f"Missing model weights: {MODELS[tag]}")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("CUDA GPU 2 with BF16 support is required")
    print(f"GPU 2 -> cuda:0 ({torch.cuda.get_device_name(0)})", flush=True)
    sizes = SIZES[args.size]
    root = new_directory(f"visa_lora_to_mvtec_4class_then_bbox_{'_'.join(args.models)}_{args.size}")
    print(f"Run: {root}", flush=True)
    data = prepare(root, sizes)
    write_json(root / "run.json", {
        "models": {t: str(MODELS[t]) for t in args.models}, "gpu": 2, "seed": SEED,
        "size": args.size, "test_samples": len(read_rows(data / "mvtec_test.json")),
        "split": json.loads((data / "split.json").read_text(encoding="utf-8")),
        "stages": ["class", "bbox"], "epochs_per_stage": 1,
    })
    completed = []
    for tag in args.models:
        model, dest = MODELS[tag], root / tag
        previous = None
        for number, task in enumerate(("class", "bbox"), 1):
            stage = dest / f"stage{number}"
            evaluate(model, data, task, dest / "base" / task, sizes[2])
            previous = train(model, data, task, stage / "lora", previous)
            # Keep adapters, but only one temporary merged vLLM checkpoint at a time.
            with TemporaryDirectory(dir=stage) as tmp:
                merged = Path(tmp) / "merged"
                run(*SWIFT, "export", "--model", model, "--adapters", previous,
                    "--merge_lora", "true", "--output_dir", merged)
                evaluate(merged, data, task, stage / task, sizes[2])
        completed.append(tag)
        limit = ["--limit", sizes[2]] if sizes[2] else []
        run(sys.executable, HERE / "sft_report.py", "--root", root, "--models", *completed, *limit)
        print(f"Comparison: {root / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
