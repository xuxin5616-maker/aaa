"""VisA LoRA training and paired MVTec evaluation, one GPU per model."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from functools import partial
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from run_mask_review import DATA_ROOT, choice_order, gpu_list
from run_suite import MODELS, OUTPUTS, has_weights
from score_mask_review import CLASS_LABELS, DEFAULT_LABELS, index_rows, match_labels, read_rows, write_json
from sft_data import ROOT
from sft_report import read_evaluation


HERE = Path(__file__).resolve().parent
SEED = 42
SIZES = {"smoke": (16, 4, 8), "pilot": (1024, 128, 300), "full": (None, None, None)}
SWIFT = [os.environ.get("SFT_PYTHON", sys.executable), "-m", "swift.cli.main"]


def run(*command, env=None, log=None):
    command = list(map(str, command))
    print("\n+", " ".join(command), file=log, flush=True)
    subprocess.run(command, check=True, env=env, stdout=log, stderr=subprocess.STDOUT if log else None)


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


def reuse_baselines(source, root, tags, test_size):
    """Copy only complete, verifiable base evaluations into a fresh run."""
    config = json.loads((source / "run.json").read_text(encoding="utf-8"))
    if config.get("seed") != SEED or any(config["models"].get(t) != str(MODELS[t]) for t in tags):
        raise ValueError(f"Different base models or choice seed in {source}")
    test = read_rows(root / "data/mvtec_test.json")
    if test != read_rows(source / "data/mvtec_test.json"):
        raise ValueError(f"Different MVTec test set in {source}. Check --size or omit --reuse-base.")
    cohort = {}
    for key, row in index_rows(test).items():
        choices = choice_order(row, SEED)
        cohort[key] = (row["image"], {k: CLASS_LABELS[v] for k, v in choices.items()})
    labels = read_rows(DEFAULT_LABELS)
    reused = []
    for tag in tags:
        for task in ("class", "bbox"):
            rel = Path(tag) / "base" / task
            if not (source / rel).is_dir():
                continue
            try:
                read_evaluation(source / rel, task, labels, test_size, cohort)
            except (FileNotFoundError, ValueError, KeyError, TypeError) as error:
                print(f"Recomputing {rel}: {error}", flush=True)
                continue
            (root / rel).mkdir(parents=True)
            for file in ("qwen_mvtec_musc_predictions.json", "qwen_mvtec_musc_metrics.json"):
                shutil.copyfile(source / rel / file, root / rel / file)
            print(f"Reused verified baseline: {source / rel}", flush=True)
            reused.append(str(rel))
    return reused


def train(execute, model, data, task, folder, previous=None):
    # --adapters resumes the parameters but starts a new optimizer and epoch.
    init = ["--adapters", previous] if previous else []
    execute(*SWIFT, "sft", "--model", model, "--tuner_type", "lora", *init,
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


def evaluate(execute, model, data, task, output, test_size):
    limit = ["--limit", test_size] if test_size else []
    execute(sys.executable, "-u", HERE / "run_mask_review.py", "--model-path", model,
        "--input", data / "mvtec_test.json", "--out-dir", output,
        "--tensor-parallel-size", 1, "--batch-size", 2, "--low-memory",
        "--shuffle-seed", SEED, "--question-style", "direct", "--no-visualizations",
        "--localization", "bbox" if task == "bbox" else "none", *limit)


def run_one(tag, gpu, root, data, test_size, parallel):
    # Give each subprocess a private environment. Never switch the parent
    # process's visible devices while the other model is running.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
    model, dest = MODELS[tag], root / tag
    dest.mkdir(exist_ok=True)
    if parallel:
        print(f"[{tag}] GPU {gpu} -> cuda:0 | log: {dest / 'run.log'}", flush=True)
    with ((dest / "run.log").open("w", encoding="utf-8") if parallel else nullcontext()) as log:
        execute = partial(run, env=env, log=log)
        previous = None
        for number, task in enumerate(("class", "bbox"), 1):
            stage = dest / f"stage{number}"
            baseline = dest / "base" / task
            if not (baseline / "qwen_mvtec_musc_metrics.json").exists():
                print(f"[{tag} GPU {gpu}] {task}: evaluating base model", flush=True)
                evaluate(execute, model, data, task, baseline, test_size)
            print(f"[{tag} GPU {gpu}] {task}: training", flush=True)
            previous = train(execute, model, data, task, stage / "lora", previous)
            print(f"[{tag} GPU {gpu}] {task}: merging and evaluating", flush=True)
            with TemporaryDirectory(dir=stage) as tmp:
                merged = Path(tmp) / "merged"
                execute(*SWIFT, "export", "--model", model, "--adapters", previous,
                        "--merge_lora", "true", "--output_dir", merged)
                evaluate(execute, merged, data, task, stage / task, test_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=("7b", "9b"), nargs="+", default=["7b", "9b"])
    parser.add_argument("--size", choices=SIZES, default="full", help="Default: full VisA and MVTec")
    parser.add_argument("--gpus", type=gpu_list, default="2",
                        help="One GPU for sequential runs, or one per model in --models order (e.g. 2,7)")
    parser.add_argument("--reuse-base", type=Path, metavar="PREVIOUS_RUN",
                        help="Reuse verified base predictions from an earlier run. Training always starts fresh.")
    args = parser.parse_args()
    if args.reuse_base and not (args.reuse_base / "run.json").is_file():
        parser.error(f"Missing run.json in {args.reuse_base}")
    if len(set(args.models)) != len(args.models):
        parser.error("Choose each model only once")
    if len(args.gpus) not in (1, len(args.models)):
        parser.error("Supply one shared GPU or exactly one GPU per model")
    devices = (dict.fromkeys(args.models, args.gpus[0]) if len(args.gpus) == 1
               else dict(zip(args.models, args.gpus)))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)
    for tag in args.models:
        if not has_weights(MODELS[tag]):
            parser.error(f"Missing model weights: {MODELS[tag]}")
    # Release all CUDA contexts immediately after validating the selected GPUs.
    run(sys.executable, "-c", """
import os, torch
devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
if torch.cuda.device_count() != len(devices):
    raise SystemExit(f'Not all requested GPUs are visible: {devices}')
for i, gpu in enumerate(devices):
    with torch.cuda.device(i):
        free, total = torch.cuda.mem_get_info()
        print(f'GPU {gpu}: {torch.cuda.get_device_name(i)}, {free/2**30:.1f}/{total/2**30:.1f} GiB free')
        if not torch.cuda.is_bf16_supported():
            raise SystemExit(f'GPU {gpu} requires BF16 support')
""")
    sizes = SIZES[args.size]
    root = new_directory(f"visa_lora_to_mvtec_4class_then_bbox_{'_'.join(args.models)}_{args.size}")
    print(f"Run: {root}", flush=True)
    data = prepare(root, sizes)
    reused = reuse_baselines(args.reuse_base, root, args.models, sizes[2]) if args.reuse_base else []
    write_json(root / "run.json", {
        "models": {t: str(MODELS[t]) for t in args.models}, "gpu_by_model": devices, "seed": SEED,
        "size": args.size, "test_samples": len(read_rows(data / "mvtec_test.json")),
        "split": json.loads((data / "split.json").read_text(encoding="utf-8")),
        "stages": ["class", "bbox"], "epochs_per_stage": 1,
        "baseline_source": str(args.reuse_base) if args.reuse_base else None, "reused": reused,
    })
    parallel = len(args.gpus) > 1
    completed, failed = set(), []
    limit = ["--limit", sizes[2]] if sizes[2] else []
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        jobs = {pool.submit(run_one, tag, gpu, root, data, sizes[2], parallel): tag
                for tag, gpu in devices.items()}
        # Only the parent updates comparison files, even if both GPUs finish together.
        for job in as_completed(jobs):
            tag = jobs[job]
            if job.exception():
                failed.append(tag)
                print(f"[{tag}] failed: {job.exception()}. Check {root / tag}", file=sys.stderr, flush=True)
                continue
            completed.add(tag)
            ready = [model for model in args.models if model in completed]
            run(sys.executable, HERE / "sft_report.py", "--root", root, "--models", *ready, *limit)
            print(f"Comparison: {root / 'comparison.csv'}", flush=True)
    if failed:
        raise SystemExit(f"Failed models: {failed}. Completed outputs preserved in {root}")


if __name__ == "__main__":
    main()
