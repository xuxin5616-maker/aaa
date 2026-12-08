import argparse
import os
from pathlib import Path
import sys

from score_mask_review import (
    DEFAULT_LABELS,
    index_rows,
    match_labels,
    print_summary,
    read_rows,
    summarize,
    write_json,
)


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("/home/xrli/models/Qwen3.8-27B-FP8")

sys.path.insert(0, str(PROJECT))
from llava_eval.evaluate_mask_review import DATA_ROOT, MASK_REVIEW_PROMPT, find_image, load_image_mask


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def make_conversation(row, data_root, prompt):
    image_path = find_image(data_root, row["image"])
    mask_path = data_root / row["mask"]
    image, mask = load_image_mask(image_path, mask_path)
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_pil", "image_pil": image},
                {"type": "image_pil", "image_pil": mask},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def run_model(args, rows):
    from vllm import LLM, SamplingParams

    print(
        f"Model: {args.model_path} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')} "
        f"| tensor parallel size={args.tensor_parallel_size}",
        flush=True,
    )
    model = LLM(
        model=str(args.model_path),
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": 2, "video": 0},
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=8)
    prompt = MASK_REVIEW_PROMPT.replace("<image>", "").strip()

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        conversations = [make_conversation(row, args.data_root, prompt) for row in batch]
        responses = model.chat(
            conversations,
            sampling_params=sampling,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        if len(responses) != len(batch):
            raise RuntimeError(f"Expected {len(batch)} model responses, got {len(responses)}")
        for row, response in zip(batch, responses):
            row["ans"] = response.outputs[0].text.strip()
        print(f"Processed {start + len(batch)}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run and score Qwen3.8-27B-FP8 on MVTec + MuSc.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--input", type=Path, help="Defaults to DATA_ROOT/question_musc.jsonl")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--tensor-parallel-size", type=positive_int, default=1)
    parser.add_argument("--max-model-len", type=positive_int, default=8192)
    parser.add_argument("--limit", type=positive_int, help="Evaluate the first N rows for a smoke run")
    args = parser.parse_args()

    model_config = args.model_path / "config.json"
    if not model_config.is_file():
        parser.error(f"Local model config not found at {model_config}")
    input_path = args.input or args.data_root / "question_musc.jsonl"
    predictions_path = args.out_dir / "qwen_mvtec_musc_predictions.json"
    metrics_path = args.out_dir / "qwen_mvtec_musc_metrics.json"
    outputs = {predictions_path.resolve(), metrics_path.resolve()}
    if outputs & {input_path.resolve(), args.labels.resolve()}:
        parser.error("Output paths must differ from the input and label files")
    rows = read_rows(input_path)[: args.limit]
    samples = index_rows(rows)
    labels = match_labels(samples, read_rows(args.labels), allow_subset=args.limit is not None)

    run_model(args, rows)
    write_json(predictions_path, rows)
    summary = summarize(samples, labels)
    write_json(metrics_path, summary)
    print_summary(summary)
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
