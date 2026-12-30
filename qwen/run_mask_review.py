import argparse
import json
import os
from pathlib import Path
import random
import sys

from mask_review_localization import (
    ERROR_TYPES,
    decode_followup,
    decode_localization,
    localization_followup,
    localization_prompt,
)
from score_localization import DEFAULT_GROUND_TRUTH_ROOT, load_reference_locations, score_and_visualize
from score_mask_review import (
    CLASS_LABELS,
    CLASSES,
    DEFAULT_LABELS,
    index_rows,
    match_labels,
    parse_answer,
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


def gpu_list(value):
    devices = [device.strip() for device in value.split(",")]
    for device in devices:
        if not (device.isdecimal() or (device.startswith("GPU-") and len(device) > 4)):
            raise argparse.ArgumentTypeError("expected comma-separated GPU indices or UUIDs")
    if len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("GPU entries must be distinct")
    return devices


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


def choice_order(row, seed):
    sample_seed = json.dumps([seed, row["origin_path"], row["mask"]])
    codes = list(CLASSES)
    random.Random(sample_seed).shuffle(codes)
    return dict(zip(CLASSES, codes))


def format_choices(choices):
    return "\n".join(f"{letter}. {CLASS_LABELS[code]}" for letter, code in choices.items())


def chat_answers(model, conversations, sampling):
    responses = model.chat(
        conversations,
        sampling_params=sampling,
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )
    if len(responses) != len(conversations):
        raise RuntimeError(f"Expected {len(conversations)} model responses, got {len(responses)}")
    return [response.outputs[0].text for response in responses]


def save_locations(row, locations, valid):
    row["localization_valid"] = valid
    row.pop("localization", None)
    if locations:
        row["localization"] = locations


def load_model(args, image_limit=2):
    try:
        from vllm import LLM
    except ModuleNotFoundError as error:
        if error.name != "vllm":
            raise
        raise SystemExit(
            f"vLLM is missing from {sys.executable}. "
            "Install qwen/requirements.txt in a separate Qwen environment, "
            "then run this script with that environment's Python."
        ) from None

    print(
        f"Model: {args.model_path} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')} "
        f"| tensor parallel size={args.tensor_parallel_size} | image limit={image_limit}",
        flush=True,
    )
    return LLM(
        model=str(args.model_path),
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": image_limit, "video": 0},
        **({"enforce_eager": True, "max_num_seqs": args.batch_size}
           if getattr(args, "low_memory", False) else {}),
    )


def run_model(args, rows, model=None, *, reuse_classification=False):
    prompt = MASK_REVIEW_PROMPT.replace("<image>", "").strip()
    original_choices = format_choices(dict(zip(CLASSES, CLASSES)))
    if prompt.count(original_choices) != 1:
        raise ValueError("Mask review prompt must contain the canonical A/B/C/D choices once")
    direct_localization = args.localization != "none" and args.question_style == "direct"
    two_stage = args.question_style == "two-stage"
    if direct_localization:
        prompt = localization_prompt(prompt, args.localization)
    if reuse_classification and not two_stage:
        raise ValueError("Only two-stage localization can reuse classification answers")

    print(f"Review: localization={args.localization} | question style={args.question_style} "
          f"| shuffle seed={args.shuffle_seed}", flush=True)
    if model is None:
        model = load_model(args)
    from vllm import SamplingParams

    location_sampling = SamplingParams(temperature=0.0, max_tokens=128)
    first_sampling = location_sampling if direct_localization else SamplingParams(temperature=0.0, max_tokens=8)

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        choice_maps = [choice_order(row, args.shuffle_seed) for row in batch]
        conversations = [
            make_conversation(row, args.data_root, prompt.replace(original_choices, format_choices(choices), 1))
            for row, choices in zip(batch, choice_maps)
        ]
        if reuse_classification:
            # Both follow-up modes use the same first-turn prompt and shuffled options.
            first_answers = [row["raw_ans"] for row in batch]
        else:
            first_answers = chat_answers(model, conversations, first_sampling)
        followup_rows = []
        followup_conversations = []
        for row, choices, conversation, raw_answer in zip(batch, choice_maps, conversations, first_answers):
            row["raw_ans"] = raw_answer
            choice_map = {letter: CLASS_LABELS[code] for letter, code in choices.items()}
            if reuse_classification and row["choice_map"] != choice_map:
                raise ValueError(f"First-turn choices changed for {row['origin_path']}")
            row["choice_map"] = choice_map
            if direct_localization:
                answer, locations, valid = decode_localization(raw_answer, choices, args.localization)
                row["ans"] = answer
                save_locations(row, locations, valid)
                continue

            answer = choices.get(parse_answer(raw_answer), "INVALID")
            row["ans"] = answer
            if two_stage:
                save_locations(row, {}, answer == "A")
                row.pop("raw_localization", None)
                if ERROR_TYPES.get(answer):
                    followup_rows.append(row)
                    followup_conversations.append(conversation + [
                        {"role": "assistant", "content": raw_answer.strip()},
                        {"role": "user", "content": localization_followup(answer, args.localization)},
                    ])

        if followup_conversations:
            followup_answers = chat_answers(model, followup_conversations, location_sampling)
            for row, raw_answer in zip(followup_rows, followup_answers):
                row["raw_localization"] = raw_answer
                locations, valid = decode_followup(raw_answer, row["ans"], args.localization)
                save_locations(row, locations, valid)
        print(f"Processed {start + len(batch)}/{len(rows)}", flush=True)


def add_data_arguments(parser):
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--input", type=Path, help="Defaults to DATA_ROOT/question_musc.jsonl")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--ground-truth-root", type=Path, default=DEFAULT_GROUND_TRUTH_ROOT,
                        help="MVTec-AD root used for localization scoring and visualizations")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--max-model-len", type=positive_int, default=8192)
    parser.add_argument("--shuffle-seed", type=int, default=42, help="Seed for per-sample choice shuffling")
    parser.add_argument("--limit", type=positive_int, help="Evaluate the first N rows for a smoke run")


def main():
    parser = argparse.ArgumentParser(description="Run and score Qwen on MVTec + MuSc.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    add_data_arguments(parser)
    parser.add_argument("--out-dir", type=Path, help="Output directory, defaults based on localization and question style")
    parser.add_argument("--tensor-parallel-size", type=positive_int, default=2, help="Number of GPUs (default: 2)")
    parser.add_argument("--gpus", type=gpu_list, help="Comma-separated GPU indices or UUIDs, e.g. 2,3")
    parser.add_argument("--low-memory", action="store_true",
                        help="Use eager execution and limit vLLM scheduling to the evaluation batch size")
    parser.add_argument("--no-visualizations", action="store_true",
                        help="Compute localization metrics without rendering images")
    parser.add_argument(
        "--localization",
        choices=("none", "bbox", "grid"),
        default="none",
        help="Add one normalized box or 3x3 grid cell per predicted error type",
    )
    parser.add_argument(
        "--question-style",
        choices=("direct", "two-stage"),
        default="direct",
        help="Ask for classification and location together, or ask for location in a follow-up",
    )
    args = parser.parse_args()

    if args.question_style == "two-stage" and args.localization == "none":
        parser.error("--question-style two-stage requires --localization bbox or grid")

    if args.gpus is not None:
        if len(args.gpus) < args.tensor_parallel_size:
            parser.error(f"--gpus must list at least {args.tensor_parallel_size} GPUs for tensor parallelism")
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpus)

    model_config = args.model_path / "config.json"
    if not model_config.is_file():
        parser.error(f"Local model config not found at {model_config}")
    input_path = args.input or args.data_root / "question_musc.jsonl"
    out_dir = args.out_dir or Path(__file__).resolve().parent / "outputs" / review_name(args)
    predictions_path = out_dir / "qwen_mvtec_musc_predictions.json"
    metrics_path = out_dir / "qwen_mvtec_musc_metrics.json"
    outputs = {predictions_path.resolve(), metrics_path.resolve()}
    if outputs & {input_path.resolve(), args.labels.resolve()}:
        parser.error("Output paths must differ from the input and label files")
    rows = read_rows(input_path)[: args.limit]
    samples = index_rows(rows)
    labels = match_labels(samples, read_rows(args.labels), allow_subset=args.limit is not None)
    references = None
    if args.localization != "none":
        references = load_reference_locations(samples, labels, args.data_root, args.ground_truth_root)

    run_model(args, rows)
    save_review(args, samples, labels, references, out_dir)


def review_name(args):
    name = "shuffled" if args.localization == "none" else f"localization_{args.localization}"
    return name + ("_two_stage" if args.question_style == "two-stage" else "")


def save_review(args, samples, labels, references, out_dir):
    rows = list(samples.values())
    predictions_path = out_dir / "qwen_mvtec_musc_predictions.json"
    metrics_path = out_dir / "qwen_mvtec_musc_metrics.json"
    write_json(predictions_path, rows)
    summary = summarize(samples, labels)
    if args.localization != "none":
        localization = score_and_visualize(
            args.localization, samples, labels, references, args.data_root, out_dir, find_image,
            visualize=not getattr(args, "no_visualizations", False),
        )
        localization["question_style"] = args.question_style
        if args.question_style == "two-stage":
            localization["followup_samples"] = sum("raw_localization" in row for row in rows)
        summary["localization"] = localization
        write_json(predictions_path, rows)
        accuracy = localization["accuracy"]
        accuracy_text = "N/A" if accuracy is None else f"{accuracy:.2%}"
        print(
            f"Localization accuracy: {accuracy_text} ({localization['hits']}/{localization['support']}) "
            f"({localization['criterion']})"
        )
        if "visualizations" in localization:
            print(f"Visualizations: {out_dir / localization['visualizations']}")
    write_json(metrics_path, summary)
    print_summary(summary)
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")
    return summary


if __name__ == "__main__":
    main()
