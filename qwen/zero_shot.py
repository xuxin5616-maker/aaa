"""Image-only MVTec anomaly detection with Triad's product-specific v0 prompts."""

from collections import Counter, defaultdict
from runpy import run_path

from PIL import Image

from run_mask_review import PROJECT, chat_answers, find_image
from score_mask_review import divide, write_json


# The prompt package also reads unrelated dataset JSON files relative to the cwd.
# Load the same dictionary selected by evaluation_config.SUPPORTED_QSET["mvtec"]["v0"].
PROMPTS = run_path(str(PROJECT / "llava_eval/prompt/mvtec.py"))["MVTEC_PROMPT_V0"]
RATES = ("accuracy", "precision", "recall", "tnr", "f1")


def image_samples(rows):
    """One trial per original image, independent of the number of MuSc masks."""
    images = {}
    for row in rows:
        origin = row["origin_path"]
        parts = origin.replace("\\", "/").split("/")
        if len(parts) < 4 or parts[-3] != "test" or parts[-4] not in PROMPTS:
            raise ValueError(f"Expected a MVTec <product>/test/<defect>/<file> path, got {origin!r}")
        if row["gt"] not in (0, 1, "0", "1"):
            raise ValueError(f"Expected gt=0 or 1 for {origin!r}")
        gt = int(row["gt"])
        if gt != int(parts[-2] != "good"):
            raise ValueError(f"Image gt={gt} disagrees with MVTec path {origin!r}")
        sample = dict(origin_path=origin, image=row["image"], subset=parts[-4], gt=gt)
        if images.setdefault(origin, sample) != sample:
            raise ValueError(f"Conflicting image records for {origin!r}")
    return list(images.values())


def conversation(sample, data_root):
    with Image.open(find_image(data_root, sample["image"])) as source:
        image = source.convert("RGB")
    return [{"role": "user", "content": [
        {"type": "image_pil", "image_pil": image},
        {"type": "text", "text": PROMPTS[sample["subset"]]},
    ]}]


def binary_metrics(rows):
    counts = Counter((row["gt"], row["ans"]) for row in rows)
    tp, tn = counts[1, "A"], counts[0, "B"]
    # Match Triad's binary_collector: an invalid response is an error for its GT class.
    fn = counts[1, "B"] + counts[1, "INVALID"]
    fp = counts[0, "A"] + counts[0, "INVALID"]
    return {
        "samples": len(rows), "correct": tp + tn,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "invalid_answers": counts[0, "INVALID"] + counts[1, "INVALID"],
        "accuracy": divide(tp + tn, len(rows)),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "tnr": divide(tn, tn + fp),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
    }


def summarize_images(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["subset"]].append(row)
    by_category = {name: binary_metrics(groups[name]) for name in sorted(groups)}
    macro = {}
    for metric in RATES:
        values = [group[metric] for group in by_category.values() if group[metric] is not None]
        macro[metric] = divide(sum(values), len(values))
    return {
        "prompt": "Triad mvtec v0", "choices": {"A": "defective", "B": "normal"},
        "invalid_policy": "count as errors (FN on defective, FP on normal)",
        "overall": binary_metrics(rows), "by_category": by_category, "macro": macro,
    }


def run_zero_shot(args, model, images, out_dir):
    from vllm import SamplingParams

    sampling = SamplingParams(temperature=0.0, max_tokens=8)
    predictions = []
    for start in range(0, len(images), args.batch_size):
        batch = images[start : start + args.batch_size]
        conversations = [conversation(sample, args.data_root) for sample in batch]
        for sample, raw in zip(batch, chat_answers(model, conversations, sampling)):
            answer = raw.strip().strip(",.。").strip().upper()
            if answer not in ("A", "B"):
                answer = "INVALID"
            expected = "A" if sample["gt"] else "B"
            predictions.append(dict(sample, raw_ans=raw, ans=answer, expected=expected,
                                    correct=answer == expected))
        print(f"[{args.model_path.name} / v0] {len(predictions)}/{len(images)}", flush=True)

    summary = summarize_images(predictions)
    summary["model"] = str(args.model_path)
    write_json(out_dir / "predictions.json", predictions)
    write_json(out_dir / "metrics.json", summary)
    print(f"{args.model_path.name} v0: {summary['overall']}", flush=True)
