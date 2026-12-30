"""Compare the same MVTec + MuSc prompts before and after VisA fine-tuning."""

import argparse
import csv
import json
from pathlib import Path

from score_mask_review import (
    CLASS_LABELS, DEFAULT_LABELS, index_rows, match_labels, parse_answer, read_rows, summarize, write_json,
)


def read_evaluation(folder, task, truths, limit, cohort):
    samples = index_rows(read_rows(folder / "qwen_mvtec_musc_predictions.json"))
    labels = match_labels(samples, truths, allow_subset=limit is not None)
    if limit is not None and len(samples) != min(limit, len(truths)):
        raise ValueError(f"Unexpected number of samples in {folder}")
    inputs = {key: (row["image"], row["choice_map"]) for key, row in samples.items()}
    if not cohort:
        for _, choices in inputs.values():
            if choices.keys() != CLASS_LABELS.keys() or set(choices.values()) != set(CLASS_LABELS.values()):
                raise ValueError(f"Invalid shuffled choices in {folder}")
        cohort.update(inputs)
    elif inputs != cohort:
        raise ValueError(f"Different test images, masks or shuffled choices in {folder}")

    metrics = summarize(samples, labels)
    saved = json.loads((folder / "qwen_mvtec_musc_metrics.json").read_text(encoding="utf-8"))
    if any(saved.get(k) != value for k, value in metrics.items()):
        raise ValueError(f"Saved metrics disagree with predictions or labels in {folder}")
    # Fixed A/B/C/D denominator even if a pilot omits a class (undefined F1 = 0).
    scores = metrics["by_class"].values()
    metrics["macro_f1"] = sum(s["f1"] or 0 for s in scores) / len(scores)
    if task == "bbox":
        loc = saved["localization"]
        if loc["mode"] != "bbox" or loc["question_style"] != "direct":
            raise ValueError(f"Expected single-turn BBox predictions in {folder}")
        invalid = sum(not row["localization_valid"] for row in samples.values())
        if invalid != loc["invalid_responses"]:
            raise ValueError(f"Invalid BBox response count disagrees in {folder}")
        metrics["localization"] = {**loc, "valid_responses": len(samples) - invalid}
    elif "localization" in saved:
        raise ValueError(f"Expected classification only in {folder}")
    correct = {key for key, truth in labels.items() if parse_answer(samples[key]["ans"]) == truth}
    return metrics, correct


def rates(result):
    values = {key: result[key] for key in ("accuracy", "macro_f1", "invalid_rate")}
    for kind in ("false_alarm", "miss"):
        for metric in ("precision", "recall", "f1"):
            values[f"{kind}_{metric}"] = result[kind][metric]
    if "localization" in result:
        loc = result["localization"]
        values["bbox_hit_rate"] = loc["accuracy"]
        values["bbox_invalid_rate"] = loc["invalid_responses"] / result["samples"]
    return values


def percent(rate):
    return None if rate is None else round(100 * rate, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("7b", "9b"), default=["7b", "9b"])
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--limit", type=int, help="Same subset size as the pilot evaluation")
    args = parser.parse_args()
    truths = read_rows(args.labels)
    cohort, report, rows = {}, {}, []
    for tag in args.models:
        report[tag] = {}
        for task, stage in (("class", "stage1"), ("bbox", "stage2")):
            before, old = read_evaluation(args.root / tag / "base" / task, task, truths, args.limit, cohort)
            after, new = read_evaluation(args.root / tag / stage / task, task, truths, args.limit, cohort)
            paired = {"newly_correct": len(new - old), "regressed": len(old - new)}
            delta = {}
            previous = rates(before)
            for name, value in rates(after).items():
                base = previous[name]
                delta[name] = None if None in (base, value) else percent(value - base)
                rows.append(dict(model=tag, task=task, stage=stage, samples=len(cohort),
                                 metric=name, base_pct=percent(base), tuned_pct=percent(value),
                                 delta_pp=delta[name], **paired))
            report[tag][task] = {"base": before, stage: after, "delta_pp": delta, **paired}
            print(f"{tag} {task}: accuracy {delta['accuracy']:+.2f} pp, Macro-F1 {delta['macro_f1']:+.2f} pp")
    write_json(args.root / "comparison.json", report)
    with (args.root / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
