import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile


DEFAULT_LABELS = Path("/home/yz/xxy/data/datasets/json/Triad_eval_musc_maskreview.json")
CLASS_LABELS = {
    "A": "No false alarm and no miss",
    "B": "False alarm only",
    "C": "Miss only",
    "D": "Both a false alarm and a miss",
}
CLASSES = tuple(CLASS_LABELS)
PREDICTION_COLUMNS = (*CLASSES, "INVALID")
PREDICTION_LABELS = {**CLASS_LABELS, "INVALID": "Invalid answer"}
LABEL_CODES = {label.casefold(): code for code, label in CLASS_LABELS.items()}
LABEL_CODES["both a false alam and a miss"] = "D"


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in stream if line.strip()]
        else:
            rows = json.load(stream)
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a nonempty list of sample records in {path}")
    return rows


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp_path = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def index_rows(rows):
    result = {}
    for row in rows:
        key = (row["origin_path"], row["mask"])
        if key in result:
            raise ValueError(f"Duplicate sample {key!r}")
        result[key] = row
    return result


def match_labels(samples, label_rows, *, allow_subset=False):
    labels = index_rows(label_rows)
    missing = samples.keys() - labels.keys()
    extra = labels.keys() - samples.keys()
    if missing or (extra and not allow_subset):
        raise ValueError(
            f"Sample mismatch: {len(missing)} samples have no label, "
            f"{len(extra)} labels have no sample"
        )

    matched = {}
    for key in samples:
        value = labels[key]["mask_review"]
        name = value.strip().casefold() if isinstance(value, str) else ""
        code = LABEL_CODES.get(name, name.upper())
        if code not in CLASSES:
            raise ValueError(f"Invalid reference label {value!r} for {key!r}")
        matched[key] = code
    return matched


def parse_answer(answer):
    # Allow casing, surrounding whitespace, and common final punctuation.
    if isinstance(answer, str) and re.fullmatch(r"[A-Da-d][.。]?", answer.strip()):
        return answer.strip()[0].upper()
    return "INVALID"


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def positive_metrics(counts, positive):
    actual = sum(n for (truth, _), n in counts.items() if truth in positive)
    predicted = sum(n for (_, answer), n in counts.items() if answer in positive)
    tp = sum(n for (truth, answer), n in counts.items() if truth in positive and answer in positive)
    return {
        "support": actual,
        "predicted_positive": predicted,
        "true_positive": tp,
        "precision": divide(tp, predicted),
        "recall": divide(tp, actual),
        "f1": divide(2 * tp, actual + predicted),
    }


def summarize(predictions, labels):
    counts = Counter((truth, parse_answer(predictions[key]["ans"])) for key, truth in labels.items())
    total = sum(counts.values())
    correct = sum(counts[code, code] for code in CLASSES)
    invalid = sum(counts[code, "INVALID"] for code in CLASSES)
    return {
        "samples": total,
        "correct": correct,
        "accuracy": divide(correct, total),
        "invalid_answers": invalid,
        "invalid_rate": divide(invalid, total),
        "confusion_matrix": {
            CLASS_LABELS[truth]: {
                PREDICTION_LABELS[answer]: counts[truth, answer]
                for answer in PREDICTION_COLUMNS
            }
            for truth in CLASSES
        },
        "by_class": {code: positive_metrics(counts, {code}) for code in CLASSES},
        "false_alarm": positive_metrics(counts, {"B", "D"}),
        "miss": positive_metrics(counts, {"C", "D"}),
    }


def print_summary(summary):
    def percent(value):
        return "N/A" if value is None else f"{value:.2%}"

    print(f"Samples: {summary['samples']}")
    print(f"Accuracy: {percent(summary['accuracy'])}")
    print(f"Invalid: {summary['invalid_answers']} ({percent(summary['invalid_rate'])})")
    column_labels = [PREDICTION_LABELS[code] for code in PREDICTION_COLUMNS]
    print("Truth\\Pred", *column_labels, sep="\t")
    for truth, row in summary["confusion_matrix"].items():
        print(truth, *(row[label] for label in column_labels), sep="\t")
    print("Class\tSupport\tPrecision\tRecall\tF1")
    rows = {**summary["by_class"], "false_alarm": summary["false_alarm"], "miss": summary["miss"]}
    for name, row in rows.items():
        print(CLASS_LABELS.get(name, name), row["support"],
              *(percent(row[key]) for key in ("precision", "recall", "f1")), sep="\t")


def main():
    parser = argparse.ArgumentParser(description="Score A/B/C/D mask review predictions.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, help="Optional JSON metrics path")
    parser.add_argument("--allow-subset", action="store_true", help="Allow scoring a prediction subset")
    args = parser.parse_args()

    if args.output and args.output.resolve() in {args.predictions.resolve(), args.labels.resolve()}:
        parser.error("--output must differ from both input files")
    predictions = index_rows(read_rows(args.predictions))
    labels = match_labels(predictions, read_rows(args.labels), allow_subset=args.allow_subset)
    summary = summarize(predictions, labels)
    print_summary(summary)
    if args.output:
        write_json(args.output, summary)


if __name__ == "__main__":
    main()
