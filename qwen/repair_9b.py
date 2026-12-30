"""Reparse a completed four-model suite and retry only incomplete 9B BBox answers."""

import argparse
import hashlib
import json
import multiprocessing
import os
import re
from pathlib import Path
from types import SimpleNamespace

import run_mask_review as review
from bbox_gallery import render_run
from four_class import four_class_metrics, write_overall_matrices
from mask_review_localization import ERROR_TYPES, decode_localization, extract_locations, localization_prompt
from score_mask_review import CLASSES, LABEL_CODES, index_rows, match_labels, parse_answer, read_rows, write_json


TAGS = ("7b", "8b", "9b", "27b")
MODES = ("shuffled", "localization_bbox")
PREDICTIONS = "qwen_mvtec_musc_predictions.json"
MAX_TOKENS = 512


def select_run(directory):
    root = Path(__file__).resolve().parent / "outputs"
    if directory is not None:
        configs = [directory / "run.json"]
    else:
        # Both historical compare_* runs and descriptive names use a top-level run.json.
        configs = sorted(root.glob("*/run.json"),
                         key=lambda p: (p.stat().st_mtime_ns, p.parent.name), reverse=True)
    for config in configs:
        if not config.is_file():
            continue
        path = config.parent
        try:
            run = json.loads(config.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            if directory is not None:
                raise
            continue
        if not isinstance(run, dict) or not run.get("four_class_bbox") or run.get("repair_source"):
            continue
        if set(run.get("models") or ()) != set(TAGS):
            continue
        if directory is None and run.get("limit") is not None:
            continue
        if all((path / tag / mode / PREDICTIONS).is_file() for tag in TAGS for mode in MODES):
            return path.resolve(), run
    raise SystemExit(f"No complete 7B/8B/9B/27B --four-class-bbox run in {directory or root}")


def saved_choices(row):
    # Both the retry prompt and the decoder must use the original per-image permutation.
    choices = {letter: LABEL_CODES.get(row["choice_map"][letter].strip().casefold()) for letter in CLASSES}
    if set(choices.values()) != set(CLASSES):
        raise ValueError(f"Invalid saved choice_map for {row['origin_path']}")
    return choices


def recover_bbox(raw, choices):
    """Extract an explicit choice, never infer a class or coordinates from prose."""
    text = (raw or "").strip()
    fields = list(re.finditer(r'"choice"\s*:', text))
    if not fields:
        return decode_localization(text, choices, "bbox")
    if len(fields) != 1:
        return "INVALID", {}, False
    start = text.rfind("{", 0, fields[0].start())
    if start >= 0:
        # A complete object may be surrounded by explanations or Markdown.
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            answer = choices.get(parse_answer(obj.get("choice")), "INVALID")
            boxes, valid = extract_locations(obj, answer, "bbox", extra_fields=("choice",))
            return answer, boxes, valid
    # Preserve the class as a fallback if generation stopped in the middle of a box.
    match = re.match(r'\s*"([A-Da-d])"', text[fields[0].end():])
    answer = choices.get(match[1].upper(), "INVALID") if match else "INVALID"
    return answer, {}, False


def reparse(row):
    answer, boxes, valid = recover_bbox(row.get("raw_ans"), saved_choices(row))
    result = dict(row, ans=answer)
    review.save_locations(result, boxes, valid)
    return result


def response_pattern(choices):
    # Each alternative ties the required keys to the *shuffled* option. Coordinates
    # are bounded here; the usual decoder still checks x_min < x_max and y_min < y_max.
    coord = r"(1000|[1-9][0-9]?[0-9]?|0)"
    box = r"\[" + ", ".join([coord] * 4) + r"\]"
    alternatives = []
    for letter, code in choices.items():
        fields = [f'"choice": "{letter}"']
        fields.extend(f'"{kind}": {box}' for kind in ERROR_TYPES[code])
        alternatives.append(r"\{" + ", ".join(fields) + r"\}")
    return "(" + "|".join(alternatives) + ")"


def retry_worker(run, gpus, rows, checkpoint, completed):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    args = SimpleNamespace(model_path=Path(run["model_9b"]), max_model_len=run["max_model_len"],
                           tensor_parallel_size=len(gpus))
    model = review.load_model(args, image_limit=2)
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    prompt = localization_prompt(review.MASK_REVIEW_PROMPT.replace("<image>", "").strip(), "bbox")
    prompt += "\nReturn the JSON object only. No explanation or Markdown. Use x_min < x_max and y_min < y_max."
    original = review.format_choices(dict(zip(CLASSES, CLASSES)))
    if prompt.count(original) != 1:
        raise ValueError("Expected exactly one set of answer options")
    batch_size = run["batch_size"]
    for start in range(len(completed), len(rows), batch_size):
        batch = rows[start:start + batch_size]
        conversations, params = [], []
        for row in batch:
            choices = saved_choices(row)
            text = prompt.replace(original, review.format_choices(choices), 1)
            conversations.append(review.make_conversation(row, Path(run["data_root"]), text))
            params.append(SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS,
                structured_outputs=StructuredOutputsParams(regex=response_pattern(choices)),
            ))
        answers = review.chat_answers(model, conversations, params)
        for row, answer in zip(batch, answers):
            completed.append({"origin_path": row["origin_path"], "mask": row["mask"], "raw_ans": answer})
        write_json(checkpoint, completed)
        print(f"9B BBox retry: {len(completed)}/{len(rows)}", flush=True)


def retry_missing(run, gpus, pending, out):
    if not pending:
        return {}
    checkpoint = out / "retry_answers.json"
    completed = read_rows(checkpoint) if checkpoint.exists() else []
    if list(index_rows(completed)) != list(index_rows(pending))[:len(completed)]:
        raise ValueError(f"Retry checkpoint does not match pending samples: {checkpoint}")
    if len(completed) < len(pending):
        # Let vLLM release both GPUs before rebuilding the offline gallery.
        job = multiprocessing.get_context("spawn").Process(
            target=retry_worker, args=(run, gpus, pending, checkpoint, completed), name="Qwen-9b-repair"
        )
        job.start()
        job.join()
        if job.exitcode != 0:
            raise SystemExit(f"9B retry failed. Rerun the same command to resume from {out}")
    answers = index_rows(read_rows(checkpoint))
    if answers.keys() != index_rows(pending).keys():
        raise ValueError("Incomplete retry results")
    return answers


def repair(source, run, gpus):
    print(f"Source: {source}", flush=True)
    out = source / "repair_9b"
    target = source / "9b" / "localization_bbox" / PREDICTIONS
    identity = hashlib.sha256(target.read_bytes() + (source / "run.json").read_bytes()).hexdigest()
    if out.exists():
        previous = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if previous.get("repair_input") != identity:
            raise ValueError(f"Different repair already exists at {out}")
    rows = index_rows(read_rows(target))
    labels = match_labels(rows, read_rows(Path(run["labels"])), allow_subset=run.get("limit") is not None)
    parsed = {key: reparse(row) for key, row in rows.items()}
    pending = [row for row in parsed.values() if not row["localization_valid"]]
    print(f"9B BBox: {len(rows)} samples, {len(rows)-len(pending)} complete, {len(pending)} to retry", flush=True)
    write_json(out / "run.json", {**run, "out_dir": str(out), "repair_source": str(source),
                                 "repair_input": identity, "repair_gpus": gpus, "retry_max_tokens": MAX_TOKENS})
    answers = retry_missing(run, gpus, pending, out)
    for key, item in answers.items():
        candidate = reparse(dict(rows[key], raw_ans=item["raw_ans"]))
        # Do not replace a recovered choice with an invalid retry or mix boxes from two answers.
        if candidate["ans"] != "INVALID" or parsed[key]["ans"] == "INVALID":
            parsed[key] = candidate

    for tag in TAGS:
        reports = {}
        for mode in MODES:
            path = Path(tag) / mode / PREDICTIONS
            samples = parsed if (tag, mode) == ("9b", "localization_bbox") else index_rows(read_rows(source / path))
            if samples.keys() != labels.keys():
                raise ValueError(f"Sample keys do not match for {path}")
            write_json(out / path, list(samples.values()))
            reports[mode] = four_class_metrics(samples, labels)["confusion_matrix"]
        write_json(out / tag / "reviews.json", reports)
    summary = {
        "total": len(rows), "complete_before_retry": len(rows) - len(pending), "retried": len(answers),
        "invalid_classes": sum(row["ans"] == "INVALID" for row in parsed.values()),
        "incomplete": [{"origin_path": key[0], "mask": key[1], "ans": row["ans"]}
                       for key, row in parsed.items() if not row["localization_valid"]],
    }
    write_json(out / "repair.json", summary)
    print(f"9B after repair: {summary['invalid_classes']} invalid classes, "
          f"{len(summary['incomplete'])} incomplete responses. Details: {out / 'repair.json'}", flush=True)
    write_overall_matrices(out, TAGS)
    render_run(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, help="Default: latest complete full comparison")
    parser.add_argument("--gpus", type=review.gpu_list, default="2,3")
    args = parser.parse_args()
    repair(*select_run(args.run_dir), args.gpus)
