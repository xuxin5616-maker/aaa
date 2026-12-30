"""Prepare VisA dual-image SFT examples using the MVTec evaluation prompts."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from mask_review_localization import ERROR_TYPES, decode_localization, localization_prompt
from run_mask_review import MASK_REVIEW_PROMPT, choice_order, format_choices, positive_int
from score_mask_review import CLASSES, LABEL_CODES, read_rows


ROOT = Path("/home/yz/xxy/data/datasets/MaskReview")
COUNTS = {
    "candle": 1100, "capsules": 702, "cashew": 600, "chewinggum": 603,
    "fryum": 600, "macaroni1": 1100, "macaroni2": 1100, "pcb1": 1104,
    "pcb2": 1101, "pcb3": 1106, "pcb4": 1105, "pipe_fryum": 600,
}
BOX_KEYS = {"false_alarm": "over_detection_bbox", "miss": "miss_detection_bbox"}
OPTIONS = format_choices(dict(zip(CLASSES, CLASSES)))
PROMPT = MASK_REVIEW_PROMPT.replace("<image>", "").strip()
PROMPTS = {"class": PROMPT, "bbox": localization_prompt(PROMPT, "bbox")}


def largest_box(boxes, width, height):
    # The evaluation prompt asks for one region per error. Use the largest
    # rectangle as a deterministic proxy for the most visible region.
    for box in boxes:
        if (len(box) != 4 or any(type(v) is not int for v in box)
                or not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height):
            raise ValueError(f"Invalid pixel box {box} for {width} x {height}")
    x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    # Round outward so even a one-pixel box has nonzero normalized extent.
    return [1000 * x0 // width, 1000 * y0 // height,
            (1000 * x1 + width - 1) // width, (1000 * y1 + height - 1) // height]


def examples(root, row, seed):
    image, mask = [(root / row[key]).resolve(strict=True) for key in ("image", "mask")]
    if not (image.is_relative_to(root / "VisA/images") and mask.is_relative_to(root / "VisA/MuSc/masks")):
        raise ValueError(f"Unexpected input paths for {row['id']}")
    with Image.open(image) as src, Image.open(mask) as pred:
        if src.size != pred.size:
            raise ValueError(f"Image and mask sizes differ for {row['id']}")
        size = src.size
    code = LABEL_CODES[row["mask_review"].strip().casefold()]
    errors = {kind for kind, key in BOX_KEYS.items() if row[key]}
    if errors != set(ERROR_TYPES[code]) or ("miss" in errors and not int(row["gt"])):
        raise ValueError(f"Label, GT or error boxes disagree for {row['id']}")

    choices = choice_order({"origin_path": row["image"], "mask": row["mask"]}, seed)
    letter = next(key for key, value in choices.items() if value == code)
    result = {"choice": letter}
    for kind in ERROR_TYPES[code]:
        result[kind] = largest_box(row[BOX_KEYS[kind]], *size)
    bbox = json.dumps(result, separators=(",", ":"))
    decoded, _, valid = decode_localization(bbox, choices, "bbox")
    if not valid or decoded != code:
        raise ValueError(f"Invalid BBox target for {row['id']}")

    for task, target in (("class", letter), ("bbox", bbox)):
        prompt = PROMPTS[task].replace(OPTIONS, format_choices(choices), 1)
        yield task, {
            "messages": [
                {"role": "user", "content": "<image>\n<image>\n" + prompt},
                {"role": "assistant", "content": target},
            ],
            "images": [str(image), str(mask)],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--val-categories", nargs="+", default=["cashew", "pcb1"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=positive_int, help="Sample up to N images per split for a pilot")
    parser.add_argument("--val-limit", type=positive_int, help="Override the validation sample limit")
    parser.add_argument("--allow-partial", action="store_true", help="Allow an incomplete VisA build")
    args = parser.parse_args()
    root = args.data_root.expanduser().resolve(strict=True)
    rows = read_rows(root / "VisA/MuSc/metadata.jsonl")
    counts = Counter(row["category"] for row in rows)
    if not args.allow_partial and counts != COUNTS:
        parser.error(f"Expected complete VisA (10821 images), found {len(rows)}: {dict(counts)}")
    if any(row["dataset"] != "VisA" or row["detector"] != "MuSc" for row in rows):
        parser.error("Expected VisA + MuSc records only")
    for key in ("id", "image", "mask"):
        if len({r[key] for r in rows}) != len(rows):
            parser.error(f"Duplicate {key} in VisA metadata")
    val = set(args.val_categories)
    if not val < set(counts):
        parser.error(f"Choose validation categories from {sorted(counts)} and leave training categories")
    if any(p.count(OPTIONS) != 1 for p in PROMPTS.values()):
        raise ValueError("Expected one set of MVTec choices per prompt")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seed": args.seed, "limit": args.limit}
    with TemporaryDirectory(dir=args.out_dir) as directory:
        tmp = Path(directory)
        for split, categories in (("train", set(counts) - val), ("val", val)):
            selected = sorted((r for r in rows if r["category"] in categories), key=lambda r: r["id"])
            rng = random.Random(args.seed)
            limit = args.val_limit if split == "val" and args.val_limit else args.limit
            if split == "train" or limit:
                rng.shuffle(selected)
            selected = selected[:limit]
            summary[split] = {"categories": sorted(categories), "samples": len(selected)}
            with (tmp / f"{split}_class.jsonl").open("w", encoding="utf-8") as cls, \
                    (tmp / f"{split}_bbox.jsonl").open("w", encoding="utf-8") as bbox:
                for row in selected:
                    for task, example in examples(root, row, args.seed):
                        stream = cls if task == "class" else bbox
                        stream.write(json.dumps(example, ensure_ascii=False) + "\n")
        (tmp / "split.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for path in tmp.iterdir():
            path.replace(args.out_dir / path.name)
    print(f"Prepared classification and BBox data in {args.out_dir}: {summary}")


if __name__ == "__main__":
    main()
