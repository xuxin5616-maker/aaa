"""Build the VisA portion of MaskReview from an existing VisA_pytorch/1cls."""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from review import label_category, read_gt


DATA = Path("/home/yz/xxy/data/datasets")
INPUT = DATA / "VisA_pytorch" / "1cls"
OUTPUT = DATA / "MaskReview"
MUSC_ROOT = Path("/home/yz/xxy/code/musc")
DETECTOR = Path("VisA/MuSc")
SEED = 42
MODEL = {
    "backbone": "ViT-L-14-336", "pretrained": "openai", "size": 518,
    "layers": [6, 12, 18, 24], "r": [1, 3, 5], "topmin_max": 0.3,
    "rscin_k": [1, 8, 9],
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input-root", type=Path, default=INPUT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage", choices=["check", "prepare", "all"], default="all",
                        help="Inspect only, copy images/GT only, or build the complete dataset")
    parser.add_argument("--category", nargs="+", help="Default: all discovered categories")
    parser.add_argument("--musc-root", type=Path, default=os.environ.get("MUSC_ROOT", MUSC_ROOT),
                        help="Path to the existing MuSc repository")
    parser.add_argument("--clip-cache", type=Path, default=Path.home() / ".cache/clip",
                        help="Directory containing ViT-L-14-336px.pt")
    parser.add_argument("--work-dir", type=Path, help="Scratch disk for cached features and scores")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ref-chunk", type=int, default=32, help="Reference images per cdist call")
    parser.add_argument("--force", action="store_true", help="Recompute selected categories")
    args = parser.parse_args()
    if min(args.batch_size, args.ref_chunk) < 1:
        parser.error("--batch-size and --ref-chunk must be positive")
    if args.input_root.resolve() in [args.output_root.resolve(), *args.output_root.resolve().parents]:
        parser.error("Choose an output root outside VisA_pytorch/1cls")
    return args


def categories(root, requested):
    if not root.is_dir():
        raise FileNotFoundError(f"VisA 1cls root not found: {root}")
    found = sorted(p.name for p in root.iterdir() if p.is_dir() and
                   ((p / "train").is_dir() or (p / "test").is_dir()))
    if not found:
        raise ValueError(f"Expected <category>/train/good under {root}")
    if requested:
        missing = set(requested) - set(found)
        if missing:
            raise ValueError(f"Unknown categories {sorted(missing)}. Available: {found}")
        return sorted(set(requested))
    return found


def scan_category(root, category):
    """Pair non-normal images one-to-one with GT before writing anything."""
    base = root / category
    pairs = []
    for split, kind in [("train", "good"), ("test", "good"), ("test", "bad")]:
        folder = base / split / kind
        files = sorted(p for p in folder.iterdir() if p.is_file() and
                       not p.name.startswith(".") and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files or len({p.stem for p in files}) != len(files):
            raise ValueError(f"Empty folder or duplicate image stems in {folder}")
        if kind == "bad":
            gt_dir = base / "ground_truth/bad"
            masks = [p for p in gt_dir.iterdir() if p.suffix.lower() == ".png" and
                     p.is_file() and not p.name.startswith(".")]
            by_stem = {p.stem: p for p in masks}
            if len(by_stem) != len(masks):
                raise ValueError(f"Duplicate GT stems in {gt_dir}")
            unpaired = set(by_stem) ^ {p.stem for p in files}
            if unpaired:
                raise ValueError(f"Unpaired images or GT in {base}: {sorted(unpaired)[:8]}")
        for image in files:
            gt = by_stem[image.stem] if kind == "bad" else None
            with Image.open(image) as src:
                size = src.size
                src.verify()
            if gt is not None:
                pixels = read_gt(gt)
                if pixels.shape != size[::-1] or not pixels.any():
                    raise ValueError(f"Empty or incorrectly sized GT: {gt}, expected size {size}")
            pairs.append((image, gt, size))
    if any(p.is_file() for p in (base / "train/bad").glob("*")):
        raise ValueError(f"{base} contains train/bad. Expected the official 1cls layout.")
    return pairs


def record(root, image, gt):
    rel = image.relative_to(root)
    category, split, kind, _ = rel.parts
    image_id = f"VisA_{category}_{split}_{kind}_{image.stem}"
    return {
        "id": image_id + "_MuSc", "image_id": image_id, "dataset": "VisA",
        "category": category, "source_split": split, "detector": "MuSc",
        "image": (Path("VisA/images") / rel).as_posix(),
        "gt_mask": (Path("VisA/gt_masks") / rel.with_suffix(".png")).as_posix(),
        "anomaly_map": (DETECTOR / "anomaly_maps" / rel.with_suffix(".npy")).as_posix(),
        "mask": (DETECTOR / "masks" / rel.with_suffix(".png")).as_posix(),
        "gt": int(gt is not None),
    }


def prepare(output, pairs, rows):
    for (image, gt, size), row in zip(pairs, rows):
        dest = output / row["image"]
        mask = output / row["gt_mask"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        mask.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, dest)
        if gt is None:
            Image.new("L", size, 0).save(mask)
        else:
            shutil.copyfile(gt, mask)


def fingerprint(pairs, rows):
    digest = hashlib.sha256(json.dumps(MODEL, sort_keys=True).encode())
    for (image, gt, _), row in zip(pairs, rows):
        digest.update(row["image"].encode())
        for path in (image, gt):
            if path:
                stat = path.stat()
                digest.update(f"/{stat.st_size}/{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def write_index(path, data, jsonl=False):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        if jsonl:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    tmp.replace(path)


def main():
    args = parse_args()
    source, output = args.input_root, args.output_root
    groups = {}
    total_bytes = 0
    print(f"VisA input: {source}\nMaskReview output: {output}")
    if args.stage != "prepare":
        print(f"MuSc repository: {args.musc_root}")
        required = ("models/backbone/open_clip/factory.py", "models/modules/_LNAMD.py",
                    "models/modules/_RsCIN.py")
        missing = [p for p in required if not (args.musc_root / p).is_file()]
        if missing:
            message = f"Missing MuSc modules under {args.musc_root}: {missing}. Check --musc-root."
            if args.stage == "all":
                raise FileNotFoundError(message)
            print("Warning:", message)
        checkpoint = args.clip_cache.expanduser() / "ViT-L-14-336px.pt"
        status = "found" if checkpoint.is_file() else "not cached, MuSc will try to download it during inference"
        print(f"CLIP weights: {checkpoint} ({status})")
    for name in categories(source, args.category):
        pairs = scan_category(source, name)
        groups[name] = pairs
        counts = Counter(f"{p.parent.parent.name}/{p.parent.name}" for p, _, _ in pairs)
        print(f"{name}: {len(pairs)}  {dict(counts)}", flush=True)
        total_bytes += sum(p.stat().st_size + w * h * 4 for p, _, (w, h) in pairs)
    print(f"Total: {sum(map(len, groups.values()))} images. Images + float32 maps: "
          f"{total_bytes / 2**30:.2f} GiB, excluding PNGs and scratch space.")
    largest = max(map(len, groups.values()))
    scratch = largest * len(MODEL["layers"]) * ((MODEL["size"] // 14)**2 + 1) * 1024 * 4
    print(f"Peak temporary CLIP features (fp32): {scratch / 2**30:.2f} GiB.")
    if args.stage == "check":
        return

    dest = output / DETECTOR
    index_path, config_path = dest / "metadata.jsonl", dest / "config.json"
    config = {
        "model": MODEL, "reference_group": "category (train + test)",
        "calibration": {"method": "2-fold stratified cross-fit pixel F1-max",
                        "seed": SEED, "comparison": ">=", "threshold_key": "target fold"},
        "bbox": "8-connected, no shared pixel, xyxy pixels, exclusive right/bottom",
        "categories": {},
    }
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if any(old.get(k) != config[k] for k in config if k != "categories"):
            raise ValueError("Incompatible build config. Choose a new --output-root.")
        config = old
    index = {}
    if index_path.exists():
        with index_path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                index.setdefault(row["category"], []).append(row)

    runner = None
    for name, pairs in groups.items():
        rows = [record(source, p, gt) for p, gt, _ in pairs]
        key = fingerprint(pairs, rows)
        saved = config["categories"].get(name, {})
        if not args.force and saved.get("source_key") == key and (
            [r["id"] for r in index.get(name, [])] == [r["id"] for r in rows]
        ) and all((output / r[k]).is_file() for r in rows
                  for k in ("image", "gt_mask", "anomaly_map", "mask")):
            print(f"{name}: already complete, skipped.")
            continue
        if args.stage == "prepare":
            if name in index:
                raise ValueError(f"{name} already indexed. Use --stage all to update it.")
            prepare(output, pairs, rows)
            print(f"{name}: copied images and ground truth.")
            continue
        if len(rows) < max(MODEL["rscin_k"]) or sum(r["gt"] for r in rows) < 2:
            raise ValueError(f"{name} needs >=9 images and >=2 anomalies for RsCIN and calibration")
        if runner is None:
            from musc_visa import MuScRunner
            runner = MuScRunner(args, MODEL)
        print(f"{name}: processing all {len(rows)} images together.", flush=True)
        dest.mkdir(parents=True, exist_ok=True)
        work = (args.work_dir or dest / ".work") / name / key
        paths = [p for p, _, _ in pairs]
        maps, scores = runner.infer(paths, work)
        # Invalidate an old entry before replacing any of its files.
        if name in index:
            del index[name]
            write_index(index_path, (r for c in sorted(index) for r in index[c]), jsonl=True)
        prepare(output, pairs, rows)
        for row, (_, _, size), small_map, score in zip(rows, pairs, maps, scores):
            target = output / row["anomaly_map"]
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, runner.resize(small_map, size))
            row["anomaly_score"] = float(score)
        thresholds = label_category(output, rows, SEED)
        counts = dict(Counter(row["mask_review"] for row in rows))
        config["categories"][name] = {
            "source_key": key, "images": len(rows), "thresholds": thresholds, "labels": counts,
        }
        index[name] = rows
        write_index(config_path, config)
        write_index(index_path, (r for c in sorted(index) for r in index[c]), jsonl=True)
        runner.clear_scores(work)
        if not args.work_dir:
            for folder in (work, work.parent, work.parent.parent):
                if not any(folder.iterdir()):
                    folder.rmdir()
        print(f"{name}: {counts}", flush=True)
    if args.stage == "all":
        print(f"Saved {sum(map(len, index.values()))} records in {index_path}")


if __name__ == "__main__":
    main()
