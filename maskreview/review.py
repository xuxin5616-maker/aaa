"""Calibrate MuSc maps and label unmatched, 8-connected defect regions."""

import random

import cv2
import numpy as np
from PIL import Image


LABELS = {
    (False, False): "No false alarm and no miss",
    (True, False): "False alarm only",
    (False, True): "Miss only",
    (True, True): "Both a false alarm and a miss",
}


def read_gt(path):
    with Image.open(path) as image:
        # Keep the indices of palette masks. Converting to grayscale loses them.
        pixels = np.asarray(image)
    if pixels.ndim != 2:
        raise ValueError(f"Expected single-channel or indexed GT at {path}")
    return pixels != 0


def unmatched_boxes(mask, other):
    if not mask.any():
        return []
    count, components, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    hits = np.bincount(components[other], minlength=count)
    boxes = []
    for i in range(1, count):
        if hits[i] == 0:
            x, y, w, h = stats[i, :4].tolist()
            boxes.append([x, y, x + w, y + h])
    return boxes


def review(pred, gt):
    over = unmatched_boxes(pred, gt)
    miss = unmatched_boxes(gt, pred)
    return {
        "mask_review": LABELS[bool(over), bool(miss)],
        "over_detection_bbox": over,
        "miss_detection_bbox": miss,
    }


def fold_ids(rows, seed):
    """Only split for calibration. MuSc has already seen the entire category."""
    rng = random.Random(seed)
    result = {}
    for gt in (0, 1):
        ids = sorted(row["id"] for row in rows if row["gt"] == gt)
        if gt and len(ids) < 2:
            raise ValueError("Need at least two anomalous images per category for calibration")
        rng.shuffle(ids)
        result.update((key, i % 2) for i, key in enumerate(ids))
    return result


def pixel_f1_threshold(root, rows):
    """Find the exact pixel F1 optimum without sorting billions of background pixels."""
    # A threshold admitting only additional negatives cannot improve F1. Thus
    # only scores at true defect pixels are needed as candidate thresholds.
    positive = []
    for row in rows:
        if row["gt"]:
            scores = np.load(root / row["anomaly_map"], mmap_mode="r")
            positive.append(scores[read_gt(root / row["gt_mask"])])
    if not positive or not any(a.size for a in positive):
        raise ValueError("No positive GT pixels in calibration fold")
    thresholds, counts = np.unique(np.concatenate(positive), return_counts=True)
    del positive
    tp = np.cumsum(counts[::-1], dtype=np.int64)[::-1]

    # Each score votes for every candidate <= it. Accumulate right endpoints,
    # then take one reverse cumulative sum. Batch the histogram updates.
    hist = np.zeros(len(thresholds) + 1, dtype=np.int64)
    batch = []
    for i, row in enumerate(rows):
        scores = np.load(root / row["anomaly_map"], mmap_mode="r")
        batch.append(np.searchsorted(thresholds, scores[scores >= thresholds[0]], side="right"))
        if len(batch) == 8 or i + 1 == len(rows):
            hist += np.bincount(np.concatenate(batch), minlength=len(hist))
            batch.clear()
    predicted = np.cumsum(hist[:0:-1], dtype=np.int64)[::-1]
    f1 = 2.0 * tp / (tp[0] + predicted)
    return float(thresholds[f1.argmax()])


def label_category(root, rows, seed):
    folds = fold_ids(rows, seed)
    cutoffs = {}
    for target in (0, 1):
        calibration = [row for row in rows if folds[row["id"]] != target]
        cutoffs[target] = pixel_f1_threshold(root, calibration)
        print(f"  fold {target} uses threshold {cutoffs[target]:.8g} from fold {1 - target}")
    for row in rows:
        scores = np.load(root / row["anomaly_map"], mmap_mode="r")
        gt = read_gt(root / row["gt_mask"])
        if scores.shape != gt.shape or not np.isfinite(scores).all():
            raise ValueError(f"Invalid anomaly map at {row['anomaly_map']}")
        pred = scores >= cutoffs[folds[row["id"]]]
        path = root / row["mask"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred.astype(np.uint8) * 255).save(path)
        row.update(review(pred, gt))
    return cutoffs
