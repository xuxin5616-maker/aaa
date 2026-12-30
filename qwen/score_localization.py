from pathlib import Path
from tempfile import mkdtemp

from PIL import Image, ImageDraw

from mask_review_localization import ERROR_TYPES, location_summary
from score_mask_review import PREDICTION_LABELS, divide


DEFAULT_GROUND_TRUTH_ROOT = Path("/home/yz/xxy/data/datasets/MVTec-AD")
ERROR_COLORS = {"false_alarm": "#ff6400", "miss": "#00a8ff"}
BBOX_IOU_THRESHOLD = 0.5


def read_mask(path, size=None):
    with Image.open(path) as source:
        mask = source.convert("L")
    if size is not None and mask.size != size:
        raise ValueError(f"Expected mask size {size}, got {mask.size} at {path}")
    return mask


def ground_truth_path(origin_path, ground_truth_root):
    origin = Path(origin_path)
    test_dir = origin.parent.parent
    if test_dir.name != "test":
        raise ValueError(f"Expected a MVTec origin_path under test/<defect>/, got {origin_path!r}")
    return ground_truth_root / test_dir.parent / "ground_truth" / origin.parent.name / f"{origin.stem}_mask.png"


def unmatched_boxes(mask, other, cv2, np):
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    overlap = np.bincount(components[other], minlength=count)
    height, width = mask.shape
    return [
        (1000 * left / width, 1000 * top / height, 1000 * (left + w) / width, 1000 * (top + h) / height)
        for component, (left, top, w, h, _) in enumerate(stats[1:].tolist(), start=1)
        if overlap[component] == 0
    ]


def load_reference_locations(samples, labels, data_root, ground_truth_root):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Localization scoring requires OpenCV. Install opencv-python-headless in your environment.") from error
    import numpy as np

    references = {}
    for key, row in samples.items():
        predicted_mask = read_mask(data_root / row["mask"])
        truth_path = None if int(row["gt"]) == 0 else ground_truth_path(row["origin_path"], ground_truth_root)
        true_mask = Image.new("L", predicted_mask.size) if truth_path is None else read_mask(truth_path, predicted_mask.size)
        pred = np.asarray(predicted_mask) > 0
        truth = np.asarray(true_mask) > 0
        boxes = {
            "false_alarm": unmatched_boxes(pred, truth, cv2, np),
            "miss": unmatched_boxes(truth, pred, cv2, np),
        }
        if {kind for kind, locations in boxes.items() if locations} != set(ERROR_TYPES[labels[key]]):
            raise ValueError(f"Ground-truth masks disagree with the classification label for {key!r}")
        references[key] = (truth_path, boxes)
    return references


def bbox_iou(first, second):
    x0, y0, x1, y1 = first
    a0, b0, a1, b1 = second
    overlap = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
    return overlap / ((x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - overlap)


def grid_cell(box):
    x0, y0, x1, y1 = box
    col = min(2, int((x0 + x1) * 3 / 2000))
    row = min(2, int((y0 + y1) * 3 / 2000))
    return row * 3 + col + 1


def cell_box(cell):
    row, col = divmod(cell - 1, 3)
    return col * 1000 / 3, row * 1000 / 3, (col + 1) * 1000 / 3, (row + 1) * 1000 / 3


def render_mask(mask, annotations, mode):
    panel = mask.convert("RGB")
    draw = ImageDraw.Draw(panel)
    width, height = panel.size
    stroke = max(1, min(width, height) // 128)
    if mode == "grid":
        for boundary in (1, 2):
            x, y = width * boundary // 3, height * boundary // 3
            draw.line((x, 0, x, height - 1), fill="gray")
            draw.line((0, y, width - 1, y), fill="gray")
    drawn = set()
    for kind, locations in annotations.items():
        for position in locations:
            box = cell_box(position) if mode == "grid" else position
            x0, y0, x1, y1 = box
            pixels = (
                round(x0 * (width - 1) / 1000), round(y0 * (height - 1) / 1000),
                round(x1 * (width - 1) / 1000), round(y1 * (height - 1) / 1000),
            )
            left, top, right, bottom = pixels
            if pixels in drawn and min(right - left, bottom - top) > 2 * stroke:
                pixels = (left + stroke, top + stroke, right - stroke, bottom - stroke)
            drawn.add(pixels)
            draw.rectangle(pixels, outline=ERROR_COLORS[kind], width=stroke)
    return panel


def write_visualization(path, image, prediction, truth):
    width, height = image.size
    canvas = Image.new("RGB", (3 * width + 4, height), "white")
    for index, panel in enumerate((image, prediction, truth)):
        canvas.paste(panel, (index * (width + 2), 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def score_and_visualize(mode, samples, labels, references, data_root, out_dir, find_image, *, visualize=True):
    if visualize:
        visualizations = out_dir / "visualizations"
        visualizations.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix="run_", dir=visualizations))
    metrics = location_summary(samples.values(), mode)
    for kind in ERROR_TYPES["D"]:
        metrics[kind].update(support=0, localized_on_positive=0, hits=0)

    for number, (key, row) in enumerate(samples.items(), start=1):
        truth_path, boxes = references[key]
        expected = {
            kind: sorted({grid_cell(box) for box in positions}) if mode == "grid" else positions
            for kind, positions in boxes.items()
        }
        predicted = row.get("localization", {})
        row["reference_localization"] = {kind: positions for kind, positions in expected.items() if positions}
        for kind, positions in row["reference_localization"].items():
            marker = predicted.get(kind)
            metrics[kind]["support"] += 1
            if marker is not None:
                metrics[kind]["localized_on_positive"] += 1
                if mode == "grid":
                    correct = marker in positions
                else:
                    correct = any(bbox_iou(marker, target) >= BBOX_IOU_THRESHOLD for target in positions)
                metrics[kind]["hits"] += int(correct)

        if not visualize:
            continue
        with Image.open(find_image(data_root, row["image"])) as source:
            image = source.convert("RGB")
        predicted_mask = read_mask(data_root / row["mask"], image.size)
        true_mask = Image.new("L", image.size) if truth_path is None else read_mask(truth_path, image.size)
        category = run_dir / f"true_{PREDICTION_LABELS[labels[key]]}" / f"pred_{PREDICTION_LABELS[row['ans']]}"
        path = category / f"{number:04d}_{Path(row['image']).stem}.png"
        prediction_panel = render_mask(predicted_mask, {kind: [marker] for kind, marker in predicted.items()}, mode)
        truth_panel = render_mask(true_mask, expected, mode)
        write_visualization(path, image, prediction_panel, truth_panel)
        row["visualization"] = path.relative_to(out_dir).as_posix()

    for kind in ERROR_TYPES["D"]:
        result = metrics[kind]
        result["accuracy"] = divide(result["hits"], result["support"])
        result["accuracy_given_location"] = divide(result["hits"], result["localized_on_positive"])
    hits = sum(metrics[kind]["hits"] for kind in ERROR_TYPES["D"])
    support = sum(metrics[kind]["support"] for kind in ERROR_TYPES["D"])
    metrics.update(hits=hits, support=support, accuracy=divide(hits, support))
    metrics["criterion"] = "Reference error center in the predicted cell" if mode == "grid" else "IoU >= 0.5 with a reference error box"
    if visualize:
        metrics["visualizations"] = run_dir.relative_to(out_dir).as_posix()
    return metrics
