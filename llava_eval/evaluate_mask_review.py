import argparse
import os
from pathlib import Path
import sys

from PIL import Image


MASK_REVIEW_PROMPT = """<image>

<image>
The first image is the original inspection image.
The second image is the detector's prediction for the same image.
White marks regions flagged by the detector. Black marks unflagged regions.

Inspect the entire original image and compare it with the prediction.
A false alarm occurs when the detector flags a normal region as defective.
A miss occurs when a visible defect has no corresponding white region.
Judge at the defect-region level. Ignore minor boundary differences.

Which result describes the prediction?
A. No false alarm and no miss
B. False alarm only
C. Miss only
D. Both a false alarm and a miss

Reply with exactly one letter: A, B, C, or D."""

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/yz/xxy/data/datasets/Traid_eval_data/mvtec")
INPUT_JSON = DATA_ROOT / "question_musc.jsonl"
MODEL_PATH = Path("/home/yz/xxy/data/checkpoints/llava-next-interleave-qwen-7b")
OUTPUT_JSON = PROJECT / "outputs" / "llava_revview.json"
SIGLIP_NAME = "siglip-so400m-patch14-384"
ANYRES = "anyres_max_9"


def load_image_mask(image_path, predicted_mask_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    with Image.open(predicted_mask_path) as source:
        mask = source.convert("RGB")
    if image.size != mask.size:
        raise ValueError(f"Image and mask sizes differ: {image_path} {image.size}, {predicted_mask_path} {mask.size}")
    return [image, mask]


def find_image(root, filename):
    for path in (root / filename, root / "imgs" / filename, root / "img" / filename):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Image {filename!r} not found under {root}, imgs/ or img/")


def resolve_vision_tower(path):
    vision_path = path.expanduser().absolute()
    if "siglip" not in str(vision_path):
        raise ValueError(f"The bundled LLaVA loader expects a SigLIP directory path containing 'siglip': {vision_path}")
    if not (vision_path / "config.json").is_file():
        raise FileNotFoundError(f"Local SigLIP config.json not found in {vision_path}. Set --vision-tower-path to its checkpoint directory.")
    weight_files = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
    if not any((vision_path / name).is_file() for name in weight_files):
        raise FileNotFoundError(f"Local SigLIP weights not found in {vision_path}")
    return vision_path


def review_inputs(data_root, sample, use_randomroi):
    images = load_image_mask(find_image(data_root, sample["image"]), data_root / sample["mask"])
    inputs = {
        "text": MASK_REVIEW_PROMPT,
        "images": images,
        "use_pad_when_db": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_new_tokens": 8,
    }
    if use_randomroi:
        roi_mask = images[1].convert("L")
        # An empty guidance mask disables extra crops for the second image.
        inputs["masks"] = [roi_mask, Image.new("L", roi_mask.size)]
    return inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Review prediction masks with LLaVA-NeXT.")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--vision-tower-path", type=Path, help="Local SigLIP checkpoint directory")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--input", type=Path, help="Defaults to DATA_ROOT/question_musc.jsonl")
    parser.add_argument(
        "--image-aspect-ratio",
        choices=(ANYRES, "anyres_max_9_randomroi", "randomroi"),
        default=ANYRES,
    )
    parser.add_argument("--labels", type=Path, help="Reference labels, used by default for either ROI mode")
    parser.add_argument("--output", type=Path, help="Prediction JSON path")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N samples")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    from qwen.score_mask_review import (
        DEFAULT_LABELS,
        index_rows,
        match_labels,
        print_summary,
        read_rows,
        summarize,
        write_json,
    )

    aspect = args.image_aspect_ratio
    use_randomroi = "randomroi" in aspect
    input_path = args.input or args.data_root / INPUT_JSON.name
    default_output = OUTPUT_JSON
    if use_randomroi:
        default_output = OUTPUT_JSON.with_name(f"llava_review_{aspect}.json")
    if args.limit is not None:
        default_output = default_output.with_name(f"{default_output.stem}_first_{args.limit}.json")
    output_path = args.output or default_output
    metrics_path = output_path.with_name(f"{output_path.stem}_metrics.json")
    label_path = args.labels or (DEFAULT_LABELS if use_randomroi else None)
    inputs = {input_path.resolve()}
    outputs = {output_path.resolve()}
    if label_path is not None:
        inputs.add(label_path.resolve())
        outputs.add(metrics_path.resolve())
    if inputs & outputs:
        parser.error("Output files must differ from the input and label files")

    vision_path = resolve_vision_tower(args.vision_tower_path or args.model_path.parent / SIGLIP_NAME)
    samples = read_rows(input_path)[: args.limit]
    if label_path is not None:
        predictions = index_rows(samples)
        labels = match_labels(predictions, read_rows(label_path), allow_subset=args.limit is not None)

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
    sys.path.insert(0, str(PROJECT / "LLaVA-NeXT"))
    from simple_model_worker import SimpleModelWrapper

    print(f"Image mode: {aspect} | CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    worker = SimpleModelWrapper(
        model_path=str(args.model_path),
        model_base=None,
        model_name=args.model_path.name,
        device="cuda",
        image_aspect_ratio=aspect,
        vision_tower_path=vision_path,
    )
    for sample in samples:
        _, answer = worker.single_qa(review_inputs(args.data_root, sample, use_randomroi))
        sample["ans"] = answer
    write_json(output_path, samples)
    print(f"Predictions: {output_path}")
    if label_path is not None:
        summary = summarize(predictions, labels)
        write_json(metrics_path, summary)
        print_summary(summary)
        print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()

