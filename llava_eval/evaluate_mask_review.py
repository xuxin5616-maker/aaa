import argparse
import json
import os
from pathlib import Path
import sys

from PIL import Image


MASK_REVIEW_PROMPT = """<image>

<image>
The first image is the original inspection image.
The second image 2 is the detector's prediction for the same image.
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Review prediction masks with LLaVA-NeXT.")
    parser.add_argument("--vision-tower-path", type=Path, default=MODEL_PATH.parent / SIGLIP_NAME,
                        help="Path to the local SigLIP checkpoint directory")
    args = parser.parse_args(argv)
    vision_path = args.vision_tower_path.expanduser().absolute()
    if "siglip" not in str(vision_path):
        raise ValueError(f"The bundled LLaVA loader expects a SigLIP directory path containing 'siglip': {vision_path}")
    if not (vision_path / "config.json").is_file():
        raise FileNotFoundError(f"Local SigLIP config.json not found in {vision_path}. Set --vision-tower-path to its checkpoint directory.")
    weight_files = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
    if not any((vision_path / name).is_file() for name in weight_files):
        raise FileNotFoundError(f"Local SigLIP weights not found in {vision_path}")

    with INPUT_JSON.open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream if line.strip()]

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
    sys.path.insert(0, str(PROJECT / "LLaVA-NeXT"))
    from simple_model_worker import SimpleModelWrapper

    worker = SimpleModelWrapper(model_path=str(MODEL_PATH), model_base=None, model_name=MODEL_PATH.name,
                                device="cuda", image_aspect_ratio="anyres_max_9", vision_tower_path=vision_path)
    for sample in samples:
        images = load_image_mask(find_image(DATA_ROOT, sample["image"]), DATA_ROOT / sample["mask"])
        _, answer = worker.single_qa({"text": MASK_REVIEW_PROMPT, "images": images, "use_pad_when_db": False,
                                      "temperature": 0.0, "top_p": 1.0, "max_new_tokens": 8})
        sample["ans"] = answer
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSON.open("w", encoding="utf-8") as stream:
        json.dump(samples, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

