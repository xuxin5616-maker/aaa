"""Local CPU regression tests. No pretrained weights or real data required."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

import build_visa
from review import LABELS, fold_ids, pixel_f1_threshold, read_gt, review


def create_source(root, category):
    rng = np.random.default_rng(1)
    base = root / category
    for split, kind, count in [("train", "good", 5), ("test", "good", 2), ("test", "bad", 4)]:
        directory = base / split / kind
        directory.mkdir(parents=True)
        for i in range(count):
            rgb = rng.integers(0, 256, size=(25, 33, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(directory / f"{i:03}.JPG")
            if kind == "bad":
                mask = np.zeros((25, 33), dtype=np.uint8)
                mask[2:5, 3:9] = 3
                mask[12:14, 15:18] = 17
                gt = base / "ground_truth/bad"
                gt.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(gt / f"{i:03}.png")


class TestVisA(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "1cls"
        self.output = self.root / "MaskReview"
        create_source(self.source, "candle")

    def run_cli(self, *args):
        with patch.object(sys, "argv", ["build_visa.py", "--input-root", str(self.source),
                                       "--output-root", str(self.output), *args]):
            build_visa.main()

    def test_scan_and_prepare(self):
        self.run_cli("--stage", "check")
        self.assertFalse(self.output.exists())
        self.run_cli("--stage", "prepare")
        vis = self.output / "VisA"
        for img in self.source.glob("*/*/*/*.JPG"):
            self.assertEqual(img.read_bytes(), (vis / "images" / img.relative_to(self.source)).read_bytes())
        self.assertEqual((self.source / "candle/ground_truth/bad/000.png").read_bytes(),
                         (vis / "gt_masks/candle/test/bad/000.png").read_bytes())
        self.assertFalse(read_gt(vis / "gt_masks/candle/train/good/000.png").any())
        self.assertEqual(len(list((vis / "gt_masks").rglob("*.png"))), 11)
        bad_gt = self.source / "candle/ground_truth/bad/000.png"
        Image.new("L", (1, 1), 255).save(bad_gt)
        with self.assertRaisesRegex(ValueError, "incorrectly sized"):
            self.run_cli("--stage", "check")
        bad_gt.unlink()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            self.run_cli("--stage", "check")

    def test_review(self):
        gt = np.zeros((10, 15), dtype=bool)
        gt[0:2, 0:2] = True
        pred = np.zeros_like(gt)
        pred[1, 1] = pred[2, 2] = True
        self.assertEqual(review(pred, gt)["mask_review"], LABELS[False, False])
        pred[7:, 13:] = True
        self.assertEqual(review(pred, gt)["mask_review"], LABELS[True, False])
        self.assertEqual(review(gt, pred)["mask_review"], LABELS[False, True])
        gt[6, 1] = True
        self.assertEqual(review(pred, gt), {
            "mask_review": LABELS[True, True],
            "over_detection_bbox": [[13, 7, 15, 10]], "miss_detection_bbox": [[1, 6, 2, 7]],
        })

    def test_exact_threshold_and_folds(self):
        rng = np.random.default_rng(32)
        rows = []
        for i in range(23):
            row = dict(id=str(i), anomaly_map=f"{i}.npy", gt_mask=f"{i}.png", gt=int(i % 3 == 0))
            np.save(self.root / row["anomaly_map"], rng.integers(0, 10, (4, 8)).astype("f") / 10)
            Image.fromarray(rng.integers(0, 2, (4, 8), dtype="uint8") * row["gt"]).save(
                self.root / row["gt_mask"])
            rows.append(row)
        folds = fold_ids(rows, 42)
        self.assertEqual(folds, fold_ids(list(reversed(rows)), 42))
        for fold in (0, 1):
            subset = [r for r in rows if folds[r["id"]] == fold]
            a = np.stack([np.load(self.root / r["anomaly_map"]) for r in subset])
            g = np.stack([read_gt(self.root / r["gt_mask"]) for r in subset])
            best = max(np.unique(a), key=lambda t: 2 * ((a >= t) & g).sum() / ((a >= t).sum() + g.sum()))
            self.assertEqual(pixel_f1_threshold(self.root, subset), best)

    def test_musc_cpu(self):
        repo = Path(os.environ.get("MUSC_ROOT", build_visa.MUSC_ROOT))
        if not (repo / "models/modules/_MSM.py").is_file():
            self.skipTest("Set MUSC_ROOT to run the official MuSc comparison")
        import torch
        import musc_visa

        clip, lnamd, rscin = musc_visa.load_modules(repo)
        from _MSM import compute_scores_fast

        torch.manual_seed(123)
        torch.set_num_threads(2)
        bank = torch.nn.functional.normalize(torch.rand(11, 36, 16), dim=-1)
        reference = torch.stack([compute_scores_fast(bank, i, "cpu") for i in range(len(bank))])
        for chunk in (1, 4, 32):
            result = musc_visa.mutual_scores(bank, chunk, 0.3)
            torch.testing.assert_close(result.float(), reference, atol=1e-6, rtol=1e-5)

        # Exercise the real MuSc OpenCLIP / LNAMD / RsCIN interfaces at tiny dimensions.
        def init(runner, args, model):
            runner.args, runner.cfg = args, dict(model, size=32)
            runner.device = torch.device("cpu")
            runner.lnamd, runner.rscin = lnamd, rscin
            runner.transform = clip.image_transform(32, is_train=False)
            runner.clip = clip.CLIP(
                embed_dim=32, vision_cfg=dict(layers=24, width=64, patch_size=8, image_size=32),
                text_cfg=dict(layers=1, width=64, heads=1, vocab_size=64, context_length=16)
            ).eval()

        with patch.object(musc_visa.MuScRunner, "__init__", init):
            self.run_cli("--category", "candle", "--ref-chunk", "3")
            create_source(self.source, "pcb1")
            self.run_cli()
        with patch.object(musc_visa.MuScRunner, "__init__", side_effect=AssertionError):
            self.run_cli()
        dest = self.output / "VisA/MuSc"
        rows = [json.loads(s) for s in (dest / "metadata.jsonl").read_text().splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), 22)
        self.assertEqual(len(rows), 22)
        for row in rows:
            self.assertEqual(len(row), 15)
            self.assertIn(row["mask_review"], LABELS.values())
            self.assertTrue(np.isfinite(row["anomaly_score"]))
            self.assertEqual(np.load(self.output / row["anomaly_map"]).shape, (25, 33))
            with Image.open(self.output / row["mask"]) as mask:
                self.assertTrue(set(np.unique(mask)) <= {0, 255})
                self.assertEqual(mask.size, (33, 25))
        self.assertFalse((dest / "visualization").exists())


if __name__ == "__main__":
    unittest.main()
