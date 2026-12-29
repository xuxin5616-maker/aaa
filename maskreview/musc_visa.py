"""MuSc's CLIP, LNAMD and RsCIN, with memory-bounded mutual scoring."""

import math
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm


def mutual_scores(bank, chunk, fraction):
    """Match every other image in this category. Chunk only the distance matrix."""
    n, patches, dim = bank.shape
    k = int((n - 1) * fraction)
    if not k:
        raise ValueError("Too few reference images for MuSc")
    nearest = bank.new_empty((patches, n))
    result = bank.new_empty((n, patches))
    for i in tqdm(range(n), desc="MSM", leave=False):
        for j in range(0, n, chunk):
            ref = bank[j:j + chunk]
            distances = torch.cdist(bank[i], ref.reshape(-1, dim))
            nearest[:, j:j + len(ref)] = distances.view(patches, len(ref), patches).amin(-1)
            del distances
        nearest[:, i] = torch.inf
        # Keep the lowest 30% over the entire class, never per chunk.
        values = nearest.topk(k, largest=False, sorted=True).values
        result[i] = values.flip(-1).mean(-1)
    return result.cpu().double()


def load_modules(repo):
    repo = repo.resolve()
    backbone = repo / "models/backbone"
    if not (backbone / "open_clip/factory.py").is_file():
        raise FileNotFoundError(f"MuSc not found at {repo}. Set --musc-root to the MuSc checkout.")
    # The MuSc fork of OpenCLIP uses both absolute and relative imports.
    sys.path[:0] = [str(backbone), str(repo / "models/modules")]
    import open_clip
    from _LNAMD import LNAMD
    from _RsCIN import RsCIN

    if Path(open_clip.__file__).resolve().parent != backbone / "open_clip":
        raise ImportError("MuSc requires its own models/backbone/open_clip")
    return open_clip, LNAMD, RsCIN


class MuScRunner:
    def __init__(self, args, model):
        self.args = args
        self.cfg = model
        open_clip, self.lnamd, self.rscin = load_modules(args.musc_root)
        if not torch.cuda.is_available():
            raise RuntimeError("MuSc needs a CUDA device for full VisA inference. "
                               "Use --stage check or prepare for CPU-only data preparation.")
        self.device = torch.device("cuda:0")
        print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}, "
              f"using logical cuda:0 ({torch.cuda.get_device_name(0)})", flush=True)
        print(f"Loading {model['backbone']} from {args.clip_cache}", flush=True)
        clip, _, self.transform = open_clip.create_model_and_transforms(
            model["backbone"], model["size"], pretrained=model["pretrained"],
            cache_dir=str(args.clip_cache.expanduser())
        )
        self.clip = clip.eval().to(self.device)

    def batches(self, n):
        for start in range(0, n, self.args.batch_size):
            yield slice(start, min(start + self.args.batch_size, n))

    def extract(self, paths, directory):
        """Use scratch files to avoid keeping all four layers in RAM."""
        layers = self.cfg["layers"]
        patches = {}
        embeddings = []
        for batch in tqdm(list(self.batches(len(paths))), desc="CLIP"):
            images = []
            for path in paths[batch]:
                with Image.open(path) as src:
                    images.append(self.transform(src.convert("RGB")))
            with torch.autocast("cuda", enabled=self.device.type == "cuda"):
                cls, tokens = self.clip.encode_image(torch.stack(images).to(self.device), layers)
                cls = F.normalize(cls, dim=-1)
            if len(tokens) != len(layers):
                raise ValueError(f"CLIP returned {len(tokens)} layers, expected {len(layers)}")
            if not patches:
                needed = len(paths) * sum(t[0].numel() * t.element_size() for t in tokens)
                free = shutil.disk_usage(directory).free
                if free < needed:
                    raise OSError(f"CLIP features need {needed / 2**30:.2f} GiB, "
                                  f"only {free / 2**30:.2f} GiB available. Change --work-dir.")
            embeddings.append(cls.cpu().numpy())
            for layer, tensor in zip(layers, tokens):
                data = tensor.cpu().numpy()
                if layer not in patches:
                    patches[layer] = np.lib.format.open_memmap(
                        Path(directory) / f"tokens-{layer}.npy", mode="w+", dtype=data.dtype,
                        shape=(len(paths), *data.shape[1:]),
                    )
                patches[layer][batch] = data
        return patches, np.concatenate(embeddings)

    def score_layer(self, patches, layer, radius):
        n, length, dim = patches.shape
        aggregator = self.lnamd(device=self.device, feature_dim=dim,
                                feature_layer=[layer], r=radius)
        bank = torch.empty((n, length - 1, dim), device=self.device, dtype=torch.float32)
        for batch in self.batches(n):
            tokens = torch.from_numpy(patches[batch]).to(self.device)
            with torch.autocast("cuda", enabled=self.device.type == "cuda"):
                values = aggregator._embed([tokens])[:, :, 0, :]
                bank[batch] = F.normalize(values, dim=-1).to(self.device)
        return mutual_scores(bank, self.args.ref_chunk, self.cfg["topmin_max"])

    def score_paths(self, work):
        for radius in self.cfg["r"]:
            for layer in self.cfg["layers"]:
                yield radius, layer, work / f"msm-r{radius}-layer{layer}.npy"

    def clear_scores(self, work):
        for _, _, path in self.score_paths(work):
            path.unlink(missing_ok=True)

    @torch.no_grad()
    def infer(self, paths, work):
        work.mkdir(parents=True, exist_ok=True)
        results = []
        with TemporaryDirectory(dir=work) as scratch:
            patches, embeddings = self.extract(paths, scratch)
            for radius, layer, path in self.score_paths(work):
                if path.exists() and not self.args.force:
                    print(f"  resume r={radius}, layer={layer}", flush=True)
                    scores = torch.from_numpy(np.load(path))
                else:
                    print(f"  scoring r={radius}, layer={layer}", flush=True)
                    scores = self.score_layer(patches[layer], layer, radius)
                    if not torch.isfinite(scores).all():
                        raise ValueError(f"Invalid scores for r={radius}, layer={layer}")
                    temp = path.with_suffix(".tmp.npy")
                    np.save(temp, scores.numpy())
                    temp.replace(path)
                results.append(scores)
            del patches
        merged = torch.stack(results).mean(0)
        side = math.isqrt(merged.shape[1])
        maps = merged.reshape(len(paths), 1, side, side)
        peaks = []
        for batch in self.batches(len(paths)):
            resized = self.to_model_size(maps[batch])
            peaks.append(resized.amax(dim=(1, 2, 3)).numpy())
        peaks = np.concatenate(peaks)
        if np.ptp(peaks) == 0:
            raise ValueError("Constant anomaly scores, cannot normalize for RsCIN")
        image_scores = self.rscin(peaks, embeddings, k_list=self.cfg["rscin_k"])
        if len(image_scores) != len(paths) or not np.isfinite(image_scores).all():
            raise ValueError("Invalid RsCIN scores")
        return maps, image_scores

    def to_model_size(self, maps):
        return F.interpolate(maps, size=self.cfg["size"], mode="bilinear", align_corners=True)

    def resize(self, small_map, size):
        # Preserve MuSc's 518 x 518 prediction, then align to the original GT.
        large = self.to_model_size(small_map.unsqueeze(0))
        original = F.interpolate(large.float(), size=size[::-1], mode="bilinear", align_corners=True)
        return original[0, 0].numpy()
