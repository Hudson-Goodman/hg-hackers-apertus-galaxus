"""Orient Anything as a perspective cue for the pointer head (train.py --orient_cues).

Orient Anything predicts where an object's front points (azimuth), from how high the camera looks (polar) and the image
tilt (rotation), each as a probability distribution, plus how sure it is. It is zero-shot: it never sees our labels, so
cues for train images cannot leak and can be computed once for every image.

Measured on train (5 folds by product, metric.py, 7,552 scored perspective cells, a gradient-boosting probe on the cue
plus category/type, no Apertus): V2 0.688 macro F1, V1 Large 0.640, V1 Small 0.570; category/type alone 0.290.
Report: apertus-hack outputs/orient/results.md. 36 of the 58 numbers (azimuth and polar distributions) carry it all.

1) Precompute (GPU; once for train and dev, and for final after the passphrase, before predicting):

    python orient_cue.py --csv data/raw/train.csv --root data/raw/ --model v2 --v2_repo third_party/Orient-Anything-V2 \
        --out work/cues/train_v2.npz
    python orient_cue.py --csv data/raw/dev.csv --images data/raw/dev_images --model v2 --v2_repo ... --out work/cues/dev_v2.npz

   V2 needs the authors' code at the commit we tested, and einops:
    git clone https://github.com/SpatialVision/Orient-Anything-V2 third_party/Orient-Anything-V2
    git -C third_party/Orient-Anything-V2 checkout 73b11c9dc83e84daeb563d0c766831f2c66b0a18
    touch third_party/Orient-Anything-V2/{utils,vggt}/__init__.py ; pip install einops
   Weights download from Hugging Face on first use (V2 5 GB, CC-BY-4.0; V1 from Viglong/Orient-Anything) and load with
   weights_only=True. Speed: V2 ~150 ms/img on an L4 (bf16), V1 Large ~36 ms on an M4 GPU, V1 Small ~8 ms on a CPU.
   --model v1_large (or v1_small) needs no extra code and is the cheap fallback.

2) Train / predict with the cue: train.py --head pointer --orient_cues work/cues/train_v2.npz,work/cues/dev_v2.npz
   The FIRST file must be train: its mean and std standardise every file, so training and prediction see the same scale.

The cue files hold per-image model outputs for competition images: keep them out of git (work/ is ignored).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------------------------------------------------
# The cue: 58 numbers per image, same definition as apertus-hack src/lanes/orient.py (checked there by unit tests).
AZ_BINS, POLAR_BINS, ROT_BINS = 24, 12, 12
CUE_NAMES = (
    *[f"az_{i * 15:03d}" for i in range(AZ_BINS)],
    *[f"polar_{i * 15 - 90:+03d}" for i in range(POLAR_BINS)],
    *[f"rot_b{i:02d}" for i in range(ROT_BINS)],
    "az_sin", "az_cos", "polar_deg", "rot_sin", "rot_cos",
    "az_peak", "az_entropy", "sym_180", "sym_90", "confidence",
)
SIDE = 518  # largest input any model reads (V2); V1 resizes further to 224


def opaque_rgb(image: Image.Image) -> Image.Image:
    """RGB with transparency composited onto white (a plain convert("RGB") turns it black)."""
    if image.mode not in ("RGBA", "LA", "P", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    return canvas.convert("RGB")


def square_pad(rgb: Image.Image, fill: float = 0.85) -> Image.Image:
    """Photo centred on a square canvas, longer side at 85% (the authors' demo framing). Pad = median border colour."""
    array = np.asarray(rgb.convert("RGB"))
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    colour = tuple(int(v) for v in np.median(border, axis=0))
    side = int(round(max(rgb.size) / fill))
    canvas = Image.new("RGB", (side, side), colour)
    canvas.paste(rgb.convert("RGB"), ((side - rgb.width) // 2, (side - rgb.height) // 2))
    return canvas


def prepare(path: str) -> Image.Image:
    """The lane's input: the ORIGINAL photo (not the 256 px Apertus view), padded, at most 518 px."""
    with Image.open(path) as image:
        padded = square_pad(opaque_rgb(image))
    return padded.resize((SIDE, SIDE), Image.Resampling.BICUBIC) if padded.width > SIDE else padded


def _softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def _pool(p, bins, shift=0):
    return (np.roll(p, shift, axis=1) if shift else p).reshape(len(p), bins, -1).sum(axis=2)


def _peak_share(az, half=15):
    idx = (az.argmax(axis=1)[:, None] + np.arange(-half, half + 1)[None, :]) % az.shape[1]
    return np.take_along_axis(az, idx, axis=1).sum(axis=1)


def _self_overlap(az, deg):
    return (az * np.roll(az, deg, axis=1)).sum(axis=1) / np.maximum((az * az).sum(axis=1), 1e-12)


def cue_vector(raw: dict) -> np.ndarray:
    """[N, 58] float32 from the model's distributions (az [N,360], polar [N,180], rot [N,R], confidence [N] or None)."""
    az, polar, rot = raw["az"], raw["polar"], raw["rot"]
    az_deg = az.argmax(axis=1).astype(np.float64)
    polar_deg = polar.argmax(axis=1) - polar.shape[1] / 2
    rot_deg = rot.argmax(axis=1) - rot.shape[1] / 2
    peak = _peak_share(az)
    entropy = -(az * np.log(az + 1e-12)).sum(axis=1) / np.log(az.shape[1])
    confidence = raw.get("confidence")
    confidence = peak if confidence is None else np.asarray(confidence)
    cols = [_pool(az, AZ_BINS, 7), _pool(polar, POLAR_BINS), _pool(rot, ROT_BINS),
            np.sin(np.radians(az_deg))[:, None], np.cos(np.radians(az_deg))[:, None], (polar_deg / 90.0)[:, None],
            np.sin(np.radians(rot_deg))[:, None], np.cos(np.radians(rot_deg))[:, None],
            peak[:, None], entropy[:, None], _self_overlap(az, 180)[:, None], _self_overlap(az, 90)[:, None],
            confidence[:, None]]
    out = np.concatenate(cols, axis=1).astype(np.float32)
    assert out.shape[1] == len(CUE_NAMES), out.shape
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Models
V1 = {"v1_small": ("small", "cropsmallEx03/dino_weight.pt"), "v1_large": ("large", "croplargeEX2/dino_weight.pt")}
_RENAMES = (("attention.attention.query.", "attention.q_proj."), ("attention.attention.key.", "attention.k_proj."),
            ("attention.attention.value.", "attention.v_proj."), ("attention.output.dense.", "attention.o_proj."))


class OrientModel:
    """__call__(list of prepared PIL images) -> dict az/polar/rot probabilities and confidence (None for V2)."""

    def __init__(self, name: str, device: str = "cuda", v2_repo: str | None = None):
        import torch
        from huggingface_hub import hf_hub_download

        self.torch, self.device, self.name = torch, device, name
        if name in V1:
            from torch import nn
            from transformers import AutoImageProcessor, Dinov2Model

            size, filename = V1[name]
            backbone = f"facebook/dinov2-{size}"
            state = torch.load(hf_hub_download("Viglong/Orient-Anything", filename), map_location="cpu", weights_only=True)
            out_dim, width = state["down_sampler.net2.0.weight"].shape[0], state["down_sampler.net1.0.weight"].shape[1]

            class Head(nn.Module):  # the authors' MLP_dim, same parameter names
                def __init__(s):
                    super().__init__()
                    s.net1 = nn.Sequential(nn.Linear(width, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU(inplace=True))
                    s.net2 = nn.Sequential(nn.Linear(out_dim, out_dim), nn.BatchNorm1d(out_dim))

                def forward(s, x):
                    return s.net2(s.net1(x))

            class Net(nn.Module):  # the authors' DINOv2_MLP at inference: CLS token -> head
                def __init__(s):
                    super().__init__()
                    s.dinov2, s.down_sampler = Dinov2Model.from_pretrained(backbone), Head()

                def forward(s, pixel_values):
                    return s.down_sampler(s.dinov2(pixel_values=pixel_values).last_hidden_state[:, 0, :])

            net = Net()
            keys = set(net.state_dict())
            fixed = {}
            for k, v in state.items():  # transformers 5.x renamed DINOv2 attention weights; same tensors
                for old, new in _RENAMES:
                    if k not in keys and old in k and k.replace(old, new) in keys:
                        k = k.replace(old, new)
                        break
                fixed[k] = v
            missing, unexpected = net.load_state_dict(fixed, strict=False)
            assert not [k for k in missing if "mask_token" not in k] and not unexpected, (missing, unexpected)
            self.model, self.processor = net.to(device).eval(), AutoImageProcessor.from_pretrained(backbone)
            self.rot_bins, self.version = out_dim - 542, 1
        elif name == "v2":
            if not v2_repo:
                raise SystemExit("--model v2 needs --v2_repo (checkout of SpatialVision/Orient-Anything-V2 at 73b11c9)")
            sys.path.insert(0, str(Path(v2_repo).resolve()))
            from vision_tower import VGGT_OriAny_Ref  # the authors' code

            cuda = torch.cuda.is_available()
            dtype = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16) if cuda else torch.float32
            net = VGGT_OriAny_Ref(out_dim=900, dtype=dtype, nopretrain=True)
            net.load_state_dict(torch.load(hf_hub_download("Viglong/OriAnyV2_ckpt", "demo_ckpts/rotmod_realrotaug_best.pt"),
                                           map_location="cpu", weights_only=True))
            self.model, self.rot_bins, self.version = net.to(device).eval(), 360, 2
        else:
            raise SystemExit(f"unknown model {name}: v2, v1_large, v1_small")

    def _v2_tensor(self, image):
        import torchvision.transforms.functional as TF

        w, h = image.size  # the authors' preprocess_images(mode="pad"): longer side 518, multiple of 14, white pad
        new = (SIDE, max(14, round(h * SIDE / w / 14) * 14)) if w >= h else (max(14, round(w * SIDE / h / 14) * 14), SIDE)
        t = TF.to_tensor(image.resize(new, Image.Resampling.BICUBIC))
        ph, pw = SIDE - t.shape[1], SIDE - t.shape[2]
        return self.torch.nn.functional.pad(t, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=1.0)

    def __call__(self, images):
        torch = self.torch
        with torch.inference_mode():
            if self.version == 1:
                px = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
                logits = self.model(px).float().cpu().numpy()
            else:
                batch = torch.stack([self._v2_tensor(i) for i in images])[:, None].to(self.device)
                logits = self.model(batch).float().cpu().numpy()
        az, polar, rot = logits[:, :360], logits[:, 360:540], logits[:, 540:540 + self.rot_bins]
        if self.version == 1:
            return {"az": _softmax(az), "polar": _softmax(polar), "rot": _softmax(rot), "confidence": _softmax(logits[:, -2:])[:, 0]}
        sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731  V2 was trained with BCE
        norm = lambda p: p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)  # noqa: E731
        return {"az": norm(sig(az)), "polar": norm(sig(polar)), "rot": norm(sig(rot)), "confidence": None}


# ----------------------------------------------------------------------------------------------------------------------
# Lookup for train.py
class CueTable:
    """image_id -> standardised cue tensor. paths[0] must be the train file: its mean/std scale every file."""

    def __init__(self, paths):
        import torch

        self.torch, self.table = torch, {}
        first = np.load(paths[0], allow_pickle=False)
        self.mean, self.std = first["cue"].mean(axis=0), first["cue"].std(axis=0) + 1e-6
        self.names = tuple(str(n) for n in first["names"])
        for path in paths:
            data = np.load(path, allow_pickle=False)
            assert tuple(str(n) for n in data["names"]) == self.names, f"{path}: different cue layout"
            for image_id, cue in zip(data["image_id"], (data["cue"] - self.mean) / self.std):
                self.table[str(image_id)] = cue.astype(np.float32)
        self.dim, self.misses, self.live_model, self.live_n = len(self.names), 0, None, 0
        self.model_name = str(first["model"]) if "model" in first.files else None

    def enable_live(self, name, device="cuda", v2_repo=None):
        """Compute the cue at runtime for ids that are not in the table (final data). Must be the model the train cues came from."""
        assert self.model_name in (None, name), f"train cues came from {self.model_name}, --orient_live is {name}: scales would differ"
        self.live_model = OrientModel(name, device, v2_repo)

    def set_scale(self, mean, std):
        """Re-standardise every entry (and live cues) with another mean/std: the train ones saved in pointer_<tag>.pt."""
        mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        if np.array_equal(mean, self.mean) and np.array_equal(std, self.std):
            return
        self.table = {k: ((v.astype(np.float64) * self.std + self.mean - mean) / std).astype(np.float32) for k, v in self.table.items()}
        self.mean, self.std = mean, std

    def get(self, image_id, path=None):
        cue = self.table.get(str(image_id))
        if cue is None and self.live_model is not None and path is not None:
            self.live_n += 1  # computed now, standardised with the TRAIN mean/std exactly like the table entries
            cue = ((cue_vector(self.live_model([prepare(path)]))[0] - self.mean) / self.std).astype(np.float32)
        if cue is None:  # 0 = the train mean after standardising; counted so a missing file shows up in the log
            self.misses += 1
            cue = np.zeros(self.dim, np.float32)
        return self.torch.from_numpy(cue)

    def get_many(self, image_ids, paths):
        """get() for several images, the live misses in ONE Orient forward (the train table was built in batches of 16)."""
        out = {str(i): self.table.get(str(i)) for i in image_ids}
        miss = [(str(i), p) for i, p in zip(image_ids, paths) if out[str(i)] is None]
        if miss and self.live_model is not None:
            self.live_n += len(miss)
            cues = (cue_vector(self.live_model([prepare(p) for _, p in miss])) - self.mean) / self.std
            for (i, _), c in zip(miss, cues): out[i] = c.astype(np.float32)
        res = []
        for i in image_ids:
            c = out[str(i)]
            if c is None: self.misses += 1; c = np.zeros(self.dim, np.float32)
            res.append(self.torch.from_numpy(c))
        return res


# ----------------------------------------------------------------------------------------------------------------------
def to_orient_parquet(npz_path: str, out_path: str):
    """Raw cue .npz -> orient_<part>.parquet for `python -m src.features --merge-orient` (image_id, orient_azimuth [0,360),
    orient_polar [-90,90], orient_rotation, orient_conf [0,1]); the prompt line of the src/ pipeline. Unstandardised values."""
    import pandas as pd

    data = np.load(npz_path, allow_pickle=False)
    names = [str(n) for n in data["names"]]
    col = lambda n: data["cue"][:, names.index(n)].astype(np.float64)  # noqa: E731
    frame = pd.DataFrame({
        "image_id": data["image_id"].astype(str),
        "orient_azimuth": np.degrees(np.arctan2(col("az_sin"), col("az_cos"))) % 360.0,
        "orient_polar": np.clip(col("polar_deg") * 90.0, -90.0, 90.0),
        "orient_rotation": np.degrees(np.arctan2(col("rot_sin"), col("rot_cos"))),
        "orient_conf": np.clip(col("confidence"), 0.0, 1.0),
    })
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    print(f"{len(frame)} rows -> {out_path}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "to_parquet":  # python orient_cue.py to_parquet cues/train_v2.npz work/orient_train.parquet
        return to_orient_parquet(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", required=True, help="image_id, image_path, ... (train.csv, dev.csv, final.csv)")
    ap.add_argument("--root", default="", help="prefix for image_path (like train.py --root)")
    ap.add_argument("--images", default="", help="or: directory holding the images, matched by file name (like --predict)")
    ap.add_argument("--model", default="v2", choices=["v2", "v1_large", "v1_small"])
    ap.add_argument("--v2_repo", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    import torch
    from multiprocessing import Pool

    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    paths = [os.path.join(a.images, os.path.basename(r["image_path"])) if a.images else a.root + r["image_path"] for r in rows]
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    pool = Pool(a.workers)  # fork the image workers before CUDA starts
    model = OrientModel(a.model, device, a.v2_repo)
    cues, t0 = [], time.time()
    with pool:
        for s in range(0, len(paths), a.batch):
            cues.append(cue_vector(model(pool.map(prepare, paths[s:s + a.batch]))))
            if (s // a.batch) % 50 == 0:
                print(f"{s + len(cues[-1])}/{len(paths)} images, {time.time() - t0:.0f} s", flush=True)
    cue = np.concatenate(cues)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, image_id=np.array([r["image_id"] for r in rows]).astype(str), cue=cue,
             names=np.array(CUE_NAMES), model=np.array(a.model))
    print(f"{len(rows)} cues ({a.model}, {cue.shape[1]} numbers) -> {a.out}, {1000 * (time.time() - t0) / len(rows):.0f} ms/img on {device}")


if __name__ == "__main__":
    main()
