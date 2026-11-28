"""Discrete Emu3.5 vision codes: compute once, cache, reuse in every epoch and every ablation.

Apertus 1.5 is early fusion: its vision tokenizer (an fp32 IBQ encoder, 16x16 patch -> one of 131,072 codes) runs
without gradients, and the language model only ever sees ``image_token_offset + code`` as ordinary token ids. The
codes of an image therefore never change during finetuning, so training reads them from this cache and spends the
GPU on the language model alone. The language model output is bit-identical to the official pixel path
(``tests/test_pipeline.py`` checks this on a tiny real Apertus1p5 model; ``benchmark_apertus.py`` on the real one).

Codes are stored per image key: ``image_id`` or ``image_id#m`` for the horizontally mirrored image.

CLI (GPU)::

    python -m src.vision_codes --parts train --image-size 384 --mirror all
    python -m src.vision_codes --parts dev --image-size 384 --mirror all
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MIRROR_SUFFIX = "#m"


def mirror_key(image_id: str) -> str:
    return f"{image_id}{MIRROR_SUFFIX}"


def code_key(image_id: str, mirrored: bool) -> str:
    return mirror_key(image_id) if mirrored else image_id


class CodeCache:
    """A mapping ``key -> (grid_h, grid_w) int32 codes`` with compact npz storage."""

    def __init__(self, codes: Mapping[str, np.ndarray] | None = None, meta: Mapping | None = None):
        self.codes: dict[str, np.ndarray] = dict(codes or {})
        self.meta: dict = dict(meta or {})

    def __getitem__(self, key: str) -> np.ndarray:
        return self.codes[key]

    def __contains__(self, key: str) -> bool:
        return key in self.codes

    def __len__(self) -> int:
        return len(self.codes)

    def keys(self):
        return self.codes.keys()

    def update(self, other: "CodeCache | Mapping[str, np.ndarray]") -> None:
        self.codes.update(other.codes if isinstance(other, CodeCache) else other)

    def save(self, path: str | Path) -> None:
        keys = list(self.codes)
        shapes = np.array([self.codes[key].shape for key in keys], dtype=np.int32).reshape(-1, 2)
        flat = (
            np.concatenate([self.codes[key].reshape(-1) for key in keys]).astype(np.int32)
            if keys
            else np.zeros(0, np.int32)
        )
        from .paths import atomic_savez

        atomic_savez(path, keys=np.array(keys), shapes=shapes, codes=flat, meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path: str | Path) -> "CodeCache":
        with np.load(path, allow_pickle=False) as data:
            keys = data["keys"].tolist()
            shapes = data["shapes"]
            flat = data["codes"]
            meta = json.loads(str(data["meta"]))
        sizes = shapes.prod(axis=1)
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        codes = {key: flat[offsets[i] : offsets[i + 1]].reshape(shapes[i]) for i, key in enumerate(keys)}
        return cls(codes, meta)

    @classmethod
    def load_many(cls, paths: Iterable[str | Path]) -> "CodeCache":
        cache = cls()
        for path in paths:
            part = cls.load(path)
            cache.update(part)
            cache.meta.update(part.meta)
        return cache


def cache_path(part: str, image_size: int) -> Path:
    from .paths import work_dir

    return work_dir() / "codes" / f"s{image_size}_{part}.npz"


def pixels_from_pil(image: Image.Image) -> torch.Tensor:
    """(3, H, W) float32 in [-1, 1], exactly the Apertus 1.5 image processor's normalisation (x / 127.5 - 1)."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous() / 127.5 - 1.0


class VisionCodeEncoder:
    """Batched, size-bucketed wrapper around ``Apertus1p5VisionTokenizerModel.encode``.

    Images of one size are batched without padding (the encoder has global attention, so padding would change the
    codes). The tokenizer must stay in float32: bf16 flips ~8% of the argmax codes.
    """

    def __init__(self, vision_tokenizer: torch.nn.Module, device: str | torch.device = "cuda", max_batch: int = 16):
        self.tokenizer = vision_tokenizer.eval()
        self.device = torch.device(device)
        self.max_batch = max_batch
        dtypes = {parameter.dtype for parameter in self.tokenizer.parameters()}
        if dtypes != {torch.float32}:
            raise RuntimeError(f"the vision tokenizer must be float32, found {dtypes}")

    @torch.inference_mode()
    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) same-size batch -> (B, H/16, W/16) codes."""
        return self.tokenizer.encode(pixels.to(self.device, torch.float32, non_blocking=True))

    def encode(self, images: list[Image.Image]) -> list[np.ndarray]:
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, image in enumerate(images):
            buckets[(image.height, image.width)].append(index)
        results: list[np.ndarray | None] = [None] * len(images)
        for indices in buckets.values():
            for start in range(0, len(indices), self.max_batch):
                chunk = indices[start : start + self.max_batch]
                batch = torch.stack([pixels_from_pil(images[index]) for index in chunk])
                codes = self.encode_pixels(batch).to("cpu", torch.int32).numpy()
                for index, grid in zip(chunk, codes):
                    results[index] = grid
        return results  # type: ignore[return-value]


class _PreparedImages(torch.utils.data.Dataset):
    def __init__(self, jobs: list[tuple[str, str, bool]], image_size: int):
        self.jobs = jobs
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, index: int):
        from .image_prep import prepare_image

        key, path, mirrored = self.jobs[index]
        image = prepare_image(path, self.image_size, mirrored=mirrored)
        return key, pixels_from_pil(image)


def _first(batch):
    return batch[0]


def build_code_cache(
    encoder: VisionCodeEncoder,
    jobs: list[tuple[str, str, bool]],
    image_size: int,
    workers: int = 8,
    progress_every: int = 2000,
) -> CodeCache:
    """Encode ``(key, image_path, mirrored)`` jobs with CPU preprocessing workers and size-bucketed GPU batches."""
    loader = torch.utils.data.DataLoader(
        _PreparedImages(jobs, image_size), batch_size=1, num_workers=workers, collate_fn=_first, prefetch_factor=8 if workers else None
    )
    cache = CodeCache(meta={"image_size": image_size})
    pending: dict[tuple[int, int], list[tuple[str, torch.Tensor]]] = defaultdict(list)
    started = time.time()
    done = 0

    def flush(shape):
        nonlocal done
        items = pending.pop(shape)
        codes = encoder.encode_pixels(torch.stack([pixels for _, pixels in items])).to("cpu", torch.int32).numpy()
        for (key, _), grid in zip(items, codes):
            cache.codes[key] = grid
        done += len(items)

    for key, pixels in loader:
        shape = tuple(pixels.shape[-2:])
        pending[shape].append((key, pixels))
        if len(pending[shape]) >= encoder.max_batch:
            flush(shape)
            if progress_every and done % progress_every < encoder.max_batch:
                print(f"  {done}/{len(jobs)} images, {done / (time.time() - started):.1f} img/s", flush=True)
    for shape in list(pending):
        flush(shape)
    elapsed = time.time() - started
    cache.meta.update({"images": len(cache), "seconds": round(elapsed, 1), "img_per_s": round(len(cache) / max(elapsed, 1e-9), 2)})
    return cache


def jobs_for_rows(rows, mirror: str = "none") -> list[tuple[str, str, bool]]:
    """``mirror``: ``none``, ``lr`` (only human left/right perspectives, the training augmentation) or ``all``."""
    from .constants import MIRROR_PERSPECTIVE_MAP

    jobs = [(image_id, path, False) for image_id, path in zip(rows["image_id"], rows["image_file"])]
    if mirror == "all":
        jobs += [(mirror_key(image_id), path, True) for image_id, path in zip(rows["image_id"], rows["image_file"])]
    elif mirror == "lr":
        if "perspective" not in rows:
            raise ValueError("--mirror lr needs labelled rows")
        eligible = rows["perspective"].isin(MIRROR_PERSPECTIVE_MAP.keys())
        jobs += [
            (mirror_key(image_id), path, True)
            for image_id, path in zip(rows.loc[eligible, "image_id"], rows.loc[eligible, "image_file"])
        ]
    elif mirror != "none":
        raise ValueError(f"unknown mirror mode {mirror!r}")
    return jobs


def main() -> None:
    from .constants import DEFAULT_MODEL_ID
    from .model import load_vision_tokenizer
    from .paths import read_part

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", default=["train"])
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--mirror", choices=["none", "lr", "all"], default="all")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--allow-tf32", action="store_true", help="faster, but may flip codes: check benchmark first")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    vision_tokenizer = load_vision_tokenizer(args.model_id, revision=args.revision, device="cuda")
    encoder = VisionCodeEncoder(vision_tokenizer, "cuda", args.batch_size)
    for part in args.parts:
        rows = read_part(part)
        if args.limit:
            rows = rows.head(args.limit)
        jobs = jobs_for_rows(rows, args.mirror)
        print(f"{part}: encoding {len(jobs)} images at {args.image_size}px (mirror={args.mirror})")
        cache = build_code_cache(encoder, jobs, args.image_size, workers=args.workers)
        cache.meta.update({"part": part, "mirror": args.mirror, "model_id": args.model_id, "allow_tf32": args.allow_tf32})
        path = cache_path(part, args.image_size)
        if path.exists() and not args.limit:
            previous = CodeCache.load(path)
            previous.update(cache)
            previous.meta.update(cache.meta)
            cache = previous
        if not args.limit:
            cache.save(path)
        print(f"{part}: {len(cache)} code grids, {cache.meta.get('img_per_s')} img/s -> {path}")


if __name__ == "__main__":
    main()
