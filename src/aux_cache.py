"""Disk cache of auxiliary image-encoder features (frozen DINOv2 soft tokens): compute once, reuse in every ablation.

``<work>/aux/<slug>_t<n_tokens>_<part>.npz`` maps image keys (``image_id`` and ``image_id#m`` for the mirrored image)
to ``(n_tokens, dim)`` float16 features. The encoder is frozen, so like the Emu3.5 codes the features never change
during finetuning. Training (``train.py --aux-encoder``) and inference (``predict.py --use-caches``) read it; both
compute and store anything missing, with exactly the same preprocessing (``image_prep.aux_image``).

CLI (GPU, about a minute per part for DINOv2-base)::

    python -m src.aux_cache --parts train dev --aux-encoder facebook/dinov2-with-registers-base --aux-tokens 17 --mirror all
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def aux_cache_path(part: str, model_id: str, n_tokens: int) -> Path:
    from .paths import work_dir

    return work_dir() / "aux" / f"{model_slug(model_id)}_t{n_tokens}_{part}.npz"


class AuxCache:
    """``key -> (n_tokens, dim) float16`` features with their meta (model_id, n_tokens, image_size, dim)."""

    def __init__(self, features: Mapping[str, np.ndarray] | None = None, meta: Mapping | None = None):
        self.features: dict[str, np.ndarray] = dict(features or {})
        self.meta: dict = dict(meta or {})

    def __getitem__(self, key: str) -> np.ndarray:
        return self.features[key]

    def __contains__(self, key: str) -> bool:
        return key in self.features

    def __len__(self) -> int:
        return len(self.features)

    def keys(self):
        return self.features.keys()

    def values(self):
        return self.features.values()

    def update(self, other: "AuxCache | Mapping[str, np.ndarray]") -> None:
        self.features.update(other.features if isinstance(other, AuxCache) else other)

    def save(self, path: str | Path) -> None:
        keys = list(self.features)
        array = np.stack([self.features[key] for key in keys]).astype(np.float16) if keys else np.zeros((0, 0, 0), np.float16)
        from .paths import atomic_savez

        atomic_savez(path, keys=np.array(keys), features=array, meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path: str | Path) -> "AuxCache":
        with np.load(path, allow_pickle=False) as data:
            keys = data["keys"].tolist()
            array = data["features"]
            meta = json.loads(str(data["meta"]))
        return cls({key: array[index] for index, key in enumerate(keys)}, meta)


class _AuxImages(torch.utils.data.Dataset):
    def __init__(self, jobs: list[tuple[str, str, bool]], image_size: int):
        self.jobs, self.image_size = jobs, image_size

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, index: int):
        from .image_prep import aux_image

        key, path, mirrored = self.jobs[index]
        return key, torch.from_numpy(np.asarray(aux_image(path, self.image_size, mirrored), dtype=np.uint8).copy())


def _collate(batch):
    return [key for key, _ in batch], [image for _, image in batch]


def compute_aux_features(encoder, jobs: list[tuple[str, str, bool]], workers: int = 8, batch_size: int = 64, progress_every: int = 4096) -> dict[str, np.ndarray]:
    """Encode ``(key, image_path, mirrored)`` jobs: CPU workers decode + letterbox, the encoder runs in batches."""
    loader = torch.utils.data.DataLoader(
        _AuxImages(jobs, encoder.image_size), batch_size=batch_size, num_workers=workers, collate_fn=_collate,
        prefetch_factor=4 if workers else None,
    )
    features: dict[str, np.ndarray] = {}
    started = time.time()
    for keys, images in loader:
        values = encoder(images).numpy().astype(np.float16)
        features.update(zip(keys, values))
        if progress_every and len(features) % progress_every < batch_size:
            print(f"  aux {len(features)}/{len(jobs)} images, {len(features) / (time.time() - started):.0f} img/s", flush=True)
    return features


def load_aux_caches(parts, model_id: str, n_tokens: int, image_size: int | None = None) -> AuxCache:
    """The union of the existing caches of ``parts`` (missing files are skipped); checks they match the encoder."""
    cache = AuxCache(meta={"model_id": model_id, "n_tokens": n_tokens})
    for part in parts:
        path = aux_cache_path(part, model_id, n_tokens)
        if not path.exists():
            continue
        stored = AuxCache.load(path)
        if image_size is not None and stored.meta.get("image_size") not in (None, image_size):
            raise ValueError(f"{path} was computed at {stored.meta.get('image_size')}px, expected {image_size}px")
        cache.update(stored)
        cache.meta.update(stored.meta)
    return cache


def ensure_aux_features(
    model_id: str,
    n_tokens: int,
    jobs_by_part: Mapping[str, list[tuple[str, str, bool]]],
    device: str = "cuda",
    workers: int = 8,
    batch_size: int = 64,
    save: bool = True,
    encoder=None,
) -> AuxCache:
    """Cached features for every job; missing ones are computed (encoder loaded only then) and saved per part."""
    from .model import AuxImageEncoder

    cache = load_aux_caches(jobs_by_part, model_id, n_tokens)
    missing = {part: [job for job in jobs if job[0] not in cache] for part, jobs in jobs_by_part.items()}
    total = sum(len(jobs) for jobs in missing.values())
    if not total:
        print(f"aux features: all {sum(len(j) for j in jobs_by_part.values())} keys cached ({model_id}, {n_tokens} tokens)")
        return cache
    print(f"aux features: computing {total} missing keys with {model_id} ({n_tokens} tokens)")
    encoder = encoder or AuxImageEncoder(model_id, n_tokens, device=device)
    started = time.time()
    for part, jobs in missing.items():
        if not jobs:
            continue
        fresh = compute_aux_features(encoder, jobs, workers, batch_size)
        cache.update(fresh)
        if save:
            path = aux_cache_path(part, model_id, n_tokens)
            stored = AuxCache.load(path) if path.exists() else AuxCache()
            stored.update(fresh)
            stored.meta.update({"model_id": model_id, "n_tokens": n_tokens, "image_size": encoder.image_size, "dim": encoder.dim})
            stored.save(path)
    cache.meta.update({"image_size": encoder.image_size, "dim": encoder.dim})
    print(f"aux features: {total} keys in {time.time() - started:.0f}s ({total / max(time.time() - started, 1e-9):.0f} img/s)")
    return cache


def main() -> None:
    from .model import DEFAULT_AUX_ENCODER
    from .paths import read_part
    from .vision_codes import jobs_for_rows

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", default=["train", "dev"])
    parser.add_argument("--aux-encoder", default=DEFAULT_AUX_ENCODER)
    parser.add_argument("--aux-tokens", type=int, default=17)
    parser.add_argument("--mirror", choices=["none", "lr", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="only the first N images (nothing saved)")
    args = parser.parse_args()

    jobs = {}
    for part in args.parts:
        rows = read_part(part)
        if args.limit:
            rows = rows.head(args.limit)
        jobs[part] = jobs_for_rows(rows, args.mirror if (args.mirror != "lr" or "perspective" in rows) else "none")
    cache = ensure_aux_features(args.aux_encoder, args.aux_tokens, jobs, args.device, args.workers, args.batch_size, save=not args.limit)
    for part in args.parts:
        target = "not saved (--limit)" if args.limit else aux_cache_path(part, args.aux_encoder, args.aux_tokens)
        print(f"{part}: {len(jobs[part])} keys -> {target}")
    print(f"feature shape {next(iter(cache.values())).shape}, float16")


if __name__ == "__main__":
    main()
