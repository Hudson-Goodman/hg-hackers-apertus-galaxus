"""Where the competition data and the local work directory live, and how to read them.

The competition data never enters this repository. Both locations are configurable:

- ``GALAXUS_DATA_DIR``: the unpacked Kaggle data (train.csv, dev.csv, metric.py, ...).
  Default: ``../hackapertus-galaxus`` next to the repository.
- ``GALAXUS_WORK_DIR``: caches, splits, logits, logs and generated CSVs.
  Default: ``../work`` next to the repository.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return Path(os.environ.get("GALAXUS_DATA_DIR", REPO_DIR.parent / "hackapertus-galaxus")).expanduser().resolve()


def work_dir() -> Path:
    path = Path(os.environ.get("GALAXUS_WORK_DIR", REPO_DIR.parent / "work")).expanduser().resolve()
    if path == REPO_DIR or REPO_DIR in path.parents:
        raise RuntimeError(f"GALAXUS_WORK_DIR={path} is inside the repository: data products must stay outside git")
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_savez(path: str | Path, **arrays) -> Path:
    """``np.savez`` to a temporary file next to ``path``, then ``os.replace``: readers never see a partial cache.

    Parallel runs on a multi-GPU pod share one work directory. Without this, a run loading ``codes/*.npz`` or
    ``aux/*.npz`` while another rewrites it could read a torn file.
    """
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


@lru_cache(maxsize=1)
def load_metric() -> ModuleType:
    """The leaderboard metric (metric.py of the Kaggle data), imported from the data directory."""
    metric_path = data_dir() / "metric.py"
    if not metric_path.exists():
        raise FileNotFoundError(f"metric.py not found in {data_dir()}: set GALAXUS_DATA_DIR")
    spec = importlib.util.spec_from_file_location("galaxus_metric", metric_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["galaxus_metric"] = module
    spec.loader.exec_module(module)
    return module


def read_part(name_or_path: str | Path) -> pd.DataFrame:
    """A competition csv as strings with an absolute ``image_file`` column.

    ``name_or_path`` is ``train``, ``dev``, ``final`` (looked up in the data directory; final.csv is expected in
    ``<data>/final/final.csv`` after decryption) or a path to a csv.
    """
    candidates = {
        "train": data_dir() / "train.csv",
        "dev": data_dir() / "dev.csv",
        "final": data_dir() / "final" / "final.csv",
    }
    csv_path = candidates.get(str(name_or_path), Path(name_or_path))
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    frame["image_file"] = [str(csv_path.parent / image_path) for image_path in frame["image_path"]]
    return frame


def read_sample_submission() -> pd.DataFrame:
    return pd.read_csv(data_dir() / "sample_submission.csv", dtype=str, keep_default_na=False)
