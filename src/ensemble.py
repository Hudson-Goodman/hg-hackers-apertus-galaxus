"""Blend the logits of several models (ours, the teammate's, other folds or sizes) and score or submit the blend.

Input files use the shared ``save_logits`` contract: ``image_ids`` (str) and ``logits_<dimension>`` float32 arrays of
shape ``(N, C_dimension)`` with classes in sorted ``CLASSES`` order (see ``docs/HEAD_INTERFACE.md``). Rows are matched
by ``image_id``, so files written in different orders blend correctly.

Each model's logits are first turned into log-probabilities at its temperature (``--temp``), then averaged:

- ``--mode prob``: weighted mean of probabilities (the output holds its log);
- ``--mode logit``: weighted mean of log-probabilities (a geometric mean of probabilities).

``--weights`` is one global weight per file (``0.6 0.4``) or a JSON object (inline or a path) with per-dimension
lists, e.g. ``{"default": [0.5, 0.5], "perspective": [0.7, 0.3]}``.

Examples::

    python -m src.ensemble --part val --logits <work>/runs/a/val_logits_tta.npz teammate/val_logits.npz
    python -m src.ensemble --part dev --logits a/predictions/dev_logits.npz b/dev_logits.npz \\
        --calibration <work>/ensembles/ab/calibration.json --out <work>/ensembles/ab/dev_logits.npz
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from .calibrate import load_logits, log_softmax, save_logits
from .constants import DIMENSIONS, NUM_CLASSES


def align(image_ids: Sequence[Sequence[str]], logits: Sequence[Mapping[str, np.ndarray]], allow_subset: bool = False):
    """``(common_ids, aligned_logits)``: every model's rows reordered to the first file's order.

    Different image sets raise unless ``allow_subset`` (then the intersection is kept, in the first file's order).
    """
    reference = list(image_ids[0])
    sets = [set(ids) for ids in image_ids]
    for index, ids in enumerate(image_ids):
        if len(set(ids)) != len(ids):
            raise ValueError(f"file {index}: duplicate image_ids")
    common = set.intersection(*sets)
    if any(len(common) != len(s) for s in sets) and not allow_subset:
        sizes = [len(s) for s in sets]
        raise ValueError(f"the files cover different images ({sizes}, {len(common)} shared): pass --allow-subset to keep the intersection")
    order = [image_id for image_id in reference if image_id in common]
    aligned = []
    for ids, model_logits in zip(image_ids, logits):
        position = {image_id: row for row, image_id in enumerate(ids)}
        rows = np.array([position[image_id] for image_id in order], dtype=np.int64)
        checked = {}
        for dimension in DIMENSIONS:
            values = np.asarray(model_logits[dimension])
            if values.ndim != 2 or values.shape[1] != NUM_CLASSES[dimension] or values.shape[0] != len(ids):
                raise ValueError(f"logits_{dimension} has shape {values.shape}, expected ({len(ids)}, {NUM_CLASSES[dimension]})")
            checked[dimension] = values[rows]
        aligned.append(checked)
    return order, aligned


def parse_weights(spec, n_models: int) -> dict[str, np.ndarray]:
    """Per-dimension weight vectors (normalised to sum 1) from None, a list of floats, or a JSON object/path."""
    if spec is None or (isinstance(spec, (list, tuple)) and not spec):
        spec = [1.0] * n_models
    if isinstance(spec, str):
        spec = json.loads(Path(spec).read_text()) if Path(spec).exists() else json.loads(spec)
    if isinstance(spec, (list, tuple)):
        spec = {"default": list(spec)}
    weights = {}
    for dimension in DIMENSIONS:
        values = np.asarray(spec.get(dimension, spec.get("default", [1.0] * n_models)), dtype=np.float64)
        if values.shape != (n_models,) or (values < 0).any() or values.sum() <= 0:
            raise ValueError(f"{dimension}: need {n_models} non-negative weights with a positive sum, got {values.tolist()}")
        weights[dimension] = values / values.sum()
    return weights


def blend(logits: Sequence[Mapping[str, np.ndarray]], weights: Mapping[str, np.ndarray] | None = None, temps: Sequence[float] | None = None, mode: str = "prob") -> dict[str, np.ndarray]:
    """Blended log-probabilities per dimension (a valid ``logits_<dimension>`` array for every downstream tool)."""
    if mode not in ("prob", "logit"):
        raise ValueError(f"mode must be prob or logit, got {mode!r}")
    weights = weights or parse_weights(None, len(logits))
    temps = list(temps) if temps else [1.0] * len(logits)
    if len(temps) == 1:
        temps = temps * len(logits)
    if len(temps) != len(logits):
        raise ValueError(f"{len(temps)} temperatures for {len(logits)} models")
    blended = {}
    for dimension in DIMENSIONS:
        scores = [log_softmax(np.asarray(model[dimension], dtype=np.float64) / temp) for model, temp in zip(logits, temps)]
        if mode == "prob":
            probabilities = sum(weight * np.exp(score) for weight, score in zip(weights[dimension], scores))
            blended[dimension] = np.log(np.clip(probabilities, 1e-12, None))
        else:
            blended[dimension] = sum(weight * score for weight, score in zip(weights[dimension], scores))
    return blended


def main(argv=None) -> None:
    from .calibrate import apply_calibration, load_calibration
    from .eval_utils import evaluate, format_report, predictions_frame, summary_row
    from .paths import read_part, read_sample_submission, work_dir
    from .predict import build_submission

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logits", nargs="+", required=True, help="two or more .npz files (save_logits format)")
    parser.add_argument("--part", choices=["val", "dev", "final"], required=True)
    parser.add_argument("--weights", nargs="*", default=None, help="one float per file, or one JSON object / JSON file")
    parser.add_argument("--temp", type=float, nargs="*", default=None, help="one temperature, or one per file")
    parser.add_argument("--mode", choices=["prob", "logit"], default="prob")
    parser.add_argument("--allow-subset", action="store_true", help="keep the shared images when the files differ")
    parser.add_argument("--calibration", default=None, help="dev/final: calibration.json fitted on the blended val logits")
    parser.add_argument("--out", default=None, help="blended npz (default <work>/ensembles/<names>/<part>_logits.npz)")
    parser.add_argument("--merge-csv", default=None, help="dev/final: predictions csv of the other part to merge into the submission")
    args = parser.parse_args(argv)

    if len(args.logits) < 2:
        parser.error("give at least two --logits files")
    loaded = [load_logits(path) for path in args.logits]
    image_ids, aligned = align([ids for ids, _, _ in loaded], [logits for _, logits, _ in loaded], args.allow_subset)
    spec = args.weights
    if spec and len(spec) == 1 and not spec[0].replace(".", "", 1).isdigit():
        spec = spec[0]  # a JSON object or file
    elif spec:
        spec = [float(value) for value in spec]
    weights = parse_weights(spec, len(aligned))
    blended = blend(aligned, weights, args.temp, args.mode)

    names = "+".join(Path(path).parent.name or Path(path).stem for path in args.logits)
    out = Path(args.out) if args.out else work_dir() / "ensembles" / names[:120] / f"{args.part}_logits.npz"
    meta = {"members": args.logits, "weights": {d: w.tolist() for d, w in weights.items()}, "temps": args.temp, "mode": args.mode, "part": args.part}
    save_logits(out, image_ids, blended, meta)
    print(f"{len(image_ids)} images, {len(aligned)} models ({args.mode} averaging) -> {out}")

    if args.part == "val":
        rows = read_part("train").set_index("image_id").loc[image_ids].reset_index()
        scores = {}
        for path, model_logits in zip(args.logits, aligned):
            scores[path] = summary_row(evaluate(rows, predictions_frame(image_ids, model_logits)))
        metrics = evaluate(rows, predictions_frame(image_ids, blended))
        scores["ensemble"] = summary_row(metrics)
        print(format_report(metrics, "\nensemble on the validation images"))
        keys = ["overall_f1_macro", *[f"{d}_f1_macro" for d in DIMENSIONS]]
        print("\n" + f"{'model':48}" + "".join(f"{key.replace('_f1_macro', '')[:10]:>11}" for key in keys))
        for name, row in scores.items():
            print(f"{Path(name).parent.name + '/' + Path(name).name if name != 'ensemble' else 'ensemble':48.48}" + "".join(f"{row.get(key, float('nan')):11.4f}" for key in keys))
        best_single = {key: max(row.get(key, float("nan")) for name, row in scores.items() if name != "ensemble") for key in keys}
        print(f"{'gain vs best single model':48}" + "".join(f"{scores['ensemble'][key] - best_single[key]:+11.4f}" for key in keys))
        (out.parent / "val_report.json").write_text(json.dumps({"scores": scores, "meta": meta}, indent=1))
        return

    calibration = load_calibration(args.calibration)
    predictions = predictions_frame(image_ids, apply_calibration(blended, calibration) if calibration else blended)
    predictions.to_csv(out.parent / f"{args.part}_predictions.csv", index=False)
    import pandas as pd

    parts = [predictions]
    other = out.parent / f"{'final' if args.part == 'dev' else 'dev'}_predictions.csv"
    merge = Path(args.merge_csv) if args.merge_csv else (other if other.exists() else None)
    if merge is not None:
        parts.insert(0, pd.read_csv(merge, dtype=str, keep_default_na=False))
    submission = build_submission(read_sample_submission(), parts)
    submission.to_csv(out.parent / "submission.csv", index=False)
    print(f"submission written to {out.parent / 'submission.csv'} ({len(submission)} rows, validated; merged: {merge})")


if __name__ == "__main__":
    main()
