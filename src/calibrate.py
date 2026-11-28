"""Post-hoc per-class logit offsets that directly maximise macro F1 on validation (OOF) logits.

Per dimension:

1. Prior scaling: ``log_softmax(logits) - tau * log(prior)`` with tau on a grid (prior = training-fold class
   frequencies). tau = 1 is the Bayes-optimal shift towards balanced accuracy, tau = 0 is a no-op.
2. Coordinate ascent on one additive offset per class, maximising the exact leaderboard macro F1 (metric.py's class
   convention) minus an L2 penalty that keeps offsets near the prior-scaled start, so rare classes are not overfit.

Honest numbers: the script also reports a 2-fold cross-fitted score (fit on half of the validation products, score
on the other half), next to the in-sample score.

CLI::

    python -m src.calibrate --logits <work>/runs/<run>/val_logits.npz [--out calibration.json]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .constants import CLASSES, DIMENSIONS, IGNORE_INDEX
from .eval_utils import fast_macro_f1


def log_softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def fit_dimension(
    logits: np.ndarray,
    labels: np.ndarray,
    prior: np.ndarray,
    taus=np.linspace(0.0, 1.5, 16),
    deltas=np.round(np.arange(-2.0, 2.0001, 0.1), 2),
    rounds: int = 3,
    l2: float = 0.002,
) -> dict:
    """Offsets for one dimension. ``labels`` are class indices of the scored cells (no IGNORE_INDEX)."""
    scores = log_softmax(logits)
    num_classes = scores.shape[1]
    log_prior = np.log(np.clip(np.asarray(prior, dtype=np.float64), 1e-12, None))
    log_prior -= log_prior.mean()

    def f1(bias: np.ndarray) -> float:
        return fast_macro_f1(labels, (scores + bias).argmax(axis=1), num_classes)

    before = f1(np.zeros(num_classes))
    tau_scores = [(f1(-tau * log_prior), -abs(tau - 0.0), tau) for tau in taus]
    _, _, best_tau = max(tau_scores)
    start = -best_tau * log_prior
    bias = start.copy()

    def objective(candidate: np.ndarray) -> float:
        return f1(candidate) - l2 * float(((candidate - start) ** 2).sum())

    best = objective(bias)
    for _ in range(rounds):
        improved = False
        for index in range(num_classes):
            for delta in deltas:
                if delta == 0:
                    continue
                candidate = bias.copy()
                candidate[index] += delta
                value = objective(candidate)
                if value > best + 1e-12:
                    best, bias, improved = value, candidate, True
        if not improved:
            break
    return {"tau": float(best_tau), "bias": bias.tolist(), "f1_before": before, "f1_after": f1(bias)}


def fit_calibration(logits: Mapping[str, np.ndarray], targets: np.ndarray, priors: Mapping[str, np.ndarray], **kwargs) -> dict:
    calibration = {}
    for column, dimension in enumerate(DIMENSIONS):
        mask = targets[:, column] != IGNORE_INDEX
        if not mask.any():
            continue
        fitted = fit_dimension(np.asarray(logits[dimension])[mask], targets[mask, column], priors[dimension], **kwargs)
        calibration[dimension] = {
            "tau": fitted["tau"],
            "bias": dict(zip(CLASSES[dimension], fitted["bias"])),
            "f1_before": fitted["f1_before"],
            "f1_after": fitted["f1_after"],
        }
    return calibration


def apply_calibration(logits: Mapping[str, np.ndarray], calibration: Mapping | None) -> dict[str, np.ndarray]:
    """Calibrated scores (log-softmax + offsets); argmax gives the calibrated class."""
    adjusted = {}
    for dimension in DIMENSIONS:
        scores = log_softmax(logits[dimension])
        if calibration and dimension in calibration:
            bias = np.array([calibration[dimension]["bias"][name] for name in CLASSES[dimension]])
            scores = scores + bias
        adjusted[dimension] = scores
    return adjusted


def load_logits(path: str | Path) -> tuple[list[str], dict[str, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as data:
        image_ids = data["image_ids"].tolist()
        logits = {dimension: data[f"logits_{dimension}"] for dimension in DIMENSIONS}
        meta = json.loads(str(data["meta"])) if "meta" in data else {}
    return image_ids, logits, meta


def save_logits(path: str | Path, image_ids, logits: Mapping[str, np.ndarray], meta: Mapping | None = None, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"logits_{dimension}": np.asarray(logits[dimension], dtype=np.float32) for dimension in DIMENSIONS}
    np.savez(path, image_ids=np.array(list(image_ids)), meta=np.array(json.dumps(meta or {}, default=str)), **arrays, **extra)


def training_priors(train_rows, splits: Mapping | None, held_out_folds: set[int]) -> dict[str, np.ndarray]:
    """Class frequencies of the scored cells outside the held-out folds."""
    from .eval_utils import target_matrix
    from .losses import class_counts_from_targets

    if splits is not None and held_out_folds:
        folds = train_rows["product_id"].map(splits["product_fold"])
        train_rows = train_rows[~folds.isin(held_out_folds)]
    counts = class_counts_from_targets(target_matrix(train_rows))
    return {dimension: counts[dimension] / counts[dimension].sum() for dimension in DIMENSIONS}


def main() -> None:
    from .eval_utils import evaluate, format_report, predictions_frame, target_matrix
    from .paths import read_part
    from .splits import load_splits

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logits", required=True, help="npz with image_ids and logits_<dimension> of train images")
    parser.add_argument("--out", default=None, help="calibration.json (default: next to the logits)")
    parser.add_argument("--l2", type=float, default=0.002)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_ids, logits, _ = load_logits(args.logits)
    train = read_part("train").set_index("image_id")
    rows = train.loc[image_ids].reset_index()
    targets = target_matrix(rows)
    splits = load_splits()
    held_out = set(rows["product_id"].map(splits["product_fold"]).unique().tolist())
    priors = training_priors(train.reset_index(), splits, held_out)

    calibration = fit_calibration(logits, targets, priors, l2=args.l2, rounds=args.rounds)
    before = evaluate(rows, predictions_frame(image_ids, logits))
    after = evaluate(rows, predictions_frame(image_ids, apply_calibration(logits, calibration)))

    # 2-fold cross-fit by product: fit on one half, score on the other
    rng = np.random.default_rng(args.seed)
    products = rows["product_id"].unique()
    half = set(rng.permutation(products)[: len(products) // 2])
    in_half = rows["product_id"].isin(half).to_numpy()
    cross_predictions = {dimension: np.zeros_like(np.asarray(logits[dimension]), dtype=np.float64) for dimension in DIMENSIONS}
    for fit_mask in (in_half, ~in_half):
        fitted = fit_calibration({d: np.asarray(logits[d])[fit_mask] for d in DIMENSIONS}, targets[fit_mask], priors, l2=args.l2, rounds=args.rounds)
        applied = apply_calibration({d: np.asarray(logits[d])[~fit_mask] for d in DIMENSIONS}, fitted)
        for dimension in DIMENSIONS:
            cross_predictions[dimension][~fit_mask] = applied[dimension]
    cross = evaluate(rows, predictions_frame(image_ids, cross_predictions))

    print(format_report(before, "uncalibrated"))
    print(format_report(after, "\ncalibrated (in-sample: optimistic)"))
    print(format_report(cross, "\ncalibrated (2-fold cross-fit by product: honest)"))
    for dimension, values in calibration.items():
        offsets = ", ".join(f"{name} {value:+.2f}" for name, value in values["bias"].items() if abs(value) > 0.05)
        print(f"{dimension}: tau {values['tau']:.2f}; offsets {offsets or 'none'}")

    out = Path(args.out) if args.out else Path(args.logits).with_name("calibration.json")
    payload = {
        "dimensions": calibration,
        "scores": {
            "uncalibrated": before["overall"]["f1_macro"],
            "calibrated_in_sample": after["overall"]["f1_macro"],
            "calibrated_cross_fit": cross["overall"]["f1_macro"],
        },
        "logits": str(args.logits),
        "l2": args.l2,
    }
    out.write_text(json.dumps(payload, indent=1))
    print(f"\nwritten to {out}")


def load_calibration(path: str | Path | None) -> dict | None:
    if not path:
        return None
    payload = json.loads(Path(path).read_text())
    return payload.get("dimensions", payload)


if __name__ == "__main__":
    main()
