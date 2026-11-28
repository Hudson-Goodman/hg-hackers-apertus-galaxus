"""Exact local scoring with the leaderboard metric, and a fast equivalent for calibration loops.

Only human labels in relevant cells are scored, exactly as on Kaggle. ``fast_macro_f1`` follows metric.py's class
convention (every labelled class plus every predicted class), so that calibration optimises the real target.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .constants import CLASS_TO_IDX, CLASSES, DIMENSIONS, IGNORE_INDEX
from .paths import load_metric


def scored_mask(rows: pd.DataFrame, dimension: str) -> pd.Series:
    """Cells that count: a human label where the relevance rules keep the dimension."""
    return (rows[f"{dimension}_source"] == "human") & (rows[f"{dimension}_relevant"].astype(str).str.lower() == "true")


def build_solution(rows: pd.DataFrame) -> pd.DataFrame:
    """The metric's solution frame: the human label of every scored cell, None elsewhere."""
    solution = pd.DataFrame({"image_id": rows["image_id"].to_numpy()})
    for dimension in DIMENSIONS:
        mask = scored_mask(rows, dimension).to_numpy()
        solution[dimension] = np.where(mask, rows[dimension].to_numpy(), None)
    return solution


def target_matrix(rows: pd.DataFrame) -> np.ndarray:
    """(N, 6) class indices of the scored cells, IGNORE_INDEX elsewhere."""
    targets = np.full((len(rows), len(DIMENSIONS)), IGNORE_INDEX, dtype=np.int64)
    for column, dimension in enumerate(DIMENSIONS):
        mask = scored_mask(rows, dimension).to_numpy()
        labels = rows[dimension].to_numpy()
        targets[mask, column] = [CLASS_TO_IDX[dimension][label] for label in labels[mask]]
    return targets


def training_targets_and_weights(
    rows: pd.DataFrame, include_irrelevant_human: bool = False, irrelevant_weight: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 6) int64 training targets and (N, 6) float32 loss weights. Training only: validation uses ``target_matrix``.

    - human and relevant: the class, weight 1 (exactly the scored cells);
    - human and not relevant: with ``include_irrelevant_human`` the class with ``irrelevant_weight`` (real human
      labels that the scoring rules skip, as the Qwen reference recipe trains on), otherwise ``IGNORE_INDEX``, 0;
    - model prelabel: always ``IGNORE_INDEX``, weight 0.
    """
    targets = target_matrix(rows)
    weights = (targets != IGNORE_INDEX).astype(np.float32)
    if include_irrelevant_human:
        for column, dimension in enumerate(DIMENSIONS):
            human = (rows[f"{dimension}_source"] == "human").to_numpy()
            extra = human & (targets[:, column] == IGNORE_INDEX) & (rows[dimension].to_numpy() != "")
            labels = rows[dimension].to_numpy()
            targets[extra, column] = [CLASS_TO_IDX[dimension][label] for label in labels[extra]]
            weights[extra, column] = irrelevant_weight
    return targets, weights


def predictions_frame(image_ids, predicted: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Class names from per-dimension class indices (or probabilities/logits, reduced by argmax)."""
    frame = pd.DataFrame({"image_id": list(image_ids)})
    for dimension in DIMENSIONS:
        values = np.asarray(predicted[dimension])
        indices = values.argmax(axis=1) if values.ndim == 2 else values
        frame[dimension] = [CLASSES[dimension][index] for index in indices]
    return frame


def evaluate(rows: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    """metric.evaluate on the scored cells of ``rows``."""
    metric = load_metric()
    return metric.evaluate(build_solution(rows), predictions, "image_id")


def format_report(metrics: Mapping, title: str = "", weakest: int = 10) -> str:
    lines = [title] if title else []
    lines.append(f"{'':22}{'F1 macro':>9}{'F1 weighted':>13}{'cells':>7}")
    for dimension in [*[d for d in DIMENSIONS if d in metrics], "overall"]:
        values = metrics[dimension]
        lines.append(f"{dimension:22}{values['f1_macro']:9.4f}{values['f1_weighted']:13.4f}{values['support']:7d}")
    ranked = sorted(
        (values["f1"], f"{dimension}/{name}", values["support"])
        for dimension in DIMENSIONS
        if dimension in metrics
        for name, values in metrics[dimension]["per_class"].items()
    )[:weakest]
    lines.append("weakest: " + ", ".join(f"{name} {f1:.2f} (n={support})" for f1, name, support in ranked))
    return "\n".join(lines)


def summary_row(metrics: Mapping) -> dict:
    """Flat numbers for logs and ablation tables."""
    row = {"overall_f1_macro": metrics["overall"]["f1_macro"], "overall_f1_weighted": metrics["overall"]["f1_weighted"]}
    for dimension in DIMENSIONS:
        if dimension in metrics:
            row[f"{dimension}_f1_macro"] = metrics[dimension]["f1_macro"]
    return row


def fast_macro_f1(labels: np.ndarray, predictions: np.ndarray, num_classes: int) -> float:
    """Macro F1 with metric.py's class set (labelled classes plus predicted classes). Inputs are class indices."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    label_counts = np.bincount(labels, minlength=num_classes)
    prediction_counts = np.bincount(predictions, minlength=num_classes)
    hits = np.bincount(labels[labels == predictions], minlength=num_classes)
    present = (label_counts > 0) | (prediction_counts > 0)
    denominator = label_counts + prediction_counts
    f1 = np.where(denominator > 0, 2 * hits / np.maximum(denominator, 1), 0.0)
    return float(f1[present].mean()) if present.any() else 0.0


def fast_overall(targets: np.ndarray, logits: Mapping[str, np.ndarray]) -> dict:
    """Per-dimension and overall macro F1 from (N, 6) targets and per-dimension scores, numpy only."""
    result = {}
    for column, dimension in enumerate(DIMENSIONS):
        mask = targets[:, column] != IGNORE_INDEX
        if not mask.any():
            continue
        predicted = np.asarray(logits[dimension])[mask].argmax(axis=1)
        result[dimension] = fast_macro_f1(targets[mask, column], predicted, len(CLASSES[dimension]))
    result["overall"] = float(np.mean(list(result.values())))
    return result


def relevance_flags(labels: Mapping[str, str | None], sources: Mapping[str, str] | None = None) -> dict[str, bool]:
    """The challenge's relevance rules; only human labels trigger a rule (reproduces train.csv's flags exactly).

    ``labels`` maps dimension -> class; ``sources`` maps dimension -> "human"/"model" (default: all human).
    """

    def label(dimension: str) -> str | None:
        if sources is not None and sources.get(dimension) != "human":
            return None
        return labels.get(dimension)

    relevant = dict.fromkeys(DIMENSIONS, True)
    subject, background, overlay = label("subject"), label("background"), label("text_classification")
    if subject in ("logo", "placeholder", "energy_label"):
        for dimension in ("background", "perspective", "individuals", "text_classification"):
            relevant[dimension] = False
    if subject == "infographic":
        for dimension in ("background", "perspective", "individuals"):
            relevant[dimension] = False
    if subject in ("delivery_scope", "detail_closeup", "product_grouping"):
        relevant["perspective"] = False
    if background == "scene_lifestyle":
        relevant["subject"] = False
        relevant["perspective"] = False
    has_overlay = overlay is not None and overlay != "none"
    relevant["text_language"] = has_overlay or subject in ("infographic", "packaging", "package_and_product", "full_product")
    return relevant
