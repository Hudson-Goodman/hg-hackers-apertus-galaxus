"""High-confidence pseudo-labels on the unlabelled dev images (allowed by the rules), for ``train.py --extra-pseudo-csv``.

A cell is kept when the (calibrated) top probability of its dimension reaches the threshold *and* the relevance rules,
applied to the pseudo-labels themselves, keep the dimension. Everything else stays empty (not in the loss).

    python -m src.pseudo_labels --logits <ckpt>/predictions/dev_logits.npz --threshold 0.95 \\
        --calibration <run>/calibration.json --out <work>/pseudo_dev.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .calibrate import apply_calibration, load_calibration, load_logits
from .constants import CLASSES, DIMENSIONS
from .eval_utils import relevance_flags


def pseudo_label_frame(image_ids, logits, threshold: float | dict, calibration=None) -> pd.DataFrame:
    scores = apply_calibration(logits, calibration)
    frame = pd.DataFrame({"image_id": list(image_ids)})
    probabilities = {}
    for dimension in DIMENSIONS:
        values = np.exp(scores[dimension] - scores[dimension].max(axis=1, keepdims=True))
        probabilities[dimension] = values / values.sum(axis=1, keepdims=True)
    labels = {dimension: [CLASSES[dimension][i] for i in probabilities[dimension].argmax(1)] for dimension in DIMENSIONS}
    confident = {
        dimension: probabilities[dimension].max(1) >= (threshold[dimension] if isinstance(threshold, dict) else threshold)
        for dimension in DIMENSIONS
    }
    for dimension in DIMENSIONS:
        frame[dimension] = ""
    for row in range(len(frame)):
        row_labels = {dimension: labels[dimension][row] for dimension in DIMENSIONS}
        relevant = relevance_flags(row_labels)
        for dimension in DIMENSIONS:
            if confident[dimension][row] and relevant[dimension]:
                frame.iat[row, frame.columns.get_loc(dimension)] = row_labels[dimension]
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logits", required=True, help="dev_logits.npz from predict.py")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    image_ids, logits, _ = load_logits(args.logits)
    frame = pseudo_label_frame(image_ids, logits, args.threshold, load_calibration(args.calibration))
    frame.to_csv(args.out, index=False)
    filled = {dimension: int((frame[dimension] != "").sum()) for dimension in DIMENSIONS}
    print(f"{len(frame)} dev images, filled cells per dimension: {filled} -> {args.out}")


if __name__ == "__main__":
    main()
