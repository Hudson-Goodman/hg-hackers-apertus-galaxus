"""Suspected label errors in train.csv from out-of-fold predictions (confident-learning style ranking).

For every scored human cell the model never trained on (out-of-fold logits), the suspicion score is
``p(predicted class) - p(given label)`` when the prediction disagrees with the label. The top cells go to:

- ``<work>/suspected_label_errors_draft.csv``: image_id, dimension, label, suggested_label, p_pred, p_given, verified
- ``<work>/review_errors.html``: thumbnails with product context for a fast human check (train images only)

After review (set ``verified`` to ``yes`` for confirmed rows), ``--finalize`` writes the 4-column CSV that goes to the
Galaxus hosts by direct message. These files contain labels: they stay in the work directory, never in git.

CLI::

    python -m src.mine_label_errors --logits <work>/runs/*/val_logits.npz --top 400
    python -m src.mine_label_errors --finalize
"""

from __future__ import annotations

import argparse
import glob
import html
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import load_logits, log_softmax
from .constants import CLASSES, DIMENSIONS
from .eval_utils import scored_mask


def suspected_errors(rows: pd.DataFrame, image_ids: list[str], logits: dict[str, np.ndarray], min_margin: float = 0.3) -> pd.DataFrame:
    position = {image_id: index for index, image_id in enumerate(image_ids)}
    rows = rows[rows["image_id"].isin(position)].reset_index(drop=True)
    index = np.array([position[image_id] for image_id in rows["image_id"]])
    records = []
    for dimension in DIMENSIONS:
        mask = scored_mask(rows, dimension).to_numpy()
        probs = np.exp(log_softmax(np.asarray(logits[dimension])[index[mask]]))
        labels = rows.loc[mask, dimension].to_numpy()
        given = np.array([CLASSES[dimension].index(label) for label in labels])
        predicted = probs.argmax(axis=1)
        p_given = probs[np.arange(len(given)), given]
        p_pred = probs.max(axis=1)
        for row_index, (image_id, label, pred, pp, pg) in enumerate(zip(rows.loc[mask, "image_id"], labels, predicted, p_pred, p_given)):
            if pred != CLASSES[dimension].index(label) and pp - pg >= min_margin:
                records.append(
                    {
                        "image_id": image_id,
                        "dimension": dimension,
                        "label": label,
                        "suggested_label": CLASSES[dimension][pred],
                        "p_pred": round(float(pp), 4),
                        "p_given": round(float(pg), 4),
                        "margin": round(float(pp - pg), 4),
                    }
                )
    frame = pd.DataFrame.from_records(records, columns=["image_id", "dimension", "label", "suggested_label", "p_pred", "p_given", "margin"])
    return frame.sort_values("margin", ascending=False).reset_index(drop=True)


def review_html(errors: pd.DataFrame, rows: pd.DataFrame, html_path: Path) -> str:
    rows = rows.set_index("image_id")
    cards = []
    for _, error in errors.iterrows():
        row = rows.loc[error["image_id"]]
        image_src = os.path.relpath(row["image_file"], html_path.parent)
        other = " · ".join(f"{d}: {row[d]}" + ("" if row[f"{d}_source"] == "human" else " (model)") for d in DIMENSIONS if d != error["dimension"])
        cards.append(
            f"""<div class="card"><img loading="lazy" src="{html.escape(image_src)}">
<div class="meta"><b>{html.escape(error['image_id'])}</b> · {html.escape(error['dimension'])}<br>
<span class="given">given: {html.escape(error['label'])} ({error['p_given']:.2f})</span><br>
<span class="suggested">suggested: {html.escape(error['suggested_label'])} ({error['p_pred']:.2f})</span><br>
<small>{html.escape(str(row['product_title']))} · {html.escape(str(row['brand']))} · {html.escape(str(row['product_type']))}</small><br>
<small class="other">{html.escape(other)}</small></div></div>"""
        )
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Suspected label errors (local review)</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}}
.card img{{width:100%;height:220px;object-fit:contain;background:repeating-conic-gradient(#eee 0 25%,#fff 0 50%) 50%/16px 16px}}
.given{{color:#b00020}}.suggested{{color:#006400}}.other{{color:#666}}</style></head>
<body><h1>{len(errors)} suspected label errors</h1><p>Local review only: contains competition images and labels. Never commit.</p>
<div class="grid">{''.join(cards)}</div></body></html>"""


def main() -> None:
    from .paths import read_part, work_dir

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logits", nargs="*", default=[], help="OOF npz files (globs allowed), e.g. one per fold")
    parser.add_argument("--top", type=int, default=400)
    parser.add_argument("--per-dimension", type=int, default=0, help="cap per dimension (0 = no cap)")
    parser.add_argument("--min-margin", type=float, default=0.3)
    parser.add_argument("--finalize", action="store_true", help="write the 4-column csv from verified draft rows")
    args = parser.parse_args()
    work = work_dir()
    draft_path = work / "suspected_label_errors_draft.csv"

    if args.finalize:
        draft = pd.read_csv(draft_path, dtype=str, keep_default_na=False)
        verified = draft[draft["verified"].str.lower().isin(["yes", "y", "1", "true"])]
        out = work / "suspected_label_errors.csv"
        verified[["image_id", "dimension", "label", "suggested_label"]].to_csv(out, index=False)
        print(f"{len(verified)} verified rows -> {out} (send by DM to the Galaxus hosts; never commit)")
        return

    paths = sorted({path for pattern in args.logits for path in glob.glob(pattern)})
    if not paths:
        raise SystemExit("no logits files given")
    image_ids, logits = [], {dimension: [] for dimension in DIMENSIONS}
    for path in paths:
        ids, values, _ = load_logits(path)
        image_ids.extend(ids)
        for dimension in DIMENSIONS:
            logits[dimension].append(values[dimension])
    logits = {dimension: np.concatenate(values) for dimension, values in logits.items()}
    if len(set(image_ids)) != len(image_ids):
        raise SystemExit("an image appears in two logits files: pass out-of-fold files of different folds only")

    rows = read_part("train")
    errors = suspected_errors(rows, image_ids, logits, args.min_margin)
    if args.per_dimension:
        errors = errors.groupby("dimension", group_keys=False).head(args.per_dimension)
    errors = errors.head(args.top).reset_index(drop=True)
    errors["verified"] = ""
    errors.to_csv(draft_path, index=False)
    html_path = work / "review_errors.html"
    html_path.write_text(review_html(errors, rows, html_path))
    print(f"{len(image_ids)} OOF images from {len(paths)} files; {len(errors)} suspects")
    print(errors.groupby("dimension").size().to_string())
    print(f"draft: {draft_path}\nreview: {html_path}")


if __name__ == "__main__":
    main()
