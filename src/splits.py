"""Product-grouped, rare-class-stratified folds of train.csv.

Every product goes to exactly one fold, so no image of a validation product is ever seen in training. Products are
assigned rarest-first (iterative stratification over all 41 scored human classes): each product goes to the fold
that most needs its rarest class, then its other classes, then images. Fold 0 (~20%) is the fast validation split;
folds 0-4 give out-of-fold predictions for label-error mining.

CLI: ``python -m src.splits`` writes ``<work>/splits.json`` and prints the per-fold rare-class table.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import DIMENSIONS, SEED
from .eval_utils import scored_mask


def class_keys(rows: pd.DataFrame) -> list[list[str]]:
    """Per image, the ``dimension/class`` keys of its scored cells."""
    masks = {dimension: scored_mask(rows, dimension).to_numpy() for dimension in DIMENSIONS}
    values = {dimension: rows[dimension].to_numpy() for dimension in DIMENSIONS}
    return [
        [f"{dimension}/{values[dimension][index]}" for dimension in DIMENSIONS if masks[dimension][index]]
        for index in range(len(rows))
    ]


def make_folds(rows: pd.DataFrame, n_folds: int = 5, seed: int = SEED) -> dict[str, int]:
    """product_id -> fold."""
    keys_per_image = class_keys(rows)
    product_counts: dict[str, Counter] = defaultdict(Counter)
    product_images: Counter = Counter()
    for product_id, keys in zip(rows["product_id"], keys_per_image):
        product_counts[product_id].update(keys)
        product_images[product_id] += 1
    totals = Counter()
    for counts in product_counts.values():
        totals.update(counts)
    targets = {key: total / n_folds for key, total in totals.items()}
    image_target = len(rows) / n_folds

    rng = random.Random(seed)
    products = sorted(product_images)
    rng.shuffle(products)

    def rarity(product_id: str) -> float:
        counts = product_counts[product_id]
        return min((totals[key] for key in counts), default=float("inf"))

    products.sort(key=rarity)  # stable: the shuffle breaks ties
    fold_counts = [Counter() for _ in range(n_folds)]
    fold_images = [0] * n_folds
    assignment: dict[str, int] = {}
    for product_id in products:
        counts = product_counts[product_id]
        rarest = min(counts, key=lambda key: totals[key]) if counts else None

        def score(fold: int) -> tuple:
            rare_need = (targets[rarest] - fold_counts[fold][rarest]) / targets[rarest] if rarest else 0.0
            all_need = sum((targets[key] - fold_counts[fold][key]) / targets[key] * n for key, n in counts.items())
            image_need = (image_target - fold_images[fold]) / image_target
            return (round(rare_need, 6), round(all_need, 6), image_need, rng.random())

        fold = max(range(n_folds), key=score)
        assignment[product_id] = fold
        fold_counts[fold].update(counts)
        fold_images[fold] += product_images[product_id]
    return assignment


def splits_path() -> Path:
    from .paths import work_dir

    return work_dir() / "splits.json"


def load_splits(path: Path | None = None) -> dict:
    return json.loads((path or splits_path()).read_text())


def fold_of_rows(rows: pd.DataFrame, splits: dict) -> np.ndarray:
    return rows["product_id"].map(splits["product_fold"]).to_numpy()


def rare_class_table(rows: pd.DataFrame, folds: np.ndarray, n_folds: int, top: int = 10) -> tuple[pd.DataFrame, list[str]]:
    keys_per_image = class_keys(rows)
    totals = Counter(key for keys in keys_per_image for key in keys)
    rarest = [key for key, _ in sorted(totals.items(), key=lambda item: item[1])[:top]]
    table = pd.DataFrame(0, index=rarest, columns=[f"fold{fold}" for fold in range(n_folds)])
    for keys, fold in zip(keys_per_image, folds):
        for key in keys:
            if key in table.index:
                table.loc[key, f"fold{fold}"] += 1
    table["total"] = table.sum(axis=1)
    return table, rarest


def main() -> None:
    from .paths import read_part

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--top", type=int, default=12, help="rare classes to print")
    args = parser.parse_args()

    rows = read_part("train")
    product_fold = make_folds(rows, args.folds, args.seed)
    folds = rows["product_id"].map(product_fold).to_numpy()
    image_fold = dict(zip(rows["image_id"], folds.tolist()))

    overlap = 0
    products_per_fold = [set(rows.loc[folds == fold, "product_id"]) for fold in range(args.folds)]
    for first in range(args.folds):
        for second in range(first + 1, args.folds):
            overlap += len(products_per_fold[first] & products_per_fold[second])

    table, _ = rare_class_table(rows, folds, args.folds, args.top)
    sizes = {
        f"fold{fold}": {"images": int((folds == fold).sum()), "products": len(products_per_fold[fold])}
        for fold in range(args.folds)
    }
    print("fold sizes:", sizes)
    print(f"product overlap between folds: {overlap}")
    print(table.to_string())
    dutch_ok = (table.loc["text_language/Dutch"].drop("total") >= 3).all()
    seal_ok = (table.loc["text_classification/certification_seal"].drop("total") >= 10).all()
    print(f"gate: every fold >= 3 Dutch: {dutch_ok}; >= 10 certification_seal: {seal_ok}; zero overlap: {overlap == 0}")

    payload = {
        "seed": args.seed,
        "n_folds": args.folds,
        "method": "product-grouped iterative stratification on the rarest scored human class",
        "fold_sizes": sizes,
        "product_fold": product_fold,
        "image_fold": image_fold,
    }
    splits_path().write_text(json.dumps(payload))
    print(f"written to {splits_path()}")


if __name__ == "__main__":
    main()
