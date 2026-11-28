"""Runtime OCR speed vs quality on a stratified train sample (Phase D2.1). Writes into the work dir, never the repo.

Every operating point runs on the same decoded images in one process with single-threaded ONNX sessions, so the
per-image milliseconds are comparable. Quality is measured against the 1280 px baseline (which reproduces the cached
``features_train.parquet`` OCR columns) and against the human labels of the sample.

    python -m src.ocr_bench run                 # ~15 min on a laptop CPU -> <work>/ocr_bench_raw.parquet
    python -m src.ocr_bench run --cuda          # the same on a GPU pod with onnxruntime-gpu (compare with --ocr-gpu)
    python -m src.ocr_bench report              # -> <work>/ocr_speed_bench.md

Operating points: ``s<max_side>`` = the OCR input's long side (``OCR_MAX_SIDE``); ``_det<n>`` = RapidOCR's detector
``limit_side_len`` (default 736, ``limit_type=min``: inputs whose short side is below it are *upscaled* for detection);
``_top<n>`` = recognition only on the n largest detected boxes (the detector pass is shared with the same-size point).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import OCR_MAX_SIDE, _polygon_area, ocr_input, ocr_summary

# (name, ocr max side, detector limit_side_len, max recognised boxes; 0 = all)
VARIANTS = [
    ("s1280", 1280, 736, 0),
    ("s960", 960, 736, 0),
    ("s768", 768, 736, 0),
    ("s640", 640, 736, 0),
    ("s1280_top25", 1280, 736, 25),
    ("s1280_top15", 1280, 736, 15),
    ("s1280_det512", 1280, 512, 0),
    ("s960_det512", 960, 512, 0),
    ("s768_det512", 768, 512, 0),
]
BASELINE = "s1280"

# (dimension, class, how many) -- all of a class when it has fewer; the rest of the 300 is a random draw
SAMPLE_PLAN = [
    ("text_language", "Dutch", 21),
    ("text_language", "Italian", 30),
    ("text_language", "other", 30),
    ("text_classification", "certification_seal", 30),
    ("text_classification", "nutritional_info", 40),
    ("text_classification", "technical_specs", 30),
    ("text_classification", "promotional_text", 30),
]


def human_relevant(rows: pd.DataFrame, dimension: str) -> pd.Series:
    return (rows[f"{dimension}_source"] == "human") & (rows[f"{dimension}_relevant"] == "true")


def stratified_sample(train: pd.DataFrame, size: int = 300, seed: int = 42) -> pd.DataFrame:
    """Deterministic sample: the SAMPLE_PLAN strata first (no image twice), then random other images up to ``size``."""
    rng = np.random.RandomState(seed)
    chosen: list[str] = []
    strata: dict[str, str] = {}
    for dimension, label, count in SAMPLE_PLAN:
        pool = train[human_relevant(train, dimension) & (train[dimension] == label) & ~train["image_id"].isin(chosen)]
        picked = pool["image_id"].to_numpy()
        if len(picked) > count:
            picked = rng.choice(picked, size=count, replace=False)
        for image_id in sorted(picked):
            chosen.append(image_id)
            strata[image_id] = f"{dimension}={label}"
    rest = train[~train["image_id"].isin(chosen)]["image_id"].to_numpy()
    for image_id in sorted(rng.choice(rest, size=max(0, size - len(chosen)), replace=False)):
        chosen.append(image_id)
        strata[image_id] = "random"
    sample = train.set_index("image_id").loc[chosen].reset_index()
    sample["stratum"] = sample["image_id"].map(strata)
    return sample


def make_engine(det_limit_side_len: int, use_cuda: bool = False):
    from rapidocr_onnxruntime import RapidOCR

    kwargs = {"intra_op_num_threads": 1, "inter_op_num_threads": 1, "det_limit_side_len": det_limit_side_len}
    if use_cuda:
        kwargs.update(det_use_cuda=True, rec_use_cuda=True, cls_use_cuda=True)
    return RapidOCR(**kwargs)


def detect(engine, image: np.ndarray):
    """RapidOCR's own steps up to detection (as ``RapidOCR.__call__`` with ``use_cls=False``), timed."""
    img = engine.load_img(image)
    raw_h, raw_w = img.shape[:2]
    img, ratio_h, ratio_w = engine.preprocess(img)
    record = {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
    img, record = engine.maybe_add_letterbox(img, record)
    started = time.perf_counter()
    boxes, _ = engine.auto_text_det(img)
    det_ms = 1000 * (time.perf_counter() - started)
    return img, boxes, record, (raw_h, raw_w), det_ms


def recognise(engine, img, boxes, record, raw_hw, max_boxes: int = 0):
    """Crop + recognise (all boxes, or the ``max_boxes`` largest) and map back to input coordinates, timed."""
    started = time.perf_counter()
    if boxes is None or not len(boxes):
        return [], 0.0, 0
    if max_boxes and len(boxes) > max_boxes:
        areas = [_polygon_area(box) for box in boxes]
        keep = sorted(np.argsort(areas, kind="stable")[::-1][:max_boxes])
        boxes = [boxes[index] for index in keep]
    crops = engine.get_crop_img_list(img, boxes)
    recognised, _ = engine.text_rec(crops, False)
    points = engine._get_origin_points(boxes, record, *raw_hw)
    result = [
        [box.tolist(), text, score]
        for box, (text, score, *_) in zip(points, recognised)
        if float(score) >= engine.text_score
    ]
    return result, 1000 * (time.perf_counter() - started), len(boxes)


def run(sample: pd.DataFrame, use_cuda: bool = False, progress: bool = True) -> pd.DataFrame:
    from .image_prep import load_rgb

    engines = {limit: make_engine(limit, use_cuda) for limit in sorted({variant[2] for variant in VARIANTS})}
    warm = np.full((64, 256, 3), 255, np.uint8)
    for engine in engines.values():  # first-call session setup is not per-image cost
        engine(warm, use_cls=False)
    records = []
    started = time.time()
    for index, row in enumerate(sample.itertuples(index=False), start=1):
        tick = time.perf_counter()
        rgb, _ = load_rgb(row.image_file, draft_side=OCR_MAX_SIDE)
        decode_ms = 1000 * (time.perf_counter() - tick)
        detected = {}
        for name, max_side, det_limit, max_boxes in VARIANTS:
            tick = time.perf_counter()
            image = ocr_input(rgb, max_side)
            prep_ms = 1000 * (time.perf_counter() - tick)
            key = (max_side, det_limit)
            if min(image.size) < 8:
                result, det_ms, rec_ms, recognised = [], 0.0, 0.0, 0
                n_boxes = 0
            else:
                if key not in detected:
                    detected[key] = detect(engines[det_limit], np.asarray(image))
                img, boxes, record, raw_hw, det_ms = detected[key]
                n_boxes = 0 if boxes is None else len(boxes)
                result, rec_ms, recognised = recognise(engines[det_limit], img, boxes, record, raw_hw, max_boxes)
            tick = time.perf_counter()
            summary = ocr_summary(result, image.width, image.height)
            post_ms = 1000 * (time.perf_counter() - tick)
            records.append(
                {
                    "image_id": row.image_id,
                    "variant": name,
                    "max_side": max_side,
                    "det_limit": det_limit,
                    "max_boxes": max_boxes,
                    "ocr_w": image.width,
                    "ocr_h": image.height,
                    "decode_ms": decode_ms,
                    "det_ms": det_ms,
                    "rec_ms": rec_ms,
                    "ocr_ms": prep_ms + det_ms + rec_ms + post_ms,
                    "det_boxes": n_boxes,
                    "rec_boxes": recognised,
                    **summary,
                }
            )
        if progress and (index % 25 == 0 or index == len(sample)):
            print(f"  {index}/{len(sample)} images, {time.time() - started:.0f}s", flush=True)
    return pd.DataFrame.from_records(records)


def quality(frame: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Per operating point: language hint / nutrition / box-recall quality on the sample's human labels."""
    from .constants import CLASSES
    from .eval_utils import fast_macro_f1
    from .features import _metadata_value, ocr_language_hint, ocr_text_signals

    labels = train.set_index("image_id")
    languages = CLASSES["text_language"]
    baseline_hint = {}
    out = []
    for name, group in frame.groupby("variant", sort=False):
        group = group.join(labels, on="image_id", rsuffix="_label")
        hints, nutrition = [], []
        for row in group.to_dict("records"):
            hints.append(ocr_language_hint(row, brand=_metadata_value(row, "brand"))["lang_hint"])
            nutrition.append(ocr_text_signals(row)["nutrition_kw"] or row["ocr_nutrient_concepts"] >= 4)
        group = group.assign(hint=hints, nutrition=nutrition)
        if name == BASELINE:
            baseline_hint = dict(zip(group["image_id"], group["hint"]))
        language = group[human_relevant(group, "text_language")]
        truth = language["text_language"].map(languages.index).to_numpy()
        predicted = language["hint"].map(languages.index).to_numpy()
        recall = {
            label: float(((truth == languages.index(label)) & (predicted == truth)).sum() / max(1, (truth == languages.index(label)).sum()))
            for label in ("Dutch", "Italian")
        }
        text = group[human_relevant(group, "text_classification")]
        positive = (text["text_classification"] == "nutritional_info").to_numpy()
        fired = text["nutrition"].to_numpy().astype(bool)
        precision = (fired & positive).sum() / max(1, fired.sum())
        nutrition_recall = (fired & positive).sum() / max(1, positive.sum())
        has_text = (human_relevant(group, "text_language") & (group["text_language"] != "none")) | (
            human_relevant(group, "text_classification") & (group["text_classification"] != "none")
        )
        out.append(
            {
                "variant": name,
                "lang_macro_f1": fast_macro_f1(truth, predicted, len(languages)),
                "dutch_recall": recall["Dutch"],
                "italian_recall": recall["Italian"],
                "lang_same_as_1280": float(np.mean([baseline_hint.get(i) == h for i, h in zip(group["image_id"], group["hint"])])),
                "nutrition_f1": 2 * precision * nutrition_recall / max(1e-9, precision + nutrition_recall),
                "box_recall": float((group.loc[has_text, "ocr_box_count"] > 0).mean()),
                "lang_cells": len(language),
                "nutrition_pos": int(positive.sum()),
                "text_images": int(has_text.sum()),
            }
        )
    return pd.DataFrame(out).set_index("variant")


def write_report(path: Path) -> str:
    from .features import load_features
    from .paths import read_part, work_dir

    frame = pd.read_parquet(path)
    timing = frame.groupby("variant", sort=False).agg(
        median=("ocr_ms", "median"), mean=("ocr_ms", "mean"), p90=("ocr_ms", lambda x: x.quantile(0.9)),
        det=("det_ms", "mean"), rec=("rec_ms", "mean"), boxes=("ocr_box_count", "mean"),
    )
    base = timing.loc[BASELINE, "mean"]
    scores = quality(frame, read_part("train"))
    reference = scores.loc[BASELINE]
    n_images = frame["image_id"].nunique()
    lines = [
        f"# Runtime OCR speed vs quality ({n_images} stratified train images, {frame['stratum'].nunique()} strata, seed 42)",
        "",
        "Single process, ONNX sessions with 1 intra-op thread, every operating point on the same decoded image (laptop",
        "CPU, Apple M-series; the pod's vCPUs are slower in absolute terms, so read the ratios). `ocr_ms` = resize + detection",
        "+ recognition + summary (no decode). Projected throughput = 6 workers x 1000 / mean ms. Quality is on this sample's",
        "human labels (language hint = `ocr_language_hint` on the variant's OCR text; nutrition = expanded keywords or >= 4",
        "concepts; box recall = images with text per the labels that get >= 1 OCR box).",
        "",
        "| operating point | median ms | mean ms | p90 ms | speedup (mean) | 6-worker img/s | det % | lang macro F1 | Dutch rec. | Italian rec. | hint = 1280 | nutrition F1 | box recall |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, row in timing.iterrows():
        q = scores.loc[name]
        lines.append(
            f"| {name} | {row['median']:.0f} | {row['mean']:.0f} | {row['p90']:.0f} | {base / row['mean']:.2f}x | "
            f"{6000 / row['mean']:.1f} | {100 * row['det'] / max(1e-9, row['det'] + row['rec']):.0f}% | "
            f"{q['lang_macro_f1']:.3f} ({q['lang_macro_f1'] - reference['lang_macro_f1']:+.3f}) | {q['dutch_recall']:.2f} | "
            f"{q['italian_recall']:.2f} | {q['lang_same_as_1280']:.1%} | {q['nutrition_f1']:.3f} "
            f"({q['nutrition_f1'] - reference['nutrition_f1']:+.3f}) | {q['box_recall']:.3f} |"
        )
    random_part = frame[frame["stratum"] == "random"]
    if len(random_part):
        timing = random_part.groupby("variant", sort=False).agg(
            median=("ocr_ms", "median"), mean=("ocr_ms", "mean"), det=("det_ms", "mean"), rec=("rec_ms", "mean"),
            empty=("det_boxes", lambda x: (x == 0).mean()),
        )
        base = timing.loc[BASELINE, "mean"]
        lines += [
            "",
            f"## Speed on the {random_part['image_id'].nunique()} randomly drawn images only (closest to the real image mix)",
            "",
            f"The strata above over-represent text-heavy images ({(frame.loc[frame['variant'] == BASELINE, 'det_boxes'] == 0).mean():.0%} "
            f"without any box vs {(load_features('train')['ocr_box_count'] == 0).mean():.0%} in the cached train features), which",
            "inflates the recogniser's share. On the random part:",
            "",
            "| operating point | median ms | mean ms | speedup (mean) | 6-worker img/s | det % | images without a box |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, row in timing.iterrows():
            lines.append(
                f"| {name} | {row['median']:.0f} | {row['mean']:.0f} | {base / row['mean']:.2f}x | {6000 / row['mean']:.1f} | "
                f"{100 * row['det'] / max(1e-9, row['det'] + row['rec']):.0f}% | {row['empty']:.0%} |"
            )
    baseline = frame[frame["variant"] == BASELINE]
    empty = baseline[baseline["det_boxes"] == 0]
    capped = (baseline["det_boxes"] > 25).mean()
    lines += [
        "",
        f"Sample: {int(reference['lang_cells'])} human `text_language` cells, {int(reference['nutrition_pos'])} human "
        f"`nutritional_info` positives, {int(reference['text_images'])} images with text per the labels.",
        "",
        "## Where the time goes (1280 baseline)",
        "",
        f"- Detector {baseline['det_ms'].mean():.0f} ms vs recogniser {baseline['rec_ms'].mean():.0f} ms per image on average "
        f"({100 * baseline['det_ms'].sum() / (baseline['det_ms'].sum() + baseline['rec_ms'].sum()):.0f}% detection).",
        f"- {len(empty)} of {len(baseline)} images ({len(empty) / len(baseline):.0%}) have no detected box; they still cost "
        f"{empty['ocr_ms'].median():.0f} ms median (detection only).",
        f"- Recognition grows with the box count: median {baseline['det_boxes'].median():.0f} boxes, "
        f"{capped:.0%} of images have more than 25 (the only ones a top-25 cap changes; "
        f"{(baseline.loc[baseline['det_boxes'] > 25, 'stratum'] == 'text_classification=nutritional_info').sum()} of them are "
        "nutrition tables, which is why the cap costs nutrition F1).",
        "- RapidOCR's detector upscales any input whose short side is below `limit_side_len` (736) before detection, so "
        "a smaller `OCR_MAX_SIDE` saves detection time only on images whose short side stays above 736 after resizing.",
        "",
    ]
    report = "\n".join(lines)
    out = work_dir() / "ocr_speed_bench.md"
    out.write_text(report)
    print(report)
    print(f"\nwritten to {out}")
    return report


def raw_path() -> Path:
    from .paths import work_dir

    return work_dir() / "ocr_bench_raw.parquet"


def main() -> None:
    from .paths import read_part

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["run", "report"])
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="run: only the first N sampled images (smoke test)")
    parser.add_argument("--cuda", action="store_true", help="run: onnxruntime-gpu sessions (GPU pod)")
    parser.add_argument("--out", default=None, help="run: parquet path (default <work>/ocr_bench_raw.parquet)")
    args = parser.parse_args()

    if args.mode == "run":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        sample = stratified_sample(read_part("train"), args.size, args.seed)
        if args.limit:
            sample = sample.head(args.limit)
        print(f"{len(sample)} images x {len(VARIANTS)} operating points; strata: {sample.stratum.value_counts().to_dict()}")
        frame = run(sample, use_cuda=args.cuda)
        frame = frame.merge(sample[["image_id", "stratum"]], on="image_id")
        out = Path(args.out) if args.out else raw_path()
        frame.to_parquet(out, index=False)
        print(frame.groupby("variant", sort=False).ocr_ms.agg(["median", "mean"]).round(0).to_string())
        print(f"written to {out}")
    else:
        write_report(raw_path())


if __name__ == "__main__":
    main()
