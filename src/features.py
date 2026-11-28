"""Fast auxiliary signals, injected into the prompt as two compact text lines (never drawn onto the pixels).

1. Deterministic CV stats (Pillow + NumPy, a few ms per image): original size, aspect, alpha, border brightness
   and white fraction (the guideline's ``white`` = brightness >= 250), border colour spread (``color`` vs
   ``scene_lifestyle``) and per-edge foreground contact (cut-off products -> ``detail_closeup``); Phase D adds
   EU energy-label colour bars (``energy_label``) and the number of separate non-white objects (multiview,
   delivery scope, multipacks), < 1 ms together.
2. Open-weights OCR (RapidOCR, PP-OCRv4 ONNX): top text snippets by box area, text area fraction, a nutrition
   table keyword flag and a count of nutrient concepts (``nutritional_info``, ``text_language``).
3. Prompt-time signals from the cached OCR text (no OCR rerun, so cache == runtime): an offline language hint
   (Lingua, open weights) after the guideline's brand / tech-term / number filtering, an expanded nutrition flag
   (supplement tables), and certification / technical-measurement keyword flags.
4. Optional (Phase E): an object-orientation hint from an open-weights 3D orientation model (Orient Anything),
   computed outside this module and merged in as ``orient_*`` columns (``ORIENT_COLUMNS``; not part of
   ``FEATURE_COLUMNS``, so parquets and models without them are unchanged). Mirroring negates the azimuth.

CLI (caches to ``<work>/features_<part>.parquet``)::

    python -m src.features --parts train dev --workers 14            # CV + OCR for every image
    python -m src.features --parts train --limit 200 --bench          # speed check + sample prompts
    python -m src.features --diagnose                                 # signal vs label correlations (+ probe)
    python -m src.features --update-cv-only --workers 8               # new CV columns only, OCR cache untouched
    python -m src.features --merge-orient <work>/orient_train.parquet --parts train [--dry-run]
                                                                      # merge orient_* columns + sign/probe check
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import time
from collections.abc import Collection, Mapping
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .image_prep import load_rgb

CV_MAX_SIDE = 512
OCR_MAX_SIDE = 1280
OCR_TEXT_CHARS = 200
OCR_FULL_TEXT_CHARS = 2000
OCR_PROMPT_CHARS = 280  # the quoted OCR snippet in the prompt (smart_ocr_snippet)
# The CV/OCR prompt lines' format. 1: Phase A/B lines; 2: Phase D (language hint, expanded nutrition flag, keyword
# flags, energy-label bars, foreground objects). train.py stores it in jev_config.json; predict.py warns on a mismatch.
PROMPT_VERSION = 2

NUTRITION_KEYWORDS = re.compile(
    r"n[aä]hrwert|brennwert|valeurs?\s*nutritionnel|valori\s*nutrizional|nutrition\s*facts|"
    r"nutrition(al)?\s*(information|values|declaration)|analytische\s*bestandteile|constituants\s*analytiques|"
    r"%\s*nrv|rohasche|rohprotein|voedingswaarde",
    re.IGNORECASE,
)
# Language-independent nutrient concepts; OCR often drops the spaces, so no word boundaries are required.
NUTRIENT_CONCEPTS = {
    "energy": re.compile(r"energ|kcal|\bkj\b|brennwert", re.IGNORECASE),
    "fat": re.compile(r"fett|\bfat|graisse|grassi|lipid|vet\b", re.IGNORECASE),
    "carbohydrate": re.compile(r"kohlenhydrat|carbohydrat|glucide|carboidrat|koolhydrat", re.IGNORECASE),
    "sugar": re.compile(r"zucker|sugar|sucre|zuccher|suiker", re.IGNORECASE),
    "protein": re.compile(r"eiwei|protein|prot[ée]ine|rohprotein", re.IGNORECASE),
    "salt": re.compile(r"salz|\bsalt|\bsel\b|\bsale\b|\bzout", re.IGNORECASE),
    "fibre": re.compile(r"ballaststoff|fibre|fiber|fibra|vezel|rohfaser", re.IGNORECASE),
}

FEATURE_COLUMNS = [
    "orig_w",
    "orig_h",
    "aspect_ratio",
    "had_alpha",
    "alpha_transparent_frac",
    "border_luma_median",
    "border_luma_p25",
    "border_white_frac_250",
    "border_rgb_std",
    "border_unique_color_bucket_ratio",
    "edge_touch_top",
    "edge_touch_bottom",
    "edge_touch_left",
    "edge_touch_right",
    "energy_bar_score",
    "fg_component_count",
    "fg_area_frac",
    "ocr_done",
    "ocr_text",
    "ocr_full_text",
    "ocr_box_count",
    "ocr_area_frac",
    "ocr_mean_score",
    "ocr_has_nutrition_kw",
    "ocr_nutrient_concepts",
]


# --------------------------------------------------------------------------------------------------------------
# CV stats
# --------------------------------------------------------------------------------------------------------------


def _downscaled(rgb: Image.Image, max_side: int) -> Image.Image:
    if max(rgb.size) <= max_side:
        return rgb
    factor = max(1, int(max(rgb.size) // max_side))
    reduced = rgb.reduce(factor) if factor > 1 else rgb
    if max(reduced.size) > max_side:
        reduced = reduced.copy()
        reduced.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    return reduced


# EU energy label scale A..G as hue bands (degrees), top to bottom: dark green / green, yellow-green, yellow,
# orange, red. A pixel counts when saturated and bright (HSV S > 0.55, V > 0.45).
ENERGY_BANDS = ((85, 165), (65, 85), (48, 65), (22, 48), (-20, 12))
ENERGY_BAND_MIN_FRAC = 0.002  # a band is present with at least this share of the (downscaled) pixels
FG_SIDE = 128  # foreground geometry on a ~128 px thumbnail
FG_MIN_COMPONENT_FRAC = 0.015
NEW_CV_COLUMNS = ["energy_bar_score", "fg_component_count", "fg_area_frac"]


def energy_bar_score(small: Image.Image) -> float:
    """0..5: how many EU energy-label colour bands (green -> red) appear, stacked in label order from top to bottom.

    The longest chain of present bands whose vertical centroids increase in band order (green above yellow above
    orange above red), so colourful photos with the hues in random places score low.
    """
    hsv = np.asarray(_downscaled(small, 256).convert("HSV"), dtype=np.int16)
    hue = hsv[..., 0].astype(np.float32) * (360.0 / 256.0)
    vivid = (hsv[..., 1] > 140) & (hsv[..., 2] > 115)
    if not vivid.any():
        return 0.0
    rows = np.broadcast_to(np.arange(hsv.shape[0], dtype=np.float32)[:, None], vivid.shape)
    centroids = []
    for low, high in ENERGY_BANDS:
        band = vivid & (((hue >= low) & (hue < high)) | ((hue >= 360 + low) if low < 0 else False))
        if band.mean() >= ENERGY_BAND_MIN_FRAC:
            centroids.append(float(rows[band].mean()))
    best = [1] * len(centroids)  # longest increasing chain of centroids, in band order
    for i in range(len(centroids)):
        for j in range(i):
            if centroids[j] < centroids[i]:
                best[i] = max(best[i], best[j] + 1)
    return float(max(best, default=0))


def foreground_geometry(small: Image.Image) -> tuple[int, float]:
    """Large non-white blobs (>= 1.5% of the image) and the non-white fraction, on a ~128 px thumbnail.

    On white-background images: one product, or several separated ones (multiview, delivery scope, multipacks).
    """
    from scipy import ndimage

    mask = np.asarray(_downscaled(small, FG_SIDE), dtype=np.uint8).min(axis=2) < 240
    if not mask.any():
        return 0, 0.0
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    return int((sizes >= FG_MIN_COMPONENT_FRAC * mask.size).sum()), float(mask.mean())


def cv_stats(rgb: Image.Image, info: Mapping) -> dict:
    """Border and edge statistics of the white-composited RGB image."""
    small = _downscaled(rgb, CV_MAX_SIDE)
    pixels = np.asarray(small, dtype=np.uint8)
    height, width = pixels.shape[:2]
    margin = max(2, int(round(0.02 * min(height, width))))
    margin_h, margin_w = min(margin, height), min(margin, width)
    if height <= 2 * margin_h or width <= 2 * margin_w:
        border = pixels.reshape(-1, 3)
    else:
        border = np.concatenate(
            [
                pixels[:margin_h].reshape(-1, 3),
                pixels[-margin_h:].reshape(-1, 3),
                pixels[margin_h:-margin_h, :margin_w].reshape(-1, 3),
                pixels[margin_h:-margin_h, -margin_w:].reshape(-1, 3),
            ]
        )
    border_float = border.astype(np.float32)
    luma = border_float @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    buckets = (border >> 5).astype(np.int32)  # 8 levels per channel, 512 buckets
    bucket_ids = buckets[:, 0] * 64 + buckets[:, 1] * 8 + buckets[:, 2]
    non_white = pixels.min(axis=2) < 245
    components, fill = foreground_geometry(small)

    orig_w, orig_h = int(info["orig_w"]), int(info["orig_h"])
    return {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "aspect_ratio": orig_w / max(1, orig_h),
        "had_alpha": bool(info["had_alpha"]),
        "alpha_transparent_frac": float(info.get("alpha_transparent_frac", 0.0)),
        "border_luma_median": float(np.median(luma)),
        "border_luma_p25": float(np.percentile(luma, 25)),
        "border_white_frac_250": float((border.min(axis=1) >= 250).mean()),
        "border_rgb_std": float(border_float.std(axis=0).mean()),
        "border_unique_color_bucket_ratio": float(len(np.unique(bucket_ids)) / 512.0),
        "edge_touch_top": float(non_white[0].mean()),
        "edge_touch_bottom": float(non_white[-1].mean()),
        "edge_touch_left": float(non_white[:, 0].mean()),
        "edge_touch_right": float(non_white[:, -1].mean()),
        "energy_bar_score": energy_bar_score(small),
        "fg_component_count": components,
        "fg_area_frac": fill,
    }


# --------------------------------------------------------------------------------------------------------------
# OCR
# --------------------------------------------------------------------------------------------------------------

_OCR_ENGINES: dict[tuple[int, bool], object] = {}


def ocr_cuda_available() -> bool:
    try:
        import onnxruntime

        return "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:  # noqa: BLE001 - no onnxruntime at all: no CUDA OCR either
        return False


def get_ocr_engine(threads: int = 1, use_cuda: bool = False):
    """A process-wide RapidOCR engine per (threads, cuda) setting (PP-OCRv4 det/rec ONNX, open weights).

    ``use_cuda`` needs ``onnxruntime-gpu`` (CUDAExecutionProvider); without it a clear warning is printed and the
    CPU engine is returned, so ``predict.py --ocr-gpu`` never fails on a pod without the GPU build.
    ``GALAXUS_OCR_CUDA=1`` turns ``use_cuda`` on for every caller (e.g. the ``--workers`` pool of ``--parts``): needs
    onnxruntime-gpu built for the local CUDA (1.26.0 for CUDA 12; 1.27+ is CUDA 13) and its libraries findable.
    """
    use_cuda = use_cuda or os.environ.get("GALAXUS_OCR_CUDA") == "1"
    if use_cuda and not ocr_cuda_available():
        print("WARNING: --ocr-gpu: onnxruntime has no CUDAExecutionProvider (install onnxruntime-gpu); OCR runs on the CPU")
        use_cuda = False
    key = (threads, use_cuda)
    if key not in _OCR_ENGINES:
        from rapidocr_onnxruntime import RapidOCR

        kwargs = {"intra_op_num_threads": threads, "inter_op_num_threads": 1} if threads > 0 else {}
        if use_cuda:
            kwargs.update(det_use_cuda=True, rec_use_cuda=True, cls_use_cuda=True)
        _OCR_ENGINES[key] = RapidOCR(**kwargs)
    return _OCR_ENGINES[key]


def ocr_input(rgb: Image.Image, max_side: int = OCR_MAX_SIDE) -> Image.Image:
    """The image as OCR reads it: at most ``max_side`` (default OCR_MAX_SIDE) pixels on its long side.

    The cached ``features_*.parquet`` were built with OCR_MAX_SIDE; a checkpoint records the value it was trained with
    as ``ocr_max_side`` in ``jev_config.json`` and ``predict.py`` reads it from there.
    """
    if max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    return rgb


def _polygon_area(points) -> float:
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return 0.5 * abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs))))


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace('"', "'")).strip()


def nutrient_concepts(text: str) -> int:
    return sum(bool(pattern.search(text)) for pattern in NUTRIENT_CONCEPTS.values())


def ocr_stats(rgb: Image.Image, engine=None, max_side: int = OCR_MAX_SIDE) -> dict:
    engine = engine or get_ocr_engine()
    image = ocr_input(rgb, max_side)
    if min(image.size) < 8:
        boxes = []
    else:
        result, _ = engine(np.asarray(image), use_cls=False)
        boxes = result or []
    return ocr_summary(boxes, image.width, image.height)


def ocr_summary(boxes, width: int, height: int) -> dict:
    """The cached OCR columns from RapidOCR's ``(points, text, score)`` boxes on a ``width`` x ``height`` input."""
    area = float(width * height)
    entries = []
    for points, text, score in boxes:
        text = clean_text(str(text))
        if text:
            entries.append((_polygon_area(points), text, float(score)))
    full_text = " ".join(text for _, text, _ in entries)
    by_area = sorted(entries, key=lambda entry: -entry[0])
    snippet, length = [], 0
    for _, text, _ in by_area:
        if length >= OCR_TEXT_CHARS:
            break
        snippet.append(text)
        length += len(text) + 3
    return {
        "ocr_done": True,
        "ocr_text": " | ".join(snippet)[:OCR_TEXT_CHARS],
        "ocr_full_text": full_text[:OCR_FULL_TEXT_CHARS],
        "ocr_box_count": len(entries),
        "ocr_area_frac": min(1.0, sum(entry[0] for entry in entries) / max(1.0, area)),
        "ocr_mean_score": float(np.mean([entry[2] for entry in entries])) if entries else 0.0,
        "ocr_has_nutrition_kw": bool(NUTRITION_KEYWORDS.search(full_text)),
        "ocr_nutrient_concepts": nutrient_concepts(full_text),
    }


# --------------------------------------------------------------------------------------------------------------
# OCR text signals, derived from the cached OCR text when the prompt is built (no OCR rerun: cache == runtime)
# --------------------------------------------------------------------------------------------------------------

# Open-weights, offline language ID (lingua-language-detector, Apache-2.0; its models ship inside the wheel).
# The five scored languages plus common others, so short product text is not read as an obscure language.
LANG_CLASSES = {"GERMAN": "German", "ENGLISH": "English", "FRENCH": "French", "ITALIAN": "Italian", "DUTCH": "Dutch"}
LANG_OTHERS = (
    "SPANISH", "POLISH", "CZECH", "PORTUGUESE", "SWEDISH", "DANISH", "FINNISH", "HUNGARIAN", "GREEK", "TURKISH",
    "ROMANIAN", "RUSSIAN", "JAPANESE", "CHINESE",
)
LANG_LOW_ACCURACY = False
LANG_TEXT_CHARS = 400  # the detector reads at most this much of the filtered text
# Measured on the 5,135 human text_language cells of train.csv (execution_summary_phase_d.md): short garbled OCR
# strings ("INTENSITYANDROAST") are read as Danish/Swedish/Finnish at low confidence, so the rare classes need a
# confident detection, and a handful of letters is more often branding (guideline: "none") than a language.
LANG_MIN_LETTERS = 12  # fewer letters left after filtering -> "none"
LANG_RARE_MIN_CONF = {"Dutch": 0.9, "other": 0.9}  # below this the next class wins (the rare one stays as runner-up)
LANG_CONFIDENT = 0.85  # below this the runner-up class is reported too

# labeling_guideline.md (text_language): technical terms used the same way in every language, product-line suffixes,
# and units are not language. Tokens with a digit (numbers, dimensions, model codes) are dropped as well.
LANGUAGE_NEUTRAL_WORDS = frozenset(
    "usb usb-c type-c hdmi led leds oled qled lcd wi-fi wifi bluetooth hd uhd fhd pro ultra max plus edition mini lite "
    "xl xxl xs rgb nfc gps cpu gpu ssd hdd ram smart "
    "g kg mg ml cl dl l cm mm m km v w kw kwh wh mah hz khz mhz ghz db lm kcal kj gb tb mb mp".split()
)
_LANG_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
_HAS_DIGIT = re.compile(r"\d")
_LANG_DETECTORS: dict[bool, object] = {}


def get_language_detector(low_accuracy: bool = LANG_LOW_ACCURACY):
    """A process-wide Lingua detector over LANG_CLASSES + LANG_OTHERS (models load lazily, on first use)."""
    if low_accuracy not in _LANG_DETECTORS:
        from lingua import Language, LanguageDetectorBuilder

        builder = LanguageDetectorBuilder.from_languages(*(getattr(Language, name) for name in (*LANG_CLASSES, *LANG_OTHERS)))
        if low_accuracy:
            builder = builder.with_low_accuracy_mode()
        _LANG_DETECTORS[low_accuracy] = builder.build()
    return _LANG_DETECTORS[low_accuracy]


def language_words(text: str, brand: str = "") -> list[str]:
    """The OCR words that can carry a language: no brand, numbers, units, dimensions or language-neutral tech terms."""
    brand_keys = {_normalized(brand)} | {_normalized(word) for word in brand.split()} if brand else set()
    brand_keys.discard("")
    words = []
    for token in text.split():
        if _HAS_DIGIT.search(token):
            continue
        for word in _LANG_WORD.findall(token):
            if len(word) < 2 or word.casefold() in LANGUAGE_NEUTRAL_WORDS or _normalized(word) in brand_keys:
                continue
            words.append(word)
    return words


NO_LANGUAGE = {"lang_hint": "none", "lang_conf": 0.0, "lang_top2": "", "lang_word_count": 0}


@lru_cache(maxsize=1 << 16)
def _language_hint(text: str, brand: str, low_accuracy: bool) -> tuple[str, float, str, int]:
    words = language_words(text, brand)
    if sum(len(word) for word in words) < LANG_MIN_LETTERS:
        return "none", 0.0, "", len(words)
    kept, length = [], 0
    for word in words:
        if length + len(word) > LANG_TEXT_CHARS:
            break
        kept.append(word)
        length += len(word) + 1
    scores = dict.fromkeys([*LANG_CLASSES.values(), "other"], 0.0)
    for value in get_language_detector(low_accuracy).compute_language_confidence_values(" ".join(kept)):
        scores[LANG_CLASSES.get(value.language.name, "other")] += value.value
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    best, confidence = next((name, score) for name, score in ranked if score >= LANG_RARE_MIN_CONF.get(name, 0.0))
    second = next(name for name, _ in ranked if name != best)
    return best, round(confidence, 4), second if confidence < LANG_CONFIDENT else "", len(words)


def ocr_language_hint(features: Mapping, brand: str = "", low_accuracy: bool = LANG_LOW_ACCURACY) -> dict:
    """The dominant language of the OCR text, as a ``text_language`` class (German ... Dutch, other, none).

    Reads ``ocr_full_text`` (``ocr_text`` as fallback) and filters it as the guideline does before detection: the
    brand (only when given; with dropped metadata ``brand`` is empty, so nothing about it can leak), numbers, units,
    dimensions and language-neutral technical terms. Too few letters left -> ``none``. Returns ``lang_hint``,
    ``lang_conf`` (0..1, the class's summed Lingua confidence), ``lang_top2`` (runner-up when not confident) and
    ``lang_word_count`` (words left after filtering). Cached per (text, brand).
    """
    if not features.get("ocr_done", False):
        return dict(NO_LANGUAGE)
    text = str(features.get("ocr_full_text", "") or "") or str(features.get("ocr_text", "") or "").replace(" | ", " ")
    hint, confidence, second, count = _language_hint(text, brand or "", low_accuracy)
    return {"lang_hint": hint, "lang_conf": confidence, "lang_top2": second, "lang_word_count": count}


# Nutrition tables the cached NUTRITION_KEYWORDS / nutrient-concept flags miss, mostly supplement tables (guideline:
# "supplement tables of vitamins and minerals per daily dose, often with % NRV"). Measured on train.csv: recall of
# (keywords or >= 4 nutrient concepts) 0.720 -> 0.827 at precision 0.976 -> 0.959. Applied to the cached
# ``ocr_full_text`` at prompt time, so the cached OCR columns stay untouched and cache == runtime.
NUTRITION_EXTRA_KEYWORDS = re.compile(
    r"\bnrv\b|\bvnr\b|%\s*(?:nrv|ar|ri|rm|vnr|dv|vd|ajr|vr)\b|\b(?:nrv|ar|ri|vnr|dv|ajr)\s*\**\s*%|des\s*ar\b|"
    r"n[aä]hrstoffbezugswert|nutrient\s*reference|apports?\s*de\s*r[ée]f[ée]rence|valori\s*nutritivi\s*di\s*riferimento|"
    r"referenzmenge|supplement\s*facts|nutrition\s*facts|nutrition\s*information|informaci[oó]n\s*nutricional|"
    r"voedingswaarde|valor\s*nutricional|warto[sś][cć]\s*od[zż]ywcza|ableau\s*nutritionn|nutritionnelle?s?\b|nutrizional",
    re.IGNORECASE,
)
_PER_DOSE = re.compile(
    r"(?:pro|je|per|par|pour)\s*(?:tagesdosis|tagesportion|kapsel|tablette|portion|serving|dose|capsule|comprim[ée]|"
    r"gummi|stick|beutel|messl[oö]ffel)",
    re.IGNORECASE,
)
_PER_100 = re.compile(r"(?:pro|per|par|pour)\s*100\s*(?:g|ml)\b|100\s*g\s*(?:enthalten|contain)", re.IGNORECASE)
_ENERGY_VALUE = re.compile(r"\d\s*kcal|\d\s*kj\b|kj\s*/\s*\d|kcal\s*/", re.IGNORECASE)
_DOSE_VALUE = re.compile(r"\d\s*(?:mg|µg|μg|mcg|ug)\b", re.IGNORECASE)
_PERCENT_VALUE = re.compile(r"\d\s*%")
_MICRONUTRIENT = re.compile(
    r"vitamin|niacin|biotin|fols[aä]ure|folic|folique|pantothen|magnesium|zink|zinc|calcium|kalzium|eisen|\biron\b|"
    r"\bfer\b|selen|\bjod|iodine|iode|kalium|potassium|kupfer|copper|cuivre|mangan|chrom|thiamin|riboflavin|omega",
    re.IGNORECASE,
)

# Rare overlay classes (keep/drop measured on train.csv, execution_summary_phase_d.md). Seals are mostly graphics,
# so the certification words only catch test winners and awards; "spec" counts technical measurements (no food
# units, which belong to nutrition tables) and dimensions like 30 x 40.
CERT_KEYWORDS = re.compile(
    r"testsieger|award|winner|gewinner|warentest|[öo]ko-?test|sehr\s*gut|\bpefc\b|oeko-?tex|[öo]ko-?tex|t[üu]v|"
    r"blauer\s*engel|k-?tipp|\bsaldo\b|red\s*dot|reddot|if\s*design|energy\s*star|ecolabel|\bgots\b|dermatest|"
    r"bio-?siegel|ce\s*gepr[üu]ft|gs\s*gepr[üu]ft",
    re.IGNORECASE,
)
PROMO_KEYWORDS = re.compile(
    r"\b(?:new|neu|nouveau|nuovo|sale|aktion|rabatt|gratis|kostenlos|free|bonus|bestseller|top-?seller|limited|"
    r"angebot|garantie|warranty|sparen)\b|%\s*off\b",
    re.IGNORECASE,
)
SPEC_MEASURE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:mm|cm|m|kg|mah|wh|w|kw|v|hz|khz|mhz|ghz|db|lm|bar|°c|inch|zoll|gb|tb|mbps|rpm|u/min|nm)"
    r"(?![a-z])|\d+(?:[.,]\d+)?\s*[x×]\s*\d+|\bip\s*[0-9x]\d\b",
    re.IGNORECASE,
)
SPEC_MIN_COUNT = 2
PROMPT_TEXT_SIGNALS = ["nutrition_kw", "cert_kw", "spec_count"]  # numeric columns of ocr_text_signals in the probe


def nutrition_extra(text: str) -> bool:
    """A nutrition / supplement table the cached keyword flag misses (see NUTRITION_EXTRA_KEYWORDS)."""
    if NUTRITION_EXTRA_KEYWORDS.search(text):
        return True
    dose = bool(_DOSE_VALUE.search(text))
    if dose and _PER_DOSE.search(text):
        return True
    if _PER_100.search(text) and _ENERGY_VALUE.search(text):
        return True
    micronutrients = {match.group(0).casefold()[:5] for match in _MICRONUTRIENT.finditer(text)}
    return len(micronutrients) >= 2 and dose and bool(_PERCENT_VALUE.search(text))


def ocr_text_signals(features: Mapping) -> dict:
    """Keyword signals from the cached ``ocr_full_text`` (prompt time, no OCR rerun): ``nutrition_kw`` (cached
    NUTRITION_KEYWORDS flag or ``nutrition_extra``), ``cert_kw``, ``promo_kw``, ``spec_count`` / ``spec_kw``."""
    text = str(features.get("ocr_full_text", "") or "") if features.get("ocr_done", False) else ""
    spec_count = len(SPEC_MEASURE.findall(text))
    return {
        "nutrition_kw": bool(features.get("ocr_has_nutrition_kw", False)) or nutrition_extra(text),
        "cert_kw": bool(CERT_KEYWORDS.search(text)),
        "promo_kw": bool(PROMO_KEYWORDS.search(text)),
        "spec_count": spec_count,
        "spec_kw": spec_count >= SPEC_MIN_COUNT,
    }


EMPTY_OCR = {
    "ocr_done": False,
    "ocr_text": "",
    "ocr_full_text": "",
    "ocr_box_count": 0,
    "ocr_area_frac": 0.0,
    "ocr_mean_score": 0.0,
    "ocr_has_nutrition_kw": False,
    "ocr_nutrient_concepts": 0,
}


def extract_features(
    path: str | Path,
    with_ocr: bool = True,
    engine=None,
    return_ocr_input: bool = False,
    decoded=None,
    ocr_max_side: int = OCR_MAX_SIDE,
):
    """All features of one image, timed. Never raises: an unreadable image gets neutral features.

    ``return_ocr_input`` (with ``with_ocr=False``): also return the image OCR would read (``ocr_input``), so OCR can
    run later in another process (``predict.py --ocr-gpu``) with exactly the features the cache has.
    ``decoded``: the caller's own ``load_rgb(path, draft_side=OCR_MAX_SIDE)`` result, or the exception it raised
    (``predict.py`` decodes each file once for features, pixels and aux images).
    ``ocr_max_side``: the OCR input's long side; the decode (and so every CV stat) does not depend on it.
    """
    started = time.perf_counter()
    rgb = None
    try:
        if isinstance(decoded, BaseException):
            raise decoded
        # one fixed decode resolution, so CV stats are identical with and without OCR (cache == runtime)
        rgb, info = decoded if decoded is not None else load_rgb(path, draft_side=OCR_MAX_SIDE)
        features = cv_stats(rgb, info)
        cv_done = time.perf_counter()
        features.update(ocr_stats(rgb, engine, ocr_max_side) if with_ocr else EMPTY_OCR)
        features["error"] = ""
    except Exception as error:  # noqa: BLE001 - one bad image must never stop a batch job
        features = neutral_features()
        features["error"] = f"{type(error).__name__}: {error}"
        cv_done = time.perf_counter()
        rgb = None
    done = time.perf_counter()
    features["cv_ms"] = 1000 * (cv_done - started)
    features["ocr_ms"] = 1000 * (done - cv_done)
    if return_ocr_input:
        return features, (ocr_input(rgb, ocr_max_side) if rgb is not None else None)
    return features


def neutral_features() -> dict:
    features = {
        "orig_w": 0,
        "orig_h": 0,
        "aspect_ratio": 1.0,
        "had_alpha": False,
        "alpha_transparent_frac": 0.0,
        "border_luma_median": 255.0,
        "border_luma_p25": 255.0,
        "border_white_frac_250": 1.0,
        "border_rgb_std": 0.0,
        "border_unique_color_bucket_ratio": 0.0,
        "edge_touch_top": 0.0,
        "edge_touch_bottom": 0.0,
        "edge_touch_left": 0.0,
        "edge_touch_right": 0.0,
        "energy_bar_score": 0.0,
        "fg_component_count": 0,
        "fg_area_frac": 0.0,
    }
    features.update(EMPTY_OCR)
    return features


# --------------------------------------------------------------------------------------------------------------
# Optional orientation signal (Orient Anything or any model with the same outputs), merged in by --merge-orient
# --------------------------------------------------------------------------------------------------------------

# Degrees. azimuth in [0, 360) (the object's rotation about the vertical axis as seen by the camera), polar in
# [-90, 90] (camera elevation), rotation = in-plane roll, conf in [0, 1] (e.g. front-facing confidence / has_front).
ORIENT_COLUMNS = ["orient_azimuth", "orient_polar", "orient_rotation", "orient_conf"]
# Optional precomputed outputs of the same model on the mirrored image (preferred over the math when present).
ORIENT_MIRROR_COLUMNS = [f"{column}_mirror" for column in ORIENT_COLUMNS]
ORIENT_MIN_CONF = 0.0  # below this conf the hint is left out; 0 = always shown (the confidence is in the line)


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def has_orient(features: Mapping | None) -> bool:
    """True when ``features`` carries a usable (finite) orientation azimuth."""
    return features is not None and _finite(features.get("orient_azimuth"))


def format_orient_line(features: Mapping | None, min_conf: float = ORIENT_MIN_CONF) -> str | None:
    """``Orientation hint: azimuth 315 deg, polar 12 deg, conf 0.87``, or None without a finite azimuth.

    None means "no line at all", so prompts of images (and models) without orientation values are unchanged.
    """
    if not has_orient(features):
        return None
    conf = features.get("orient_conf")
    if _finite(conf) and float(conf) < min_conf:
        return None
    parts = [f"azimuth {int(round(float(features['orient_azimuth']))) % 360} deg"]
    if _finite(features.get("orient_polar")):
        parts.append(f"polar {int(round(float(features['orient_polar'])))} deg")
    if _finite(conf):
        parts.append(f"conf {float(conf):.2f}")
    return "Orientation hint: " + ", ".join(parts)


def mirror_orient(features: Mapping) -> dict:
    """The ``orient_*`` values of the horizontally mirrored image ({} when the features have none).

    Precomputed ``orient_*_mirror`` values win when ``orient_azimuth_mirror`` is finite. Otherwise: azimuth ->
    (-azimuth) mod 360, rotation -> -rotation, polar and conf unchanged. A horizontal flip maps a front that points
    left to one that points right (the guideline's left/right classes swap), which is a sign change of the azimuth
    about the camera axis. The original values move to the ``*_mirror`` columns, so mirroring twice restores them.
    The unmirrored azimuth is never kept on a mirrored image: it would teach left as right.
    """
    if not any(column in features for column in ORIENT_COLUMNS + ORIENT_MIRROR_COLUMNS):
        return {}
    nan = float("nan")
    original = {column: features.get(column, nan) for column in ORIENT_COLUMNS}

    def value(column: str) -> float:
        return float(original[column]) if _finite(original[column]) else nan

    if _finite(features.get("orient_azimuth_mirror")):
        mirrored = {column: features.get(f"{column}_mirror", nan) for column in ORIENT_COLUMNS}
        for column in ("orient_polar", "orient_conf"):  # a missing precomputed value falls back to the math
            if not _finite(mirrored[column]):
                mirrored[column] = value(column)
        if not _finite(mirrored["orient_rotation"]):
            mirrored["orient_rotation"] = -value("orient_rotation")
    else:
        azimuth = value("orient_azimuth")
        mirrored = {
            "orient_azimuth": (-azimuth) % 360.0 if math.isfinite(azimuth) else nan,
            "orient_polar": value("orient_polar"),
            "orient_rotation": -value("orient_rotation"),
            "orient_conf": value("orient_conf"),
        }
    mirrored.update({f"{column}_mirror": original[column] for column in ORIENT_COLUMNS})
    return mirrored


def mirror_features(features: Mapping) -> dict:
    """Features of the horizontally mirrored image: left/right edges swap, mirrored text is not OCR'd, and any
    orientation values are mirrored too (``mirror_orient``)."""
    mirrored = dict(features)
    mirrored["edge_touch_left"], mirrored["edge_touch_right"] = features["edge_touch_right"], features["edge_touch_left"]
    mirrored.update(EMPTY_OCR)
    mirrored.update(mirror_orient(features))
    return mirrored


# --------------------------------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------------------------------


def _metadata_value(row: Mapping, field: str) -> str:
    value = row.get(field, "")
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return clean_text(str(value))


def format_cv_line(features: Mapping) -> str:
    return (
        f"Image facts: {int(features['orig_w'])}x{int(features['orig_h'])} px, aspect {features['aspect_ratio']:.2f}, "
        f"transparent {100 * features['alpha_transparent_frac']:.0f}%, "
        f"border white {100 * features['border_white_frac_250']:.0f}% "
        f"(brightness {features['border_luma_median']:.0f}, p25 {features['border_luma_p25']:.0f}, "
        f"spread {features['border_rgb_std']:.0f}, colours {100 * features['border_unique_color_bucket_ratio']:.0f}%), "
        f"edge contact top {features['edge_touch_top']:.2f} bottom {features['edge_touch_bottom']:.2f} "
        f"left {features['edge_touch_left']:.2f} right {features['edge_touch_right']:.2f}, "
        f"energy-label colour bars {int(features['energy_bar_score'])}/5, "
        f"objects {int(features['fg_component_count'])} ({100 * features['fg_area_frac']:.0f}% non-white)"
    )


_HAS_LETTER = re.compile(r"[^\W\d_]")


def _normalized(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).casefold()


def smart_ocr_snippet(features: Mapping, brand: str = "", max_chars: int = OCR_PROMPT_CHARS) -> str:
    """The OCR text for the prompt: words that carry language and overlay signal first, brand and number noise last.

    Built from the cached features (no OCR rerun): the largest boxes (``ocr_text``, split on `` | ``), then runs of
    words from ``ocr_full_text`` that the boxes did not already contain. Segments equal to the brand (ignoring case,
    spaces and punctuation; OCR often drops spaces) are removed, so a logo does not crowd out descriptive Dutch,
    Italian or French words, seals or promotional claims; segments without any letter go last. Whole segments are
    kept while they fit in ``max_chars``.
    """
    brand_key = _normalized(brand) if brand else ""

    def is_brand(segment: str) -> bool:
        return bool(brand_key) and _normalized(segment) == brand_key

    segments = [segment.strip() for segment in str(features.get("ocr_text", "") or "").split(" | ") if segment.strip()]
    covered = {word.casefold() for segment in segments for word in segment.split()}
    run: list[str] = []
    for word in str(features.get("ocr_full_text", "") or "").split():
        if word.casefold() in covered or is_brand(word):
            if run:
                segments.append(" ".join(run))
                run = []
            continue
        covered.add(word.casefold())
        run.append(word)
    if run:
        segments.append(" ".join(run))

    seen, words_first, noise_last = set(), [], []
    for segment in segments:
        key = segment.casefold()
        if key in seen or is_brand(segment):
            continue
        seen.add(key)
        (words_first if _HAS_LETTER.search(segment) else noise_last).append(segment)
    kept, length = [], 0
    for segment in words_first + noise_last:
        cost = len(segment) + (3 if kept else 0)
        if length + cost > max_chars:
            if not kept:  # one huge segment: cut it rather than show nothing
                kept.append(segment[:max_chars])
            continue
        kept.append(segment)
        length += cost
    return " | ".join(kept)


# ocr_text_signals flags that passed the keep/drop gate (train.csv precision/AUC + 5-fold probe), with prompt words
PROMPT_FLAGS = (("cert_kw", "certification words"), ("spec_kw", "technical measurements"))


def format_language_hint(hint: Mapping) -> str:
    """``language hint Dutch 0.94``, ``language hint German 0.62 or English`` or ``language hint none``."""
    if hint["lang_hint"] == "none":
        return "language hint none"
    runner_up = f" or {hint['lang_top2']}" if hint["lang_top2"] else ""
    return f"language hint {hint['lang_hint']} {hint['lang_conf']:.2f}{runner_up}"


def format_ocr_line(features: Mapping, brand: str = "") -> str:
    """OCR facts, prompt-time signals (expanded nutrition flag, language hint, kept keyword flags) and the snippet.

    ``brand`` filters brand words out of the language hint and the snippet; ``format_user_prompt`` passes an empty
    brand when the brand field is dropped, so a dropped brand never influences either.
    """
    if not features.get("ocr_done", False):
        return "OCR: not available"
    if not features["ocr_box_count"]:
        return "OCR: no text found"
    signals = ocr_text_signals(features)
    nutrition = "yes" if signals["nutrition_kw"] else "no"
    flags = [label for key, label in PROMPT_FLAGS if signals[key]]
    return (
        f"OCR: {int(features['ocr_box_count'])} text boxes, {100 * features['ocr_area_frac']:.0f}% text area, "
        f"nutrition table keywords {nutrition}, nutrient terms {int(features['ocr_nutrient_concepts'])}, "
        f"{format_language_hint(ocr_language_hint(features, brand))}"
        + (f", signals {', '.join(flags)}" if flags else "")
        + f": \"{smart_ocr_snippet(features, brand)}\""
    )


def format_user_prompt(
    row: Mapping,
    features: Mapping | None = None,
    include_cv: bool = True,
    include_ocr: bool = True,
    drop_metadata: bool | Collection[str] = False,
    include_orient: bool | None = None,
) -> str:
    """Product context plus the optional CV, orientation and OCR lines. Deterministic for a given input.

    ``drop_metadata`` is ``True`` (drop all catalog fields), ``False`` or a collection of field names to drop. A
    dropped or empty field is left out entirely, as production metadata can be missing.

    ``include_orient``: ``None`` (auto) adds the orientation hint next to the CV line when ``include_cv`` and the
    features carry a finite ``orient_azimuth``; ``True`` adds it whenever the values exist; ``False`` never.
    train.py stores the resolved choice in ``jev_config.json`` and predict.py passes it back explicitly, so a
    checkpoint never sees a line it was not trained with. Without ``orient_*`` values the prompt is unchanged.
    """
    if drop_metadata is True:
        dropped = {"product_title", "brand", "product_type", "category", "subcategory"}
    elif drop_metadata:
        dropped = set(drop_metadata)
    else:
        dropped = set()

    def value(field: str) -> str:
        return "" if field in dropped else _metadata_value(row, field)

    lines = []
    for label, field in (("Product", "product_title"), ("Brand", "brand"), ("Product type", "product_type")):
        if value(field):
            lines.append(f"{label}: {value(field)}")
    category = " / ".join(part for part in (value("category"), value("subcategory")) if part)
    if category:
        lines.append(f"Category: {category}")
    if not lines:
        lines.append("Product: unknown")
    if features is not None and include_cv:
        lines.append(format_cv_line(features))
    orient_line = format_orient_line(features) if (include_cv if include_orient is None else include_orient) else None
    if orient_line:
        lines.append(orient_line)
    if features is not None and include_ocr:
        lines.append(format_ocr_line(features, brand=value("brand")))  # a dropped brand never reaches the OCR filter
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# Batch extraction
# --------------------------------------------------------------------------------------------------------------


def _worker_init(with_ocr: bool) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if with_ocr:
        get_ocr_engine(threads=1)


def _extract_job(job: tuple[str, str, bool, int]) -> dict:
    image_id, path, with_ocr, ocr_max_side = job
    features = extract_features(path, with_ocr=with_ocr, ocr_max_side=ocr_max_side)
    features["image_id"] = image_id
    return features


def extract_frame(
    rows: pd.DataFrame, with_ocr: bool = True, workers: int = 8, progress: bool = True, ocr_max_side: int = OCR_MAX_SIDE
) -> pd.DataFrame:
    jobs = [(image_id, path, with_ocr, ocr_max_side) for image_id, path in zip(rows["image_id"], rows["image_file"])]
    records = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(with_ocr,)) as pool:
        for index, record in enumerate(pool.map(_extract_job, jobs, chunksize=8), start=1):
            records.append(record)
            if progress and (index % 1000 == 0 or index == len(jobs)):
                elapsed = time.time() - started
                print(f"  {index}/{len(jobs)} images, {index / elapsed:.1f} img/s", flush=True)
    frame = pd.DataFrame.from_records(records)
    return frame[["image_id", *FEATURE_COLUMNS, "error", "cv_ms", "ocr_ms"]]


CV_COLUMNS = FEATURE_COLUMNS[: FEATURE_COLUMNS.index("ocr_done")]


def update_cv_columns(part: str, workers: int = 8, rows: pd.DataFrame | None = None, path: Path | None = None) -> pd.DataFrame:
    """Recompute only the CV stats of a cached part (no OCR, ~20 s) and merge them into its parquet.

    The OCR columns, ``error``, ``cv_ms`` and ``ocr_ms`` stay exactly as cached. Every CV column the cache already
    has must come out bit-identical (else nothing is written), so only the new CV columns change; a copy of the
    previous file is kept as ``features_<part>.pre_cv_update.parquet``.
    """
    from .paths import read_part

    path = path or features_path(part)
    cached = pd.read_parquet(path)
    rows = (read_part(part) if rows is None else rows).set_index("image_id").loc[cached["image_id"]].reset_index()
    fresh = extract_frame(rows, with_ocr=False, workers=workers).set_index("image_id").loc[cached["image_id"]]
    for column in CV_COLUMNS:
        if column in cached and not np.array_equal(cached[column].to_numpy(), fresh[column].to_numpy()):
            raise RuntimeError(f"{part}: recomputed {column} differs from the cache; not writing {path}")
    added = [column for column in CV_COLUMNS if column not in cached]
    merged = cached.copy()
    for column in CV_COLUMNS:
        merged[column] = fresh[column].to_numpy()
    optional = [column for column in ORIENT_COLUMNS + ORIENT_MIRROR_COLUMNS if column in cached]  # merged orient
    merged = merged[["image_id", *FEATURE_COLUMNS, "error", "cv_ms", "ocr_ms", *optional]]
    backup = path.with_name(f"features_{part}.pre_cv_update.parquet")
    if not backup.exists():
        shutil.copy2(path, backup)
    merged.to_parquet(path, index=False)
    print(f"{part}: {len(merged)} rows; CV columns added {added}, existing CV columns bit-identical; written {path}")
    return merged


def features_path(part: str) -> Path:
    from .paths import work_dir

    return work_dir() / f"features_{part}.parquet"


def load_features(part: str) -> pd.DataFrame:
    """Cached features of a part, indexed by image_id."""
    return pd.read_parquet(features_path(part)).set_index("image_id")


# --------------------------------------------------------------------------------------------------------------
# Merging orientation values (Orient Anything) into the features cache, with a sign-convention check
# --------------------------------------------------------------------------------------------------------------


def read_orient_parquet(paths: str | Path | Collection[str | Path]) -> pd.DataFrame:
    """``image_id`` + the known ``orient_*`` columns of one or more parquets, validated.

    ``orient_azimuth`` is required (any degree convention, normalised to [0, 360)); polar must lie in [-90, 90]
    and conf in [0, 1]. Unknown columns are ignored with a note; duplicate image_ids are an error.
    """
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    frame = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    if "image_id" not in frame or "orient_azimuth" not in frame:
        raise ValueError(f"{paths}: an orient parquet needs the columns image_id and orient_azimuth (got {list(frame.columns)})")
    duplicated = frame["image_id"][frame["image_id"].duplicated()]
    if len(duplicated):
        raise ValueError(f"{len(duplicated)} duplicated image_ids in {paths} (e.g. {duplicated.head(3).tolist()})")
    known = [column for column in ORIENT_COLUMNS + ORIENT_MIRROR_COLUMNS if column in frame]
    ignored = [column for column in frame.columns if column != "image_id" and column not in known]
    if ignored:
        print(f"orient: ignoring unknown columns {ignored}")
    out = frame[["image_id", *known]].copy()
    out["image_id"] = out["image_id"].astype(str)
    out[known] = out[known].astype(float)
    for column in ("orient_azimuth", "orient_azimuth_mirror"):
        if column in out:
            out[column] = out[column] % 360.0  # -180..180 conventions become 0..360; NaN stays NaN
    for column, low, high in (("orient_polar", -90.0, 90.0), ("orient_conf", 0.0, 1.0)):
        for name in (column, f"{column}_mirror"):
            if name in out:
                bad = out[name].notna() & ~out[name].between(low, high)
                if bad.any():
                    raise ValueError(f"{int(bad.sum())} values of {name} outside [{low}, {high}] (e.g. {out.loc[bad, name].head(3).tolist()})")
    return out


def merge_orient_features(part: str, orient: pd.DataFrame, path: Path | None = None, write: bool = True) -> pd.DataFrame:
    """``features_<part>.parquet`` with the ``orient_*`` columns of ``orient`` (left join on image_id).

    Every other column stays exactly as cached (checked); earlier ``orient_*`` columns are replaced; images without
    an orientation get NaN, which formats as "no line". With ``write`` the result replaces the parquet and the first
    pre-orient version is kept as ``features_<part>.pre_orient.parquet``.
    """
    path = path or features_path(part)
    cached = pd.read_parquet(path)
    base = cached.drop(columns=[column for column in ORIENT_COLUMNS + ORIENT_MIRROR_COLUMNS if column in cached])
    merged = base.merge(orient, on="image_id", how="left", validate="one_to_one")
    if not merged["image_id"].equals(base["image_id"]):
        raise RuntimeError(f"{part}: the merge reordered or changed the rows; not writing {path}")
    for column in base.columns:
        if not merged[column].equals(base[column]):
            raise RuntimeError(f"{part}: column {column} changed in the merge; not writing {path}")
    covered = int(merged["orient_azimuth"].notna().sum())
    unmatched = int((~orient["image_id"].isin(base["image_id"])).sum())
    print(f"{part}: {covered} of {len(merged)} images have an orientation ({unmatched} orient rows belong to other parts)")
    if write and not covered:
        print(f"{part}: no orientation for any image: {path} left unchanged")
    elif write:
        backup = path.with_name(f"features_{part}.pre_orient.parquet")
        if not backup.exists():
            shutil.copy2(path, backup)
        merged.to_parquet(path, index=False)
        print(f"{part}: written {path} (backup {backup.name})")
    return merged


# Expected azimuth of each perspective class, in units of the sign s of the model's convention (left_side = s * 90).
# The guideline's clock positions: the front points to 6 (head on), 7-8 (front_angle_left), 9 (left_side), 10-11
# (back_angle_right), 12 (back_head_on), and the mirror images on the other side.
ORIENT_EXPECTED_AZIMUTH = {
    "front_head_on": 0, "front_angle_left": 45, "left_side": 90, "back_angle_right": 135, "back_head_on": 180,
    "back_angle_left": -135, "right_side": -90, "front_angle_right": -45,
}
ORIENT_MIRROR_PAIRS = (("front_angle_left", "front_angle_right"), ("left_side", "right_side"), ("back_angle_right", "back_angle_left"))
ORIENT_PROBE_FEATURES = ["orient_az_sin", "orient_az_cos", "orient_polar", "orient_rotation", "orient_conf"]


def _circular_mean(degrees: np.ndarray) -> tuple[float, float]:
    """Mean direction in (-180, 180] and resultant length R (1 = all equal, ~0 = uniform)."""
    radians = np.deg2rad(np.asarray(degrees, dtype=np.float64))
    if not len(radians):
        return float("nan"), float("nan")
    sin, cos = np.sin(radians).mean(), np.cos(radians).mean()
    return float(np.rad2deg(np.arctan2(sin, cos))), float(np.hypot(sin, cos))


def _angle_gap(a: float, b: float) -> float:
    """Absolute circular difference in degrees, in [0, 180]."""
    return float(abs((a - b + 180.0) % 360.0 - 180.0))


def orient_probe_frame(joined: pd.DataFrame) -> pd.DataFrame:
    """``joined`` plus the orient probe columns (sin/cos of the azimuth; NaN where no orientation exists)."""
    out = joined.copy()
    azimuth = np.deg2rad(out["orient_azimuth"].astype(float)) if "orient_azimuth" in out else np.full(len(out), np.nan)
    out["orient_az_sin"], out["orient_az_cos"] = np.sin(azimuth), np.cos(azimuth)
    for column in ("orient_polar", "orient_rotation", "orient_conf"):
        if column not in out:
            out[column] = np.nan
    return out


def orient_sanity_report(joined: pd.DataFrame, probe: bool = True, max_gap: float = 30.0) -> str:
    """Per perspective class (human, relevant train cells): circular mean azimuth, spread, median polar and conf;
    the mirror-sign check; the agreement of precomputed mirror values with the math; the perspective probe delta.

    The mirror check: under the negation that ``mirror_orient`` applies, each left class must land on its right
    class (``mean(left) ~ -mean(right)``) and head-on classes must sit on the axis (0 or 180). If not, the model's
    azimuth is not the convention ``mirror_orient`` assumes: fix the sign (or the mirror rule) before training.
    """
    from .eval_utils import scored_mask

    cells = joined[scored_mask(joined, "perspective").to_numpy() & joined["orient_azimuth"].notna().to_numpy()]
    lines = [
        "## Orientation signal vs perspective labels (train.csv, human relevant cells)",
        "",
        f"{len(cells)} scored perspective cells have an orientation "
        f"(of {int(scored_mask(joined, 'perspective').sum())}; {int(joined['orient_azimuth'].notna().sum())} train images in total).",
        "",
        "| class | n | mean azimuth | R | expected | gap | median polar | median conf |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    means = {}
    for name, group in cells.groupby("perspective"):
        means[name] = _circular_mean(group["orient_azimuth"].to_numpy())
    left = means.get("left_side", (float("nan"),))[0]
    sign = 1.0 if not math.isfinite(left) or left >= 0 else -1.0  # the convention, read off left_side
    gaps = {}
    order = [*ORIENT_EXPECTED_AZIMUTH, "top_down", "bottom_up"]
    for name in [n for n in order if n in means] + sorted(n for n in means if n not in order):
        group = cells[cells["perspective"] == name]
        mean, length = means[name]
        expected = ORIENT_EXPECTED_AZIMUTH.get(name)
        expected_text, gap_text = "", ""
        if expected is not None and math.isfinite(mean):
            target = sign * expected + 0.0  # no "-0"
            gaps[name] = _angle_gap(mean, target)
            expected_text, gap_text = f"{target:+.0f}", f"{gaps[name]:.0f}"
        polar = group["orient_polar"].median() if "orient_polar" in group else float("nan")
        conf = group["orient_conf"].median() if "orient_conf" in group else float("nan")
        lines.append(f"| {name} | {len(group)} | {mean:+.0f} | {length:.2f} | {expected_text} | {gap_text} | {polar:+.0f} | {conf:.2f} |")

    checks = []
    for a, b in ORIENT_MIRROR_PAIRS:
        if a in means and b in means and math.isfinite(means[a][0]) and math.isfinite(means[b][0]):
            gap = _angle_gap(-means[a][0], means[b][0])
            checks.append((f"mirror({a}) -> {b}", gap))
    for name in ("front_head_on", "back_head_on"):
        if name in means and math.isfinite(means[name][0]):
            checks.append((f"{name} on the mirror axis (0/180)", min(_angle_gap(means[name][0], 0.0), _angle_gap(means[name][0], 180.0))))
    lines += ["", f"Convention read off left_side: left = {'+' if sign > 0 else '-'}90 deg.", "", "| mirror check | gap (deg) | ok |", "| --- | --- | --- |"]
    for label, gap in checks:
        lines.append(f"| {label} | {gap:.0f} | {'yes' if gap <= max_gap else 'NO'} |")
    consistent = bool(checks) and all(gap <= max_gap for _, gap in checks)
    lines.append("")
    lines.append(
        f"**Mirror rule azimuth -> -azimuth: {'consistent' if consistent else 'NOT consistent (check the convention before training)'}** "
        f"(criterion: every gap <= {max_gap:.0f} deg)."
    )
    if "orient_azimuth_mirror" in joined:
        both = joined[joined["orient_azimuth"].notna() & joined["orient_azimuth_mirror"].notna()]
        if "orient_conf" in both:
            both = both[both["orient_conf"].fillna(0) >= 0.5]
        if len(both):
            gaps_m = np.abs((-both["orient_azimuth"] - both["orient_azimuth_mirror"] + 180.0) % 360.0 - 180.0)
            lines.append(
                f"Precomputed mirror values vs -azimuth ({len(both)} images, conf >= 0.5): median gap {gaps_m.median():.0f} deg, "
                f"{100 * (gaps_m <= max_gap).mean():.0f}% within {max_gap:.0f} deg."
            )
    if probe:
        frame = orient_probe_frame(joined)
        base = [column for column in NUMERIC_FEATURES_V1 + NEW_CV_COLUMNS if column in frame]
        before = cheap_signal_probe_scores(frame, base, dimensions=["perspective"])["perspective"]
        after = cheap_signal_probe_scores(frame, base + ORIENT_PROBE_FEATURES, dimensions=["perspective"])["perspective"]
        lines.append(
            f"\nCheap-signal probe, perspective (5 product folds, out of fold): CV/OCR numbers {before:.3f} -> "
            f"+ orientation {after:.3f} ({after - before:+.3f})."
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------
# Diagnostics: how much signal do the cheap features carry?
# --------------------------------------------------------------------------------------------------------------


def diagnose(train: pd.DataFrame, features: pd.DataFrame) -> str:
    from sklearn.metrics import roc_auc_score

    joined = train.join(features, on="image_id", how="inner")
    out = ["# Feature diagnostics on train.csv (human, relevant cells only)\n"]

    def scored(dimension: str) -> pd.DataFrame:
        return joined[(joined[f"{dimension}_source"] == "human") & (joined[f"{dimension}_relevant"] == "true")]

    background = scored("background")
    out.append(f"## background ({len(background)} cells)\n")
    out.append("| class | n | border_white_frac_250 mean | median | border_rgb_std mean | colour buckets mean |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for name, group in background.groupby("background"):
        out.append(
            f"| {name} | {len(group)} | {group.border_white_frac_250.mean():.3f} | "
            f"{group.border_white_frac_250.median():.3f} | {group.border_rgb_std.mean():.1f} | "
            f"{group.border_unique_color_bucket_ratio.mean():.3f} |"
        )
    is_white = background.background == "white"
    auc_white = roc_auc_score(is_white, background.border_white_frac_250)
    non_white = background[~is_white]
    auc_scene = roc_auc_score(non_white.background == "scene_lifestyle", non_white.border_rgb_std)
    out.append(
        f"\nAUC(border_white_frac_250 -> white) = {auc_white:.3f}; "
        f"AUC(border_rgb_std -> scene_lifestyle | not white) = {auc_scene:.3f}\n"
    )

    text = scored("text_classification")
    text = text[text.ocr_done]
    is_nutrition = text.text_classification == "nutritional_info"
    flag = text.ocr_has_nutrition_kw.astype(bool)
    concepts4 = text.ocr_nutrient_concepts >= 4
    out.append(f"## text_classification / nutritional_info ({len(text)} cells with OCR)\n")
    for label, signal in (("ocr_has_nutrition_kw", flag), ("ocr_nutrient_concepts >= 4", concepts4), ("either", flag | concepts4)):
        hits = (signal & is_nutrition).sum()
        precision = hits / max(1, signal.sum())
        recall = hits / max(1, is_nutrition.sum())
        out.append(f"- {label}: precision {precision:.3f}, recall {recall:.3f} (fires on {signal.sum()} images, {is_nutrition.sum()} positives)")
    has_overlay = text.text_classification != "none"
    out.append(
        f"- AUC(ocr_area_frac -> any overlay) = {roc_auc_score(has_overlay, text.ocr_area_frac):.3f}; "
        f"AUC(ocr_box_count -> any overlay) = {roc_auc_score(has_overlay, text.ocr_box_count):.3f}\n"
    )

    language = scored("text_language")
    language = language[language.ocr_done]
    out.append(f"## text_language OCR coverage ({len(language)} human relevant cells)\n")
    out.append("| class | n | OCR found text | mean boxes | mean text chars |")
    out.append("| --- | --- | --- | --- | --- |")
    for name, group in language.groupby("text_language"):
        found = (group.ocr_box_count > 0).mean()
        out.append(
            f"| {name} | {len(group)} | {100 * found:.0f}% | {group.ocr_box_count.mean():.1f} | "
            f"{group.ocr_text.str.len().mean():.0f} |"
        )
    language_has_text = language.text_language != "none"
    out.append(
        f"\nAUC(ocr_box_count -> language != none) = {roc_auc_score(language_has_text, language.ocr_box_count):.3f}\n"
    )

    subject = scored("subject")
    out.append("## subject / detail_closeup edge contact\n")
    edge = subject[["edge_touch_top", "edge_touch_bottom", "edge_touch_left", "edge_touch_right"]].max(axis=1)
    white_border = subject.border_white_frac_250 >= 0.9
    is_closeup = subject.subject == "detail_closeup"
    if white_border.any():
        out.append(
            f"- on white-border images: AUC(max edge contact -> detail_closeup) = "
            f"{roc_auc_score(is_closeup[white_border], edge[white_border]):.3f}"
        )
    out.append("\n" + phase_d_diagnostics(joined))
    return "\n".join(out)


def phase_d_diagnostics(joined: pd.DataFrame) -> str:
    """The Phase D signals on train.csv (human relevant cells) and the before/after cheap-signal probe."""
    from sklearn.metrics import roc_auc_score

    from .constants import DIMENSIONS
    from .eval_utils import fast_macro_f1

    joined = with_derived_signals(joined)

    def scored(dimension: str) -> pd.DataFrame:
        return joined[(joined[f"{dimension}_source"] == "human") & (joined[f"{dimension}_relevant"] == "true")]

    out = ["## Phase D: language hint (lingua, open weights, offline) on the OCR text\n"]
    language = scored("text_language")
    hint = language[[f"lang_{name}" for name in LANG_HINT_CLASSES]].to_numpy().argmax(axis=1)
    truth = language["text_language"].map(LANG_HINT_CLASSES.index).to_numpy()
    out.append(f"Standalone macro F1 of `lang_hint` vs the {len(language)} human labels: **{fast_macro_f1(truth, hint, 7):.3f}**\n")
    out.append("| class | n | hint fires | precision | recall | F1 |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for index, name in enumerate(LANG_HINT_CLASSES):
        hits = int(((hint == index) & (truth == index)).sum())
        precision, recall = hits / max(1, (hint == index).sum()), hits / max(1, (truth == index).sum())
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        out.append(f"| {name} | {(truth == index).sum()} | {(hint == index).sum()} | {precision:.3f} | {recall:.3f} | {f1:.3f} |")

    text = scored("text_classification")
    text = text[text["ocr_done"]]

    def flag_row(name: str, signal: pd.Series, target: str, score: pd.Series | None = None) -> str:
        positive = (text["text_classification"] == target).to_numpy()
        signal = signal.to_numpy().astype(bool)
        hits = int((signal & positive).sum())
        auc = roc_auc_score(positive, (score if score is not None else signal).astype(float))
        return (
            f"| {name} | {target} | {positive.sum()} | {signal.sum()} | {hits / max(1, signal.sum()):.3f} | "
            f"{hits / max(1, positive.sum()):.3f} | {auc:.3f} |"
        )

    old = text["ocr_has_nutrition_kw"].astype(bool) | (text["ocr_nutrient_concepts"] >= 4)
    new = text["nutrition_kw"].astype(bool) | (text["ocr_nutrient_concepts"] >= 4)
    out += [
        "\n## Phase D: OCR keyword signals (text_classification, human relevant cells with OCR)\n",
        "| signal | class | positives | fires | precision | recall | AUC |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        flag_row("cached keywords or >= 4 concepts", old, "nutritional_info"),
        flag_row("expanded keywords or >= 4 concepts", new, "nutritional_info"),
        flag_row("cert_kw", text["cert_kw"], "certification_seal"),
        flag_row("promo_kw (dropped)", text["promo_kw"], "promotional_text"),
        flag_row(f"spec_count >= {SPEC_MIN_COUNT}", text["spec_count"] >= SPEC_MIN_COUNT, "technical_specs", text["spec_count"]),
    ]
    if all(column in joined for column in NEW_CV_COLUMNS):
        subject = scored("subject")
        energy = (subject["subject"] == "energy_label").to_numpy()
        out += [
            "\n## Phase D: CV signals (subject, human relevant cells)\n",
            f"- AUC(energy_bar_score -> energy_label, n={energy.sum()}) = {roc_auc_score(energy, subject['energy_bar_score']):.3f}; "
            f"score >= 4: precision {(energy & (subject['energy_bar_score'] >= 4)).sum() / max(1, (subject['energy_bar_score'] >= 4).sum()):.3f}, "
            f"recall {(energy & (subject['energy_bar_score'] >= 4)).sum() / energy.sum():.3f}",
        ]
        white = subject[subject["border_white_frac_250"] >= 0.5]
        multi = white["subject"].isin(["multipack_trade_unit", "multiview", "delivery_scope", "product_grouping"])
        pair = multi | (white["subject"] == "full_product")
        out.append(
            f"- white-border images: AUC(fg_component_count -> multipack/multiview/delivery_scope/product_grouping vs "
            f"full_product) = {roc_auc_score(multi[pair], white.loc[pair, 'fg_component_count']):.3f}; "
            f"AUC(fg_area_frac, same pair) = {roc_auc_score(multi[pair], white.loc[pair, 'fg_area_frac']):.3f}"
        )
    before = cheap_signal_probe_scores(joined, NUMERIC_FEATURES_V1)
    columns = [column for column in NUMERIC_FEATURES if column in joined]
    after = cheap_signal_probe_scores(joined, columns)
    out += [
        "\n" + cheap_signal_probe(joined, columns),
        "\n## Before vs after (5-fold product-grouped out-of-fold macro F1)\n",
        "| dimension | before (Phase A features) | after (+ Phase D signals) | delta |",
        "| --- | --- | --- | --- |",
    ]
    for dimension in [*DIMENSIONS, "overall"]:
        out.append(f"| {dimension} | {before[dimension]:.3f} | {after[dimension]:.3f} | {after[dimension] - before[dimension]:+.3f} |")
    return "\n".join(out)


NUMERIC_FEATURES_V1 = [
    "aspect_ratio", "had_alpha", "alpha_transparent_frac", "border_luma_median", "border_luma_p25",
    "border_white_frac_250", "border_rgb_std", "border_unique_color_bucket_ratio", "edge_touch_top",
    "edge_touch_bottom", "edge_touch_left", "edge_touch_right", "ocr_box_count", "ocr_area_frac",
    "ocr_mean_score", "ocr_has_nutrition_kw", "ocr_nutrient_concepts",
]
LANG_HINT_CLASSES = ["German", "English", "French", "Italian", "Dutch", "other", "none"]
LANG_HINT_FEATURES = [f"lang_{name}" for name in LANG_HINT_CLASSES] + ["lang_conf", "lang_word_count"]
# Phase D: the prompt-time OCR text signals and the new CV columns that passed the keep/drop gate
NUMERIC_FEATURES = NUMERIC_FEATURES_V1 + LANG_HINT_FEATURES + PROMPT_TEXT_SIGNALS + NEW_CV_COLUMNS


def with_derived_signals(joined: pd.DataFrame) -> pd.DataFrame:
    """Rows joined with cached features, plus the prompt-time signals (language hint, keyword flags) as numbers.

    The brand filter of the language hint uses each row's own brand, as an unmodified training prompt does.
    """
    records = []
    for row in joined.to_dict("records"):
        hint = ocr_language_hint(row, brand=_metadata_value(row, "brand"))
        record = {f"lang_{name}": float(hint["lang_hint"] == name) for name in LANG_HINT_CLASSES}
        record.update(lang_conf=hint["lang_conf"], lang_word_count=hint["lang_word_count"])
        record.update({key: float(value) for key, value in ocr_text_signals(row).items()})
        records.append(record)
    derived = pd.DataFrame.from_records(records, index=joined.index)
    return pd.concat([joined.drop(columns=[column for column in derived if column in joined]), derived], axis=1)


def cheap_signal_probe_scores(joined: pd.DataFrame, columns: list[str] | None = None, dimensions: list[str] | None = None) -> dict[str, float]:
    """Out-of-fold macro F1 per dimension (and ``overall``) of gradient boosting on ``columns`` (5 product folds)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .constants import DIMENSIONS
    from .eval_utils import fast_macro_f1, scored_mask
    from .splits import load_splits

    folds = joined["product_id"].map(load_splits()["product_fold"]).to_numpy()
    features = joined[columns or NUMERIC_FEATURES].astype(float).to_numpy()
    scores = {}
    for dimension in dimensions or DIMENSIONS:
        mask = scored_mask(joined, dimension).to_numpy()
        labels = pd.Categorical(joined.loc[mask, dimension])
        y, X, f = labels.codes, features[mask], folds[mask]
        predicted = np.zeros_like(y)
        for fold in range(5):
            train, test = f != fold, f == fold
            model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=0)
            model.fit(X[train], y[train])
            predicted[test] = model.predict(X[test])
        scores[dimension] = fast_macro_f1(y, predicted, len(labels.categories))
    scores["overall"] = float(np.mean([scores[dimension] for dimension in dimensions or DIMENSIONS]))
    return scores


def cheap_signal_probe(joined: pd.DataFrame, columns: list[str] | None = None) -> str:
    """How far do the cheap signals go alone? Gradient boosting on the numeric CV/OCR features, 5 product folds."""
    from .constants import DIMENSIONS
    from .eval_utils import fast_macro_f1, scored_mask

    scores = cheap_signal_probe_scores(joined, columns)
    lines = [
        "## Cheap-signal probe: no image model, no text model, only the numeric CV + OCR features",
        "",
        "HistGradientBoosting (balanced class weights) per dimension, out-of-fold over the 5 product-grouped folds,",
        "scored with the leaderboard's macro F1 on human relevant cells. A floor, and a map of where Apertus must work.",
        "",
        "| dimension | cells | cheap-signal macro F1 | majority-class macro F1 |",
        "| --- | --- | --- | --- |",
    ]
    for dimension in DIMENSIONS:
        mask = scored_mask(joined, dimension).to_numpy()
        y = pd.Categorical(joined.loc[mask, dimension]).codes
        majority = fast_macro_f1(y, np.full_like(y, np.bincount(y).argmax()), int(y.max()) + 1)
        lines.append(f"| {dimension} | {mask.sum()} | {scores[dimension]:.3f} | {majority:.3f} |")
    lines.append(f"| **overall** | | **{scores['overall']:.3f}** | |")
    return "\n".join(lines)


def main() -> None:
    from .paths import read_part, work_dir

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", default=["train", "dev"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="only the first N images (no cache written)")
    parser.add_argument("--bench", action="store_true", help="print timing and sample prompts")
    parser.add_argument("--diagnose", action="store_true", help="correlate cached train features with labels")
    parser.add_argument(
        "--update-cv-only", action="store_true",
        help="recompute only the CV stats of the cached parts and merge them in (OCR columns untouched)",
    )
    parser.add_argument("--ocr-max-side", type=int, default=OCR_MAX_SIDE, help="OCR input long side (caches: keep 1280)")
    parser.add_argument(
        "--merge-orient", nargs="+", default=None, metavar="PARQUET",
        help="orient_*.parquet file(s) (image_id + orient_* columns) to merge into features_<part>.parquet for --parts",
    )
    parser.add_argument("--dry-run", action="store_true", help="with --merge-orient: report only, write nothing")
    parser.add_argument("--no-probe", action="store_true", help="with --merge-orient: skip the perspective probe")
    args = parser.parse_args()

    if args.merge_orient:
        orient = read_orient_parquet(args.merge_orient)
        for part in args.parts:
            merged = merge_orient_features(part, orient, write=not args.dry_run)
            if part == "train":
                report = orient_sanity_report(read_part("train").join(merged.set_index("image_id"), on="image_id", how="inner"), probe=not args.no_probe)
                print("\n" + report)
                if not args.dry_run:
                    path = work_dir() / "orient_diagnostics.md"
                    path.write_text(report + "\n")
                    print(f"\nwritten to {path}")
        return

    if args.update_cv_only:
        for part in args.parts:
            started = time.time()
            update_cv_columns(part, workers=args.workers)
            print(f"{part}: {time.time() - started:.0f}s")
        return

    if args.diagnose:
        report = diagnose(read_part("train"), load_features("train"))
        path = work_dir() / "feature_diagnostics_v2.md"
        path.write_text(report)
        print(report)
        print(f"\nwritten to {path}")
        return

    for part in args.parts:
        rows = read_part(part)
        if args.limit:
            rows = rows.sample(n=min(args.limit, len(rows)), random_state=0)
        print(f"{part}: {len(rows)} images, {args.workers} workers, OCR {'off' if args.no_ocr else 'on'}")
        started = time.time()
        frame = extract_frame(rows, with_ocr=not args.no_ocr, workers=args.workers, ocr_max_side=args.ocr_max_side)
        elapsed = time.time() - started
        errors = frame[frame.error != ""]
        print(
            f"{part}: {len(frame)} images in {elapsed:.0f}s = {len(frame) / elapsed:.1f} img/s wall "
            f"({args.workers} workers); per image CV {frame.cv_ms.median():.1f} ms median, OCR "
            f"{frame.ocr_ms.median():.0f} ms median / {frame.ocr_ms.mean():.0f} ms mean; {len(errors)} errors"
        )
        for _, error in errors.head(5).iterrows():
            print("  error", error.image_id, error.error)
        if args.bench:
            indexed = frame.set_index("image_id")
            for _, row in rows.head(5).iterrows():
                print("-" * 80)
                print(format_user_prompt(row, indexed.loc[row.image_id]))
        if not args.limit:
            suffix = "" if args.ocr_max_side == OCR_MAX_SIDE else f"_ocr{args.ocr_max_side}"
            path = features_path((part if not args.no_ocr else f"{part}_cv") + suffix)
            frame.to_parquet(path, index=False)
            print(f"cached to {path}")


if __name__ == "__main__":
    main()
