"""Batched single-pass inference: images -> (CV + OCR features, Emu3.5 codes) -> Apertus -> six heads -> CSV.

The pipeline runs end to end exactly as in production: CPU workers decode, compute features (with OCR if the model
was trained with it) and resize; the GPU tokenizes images (fp32) and runs one bf16 forward pass per batch. The
reported images/s is wall clock over the whole loop. ``--use-caches`` reuses cached features/codes (for fast
validation sweeps only; speed numbers then exclude OCR and tokenization).

Perspective flip-TTA: the mirrored image is classified too and its perspective probabilities are mirrored back
(left <-> right) and averaged. ``--tta-threshold 0.9`` runs the mirrored pass only for images whose top perspective
probability is below 0.9. The relevance gate (``--tta-relevance-gate``, on by default) also skips images whose
perspective is not scored by the challenge rules: ``p(background = scene_lifestyle)`` or the summed probability of
the no-perspective subjects (logo, placeholder, energy_label, infographic, delivery_scope, detail_closeup,
product_grouping) is at least ``--tta-relevance-threshold`` (0.95). Those are 36.3% of train images, and their
perspective head is the least confident one because it never gets a target there.

CPU side: each image file is decoded at most once per item (features, OCR input, tokenizer pixels and aux letterbox
all come from that one decode). Mirrored inputs are made lazily in the main process, only for the images that get
flip-TTA: flips of the prepared tensors, bit-identical to preparing the mirrored image (tested).

Auxiliary soft tokens (checkpoints trained with ``--aux-encoder``): the frozen encoder runs once in the main process
on letterboxed images that the CPU workers prepare (``aux_rgb``), or the aux disk cache is read (``--use-caches``),
exactly as in training. ``--ocr-gpu``: CPU workers only compute the CV stats (milliseconds) and hand over the OCR
input image; the main process runs RapidOCR on the GPU (onnxruntime-gpu; CPU fallback with a warning).

Orientation hints (checkpoints whose ``jev_config.json`` has ``include_orient: true``): the ``orient_*`` values
come from the features cache (``--use-caches`` after ``src.features --merge-orient``) or, for uncached parts such
as ``final``, from ``--orient-parquet`` (image_id + orient_* columns, e.g. Orient Anything run on the same images).
Checkpoints without the flag never get the line, whatever the caches hold.

Examples::

    python -m src.predict --checkpoint <work>/runs/<run>/best --part val
    python -m src.predict --checkpoint <ckpt> --part dev --calibration <ckpt>/../calibration.json --flip-tta
    python -m src.predict --checkpoint <ckpt> --part final --calibration ... --flip-tta --tta-threshold 0.9
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .calibrate import apply_calibration, load_calibration, log_softmax, save_logits
from .constants import CLASS_TO_IDX, CLASSES, DIMENSIONS, NO_PERSPECTIVE_BACKGROUND, NO_PERSPECTIVE_SUBJECTS, PERSPECTIVE_MIRROR_PERM
from .dataset import DEFAULT_MAX_TEXT_TOKENS, SYSTEM_PROMPTS, ApertusJevCollator, PromptTemplate
from .features import OCR_MAX_SIDE, PROMPT_VERSION, extract_features, format_user_prompt, mirror_features, ocr_stats
from .image_prep import aux_image, aux_rgb_from_pil, letterbox_odd_padding, load_rgb, mirror_letterboxed, prepare_image, prepare_rgb
from .vision_codes import CodeCache, VisionCodeEncoder, cache_path, code_key, pixels_from_pil

SUBMISSION_COLUMNS = ["image_id", *DIMENSIONS]


# ----------------------------------------------------------------------------------------------------------------
# Submission
# ----------------------------------------------------------------------------------------------------------------


def validate_submission(submission: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Strict checks: columns, exact id order, valid lowercase classes, no empty cells; then metric.py's own checks."""
    from .paths import load_metric

    if list(submission.columns) != SUBMISSION_COLUMNS:
        raise AssertionError(f"columns {list(submission.columns)} != {SUBMISSION_COLUMNS}")
    if submission["image_id"].tolist() != sample["image_id"].tolist():
        raise AssertionError("image_id order differs from sample_submission.csv")
    for dimension in DIMENSIONS:
        values = submission[dimension]
        if values.isna().any() or (values.astype(str).str.strip() == "").any():
            raise AssertionError(f"{dimension} has empty cells")
        invalid = set(values) - set(CLASSES[dimension])
        if invalid:
            raise AssertionError(f"{dimension} has invalid classes {sorted(invalid)[:5]}")
    metric = load_metric()
    metric._check_columns(submission, "image_id")
    metric._check_row_ids(sample, submission, "image_id")
    metric._check_classes(submission.set_index("image_id")[list(DIMENSIONS)])


def build_submission(sample: pd.DataFrame, predictions: list[pd.DataFrame]) -> pd.DataFrame:
    """sample_submission.csv with the predicted rows replaced; unpredicted rows keep the constant answers."""
    submission = sample.set_index("image_id")[list(DIMENSIONS)].copy()
    for frame in predictions:
        frame = frame[frame["image_id"].isin(submission.index)]
        submission.loc[frame["image_id"].to_numpy(), list(DIMENSIONS)] = frame[list(DIMENSIONS)].to_numpy()
    submission = submission.reset_index()[SUBMISSION_COLUMNS]
    validate_submission(submission, sample)
    return submission


# ----------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------


class InferenceItems(torch.utils.data.Dataset):
    """CPU side of the pipeline: features + prepared pixels per image, from at most one decode of the file.

    With an aux encoder, also the letterboxed ``aux_rgb`` unless the aux cache has the key. With ``ocr_in_main`` the
    OCR is left to the main process: the item carries ``features`` (CV only) and ``ocr_rgb``. ``with_mirror`` only
    looks up cached mirrored codes / aux tokens; anything else mirrored is made lazily (``prepare_mirrors``).
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        config: dict,
        with_mirror: bool,
        features_cache=None,
        codes_cache=None,
        drop_metadata: bool = False,
        aux_cache=None,
        ocr_in_main: bool = False,
        orient_cache=None,
    ):
        self.records = rows.to_dict("records")
        self.drop_metadata = drop_metadata
        self.image_size = int(config["image_size"])
        self.include_cv = bool(config.get("include_cv", True))
        self.include_ocr = bool(config.get("include_ocr", True))
        self.include_orient = bool(config.get("include_orient", False))  # absent (pre-Phase-E checkpoints): off
        self.orient_cache = orient_cache  # image_id -> {orient_*: value}; overrides the features cache's values
        self.with_mirror = with_mirror
        self.features_cache = features_cache
        self.codes_cache = codes_cache
        self.aux_size = int(config.get("aux_image_size") or 224) if config.get("aux_encoder") else 0
        self.aux_cache = aux_cache
        self.ocr_in_main = ocr_in_main and self.include_ocr
        self.ocr_max_side = int(config.get("ocr_max_side") or OCR_MAX_SIDE)  # what the checkpoint's features used

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image_id, path = record["image_id"], record["image_file"]
        started = time.perf_counter()
        decoded = None  # (rgb, info), or the exception the decode raised: one decode serves every consumer

        def decode():
            nonlocal decoded
            if decoded is None:
                try:
                    decoded = load_rgb(path, draft_side=OCR_MAX_SIDE)
                except Exception as error:  # noqa: BLE001 - features fall back to neutral values, pixels re-raise
                    decoded = error
            return decoded

        def rgb():
            value = decode()
            if isinstance(value, BaseException):
                raise value
            return value[0]

        needs_features = self.include_cv or self.include_ocr or self.include_orient
        ocr_rgb = None
        if not needs_features:
            features = None
        elif self.features_cache is not None and image_id in self.features_cache:
            features = self.features_cache[image_id]
        elif self.ocr_in_main:
            features, ocr_rgb = extract_features(
                path, with_ocr=False, return_ocr_input=True, decoded=decode(), ocr_max_side=self.ocr_max_side
            )
        else:
            features = extract_features(path, with_ocr=self.include_ocr, decoded=decode(), ocr_max_side=self.ocr_max_side)
        if features is not None and self.include_orient and self.orient_cache and image_id in self.orient_cache:
            features = {**features, **self.orient_cache[image_id]}
        item = {
            "image_id": image_id,
            "image_file": path,
            "mirror_text": format_user_prompt(
                record, mirror_features(features) if features else None, self.include_cv, self.include_ocr, self.drop_metadata,
                self.include_orient,
            ),
            "codes": None,
            "mirror_codes": None,
        }
        if ocr_rgb is None:  # complete features (cache, worker OCR, CV only, or an unreadable image's neutral ones)
            item["text"] = format_user_prompt(record, features, self.include_cv, self.include_ocr, self.drop_metadata, self.include_orient)
        else:  # OCR still to come (main process): keep what formatting needs
            item["features"] = features
            item["record"] = {field: record.get(field, "") for field in ("product_title", "brand", "product_type", "category", "subcategory")}
            item["ocr_rgb"] = torch.from_numpy(np.asarray(ocr_rgb, dtype=np.uint8).copy())
        key, mirror_key = code_key(image_id, False), code_key(image_id, True)
        if self.codes_cache is not None and key in self.codes_cache:
            item["codes"] = self.codes_cache[key]
        else:
            item["pixels"] = pixels_from_pil(prepare_rgb(rgb(), self.image_size))
        if self.with_mirror and self.codes_cache is not None and mirror_key in self.codes_cache:
            item["mirror_codes"] = self.codes_cache[mirror_key]
        if self.aux_size:
            if self.aux_cache is not None and key in self.aux_cache:
                item["aux"] = np.asarray(self.aux_cache[key], dtype=np.float32)
            else:
                image = rgb()
                item["aux_rgb"] = torch.from_numpy(np.asarray(aux_rgb_from_pil(image, self.aux_size), dtype=np.uint8).copy())
                item["aux_odd_padding"] = letterbox_odd_padding(image.width, image.height, self.aux_size)
            if self.with_mirror and self.aux_cache is not None and mirror_key in self.aux_cache:
                item["mirror_aux"] = np.asarray(self.aux_cache[mirror_key], dtype=np.float32)
        item["decodes"] = int(decoded is not None)
        item["cpu_seconds"] = time.perf_counter() - started
        return item


def _as_list(batch):
    return batch


def _worker_init(_):
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)


def encode_missing_codes(encoder: VisionCodeEncoder, items: list[dict], prefix: str = "") -> None:
    """Fill ``<prefix>codes`` for items that carry pixels, batching images of one size together."""
    buckets: dict[tuple, list[int]] = {}
    for index, item in enumerate(items):
        if item.get(f"{prefix}codes") is None:
            buckets.setdefault(tuple(item[f"{prefix}pixels"].shape), []).append(index)
    for indices in buckets.values():
        for start in range(0, len(indices), encoder.max_batch):
            chunk = indices[start : start + encoder.max_batch]
            codes = encoder.encode_pixels(torch.stack([items[i][f"{prefix}pixels"] for i in chunk])).to("cpu", torch.int32).numpy()
            for index, grid in zip(chunk, codes):
                items[index][f"{prefix}codes"] = grid


def encode_missing_aux(aux_encoder, items: list[dict], prefix: str = "", batch_size: int = 64) -> None:
    """Fill ``<prefix>aux`` (n_tokens, dim) for items that carry the letterboxed ``<prefix>aux_rgb``."""
    pending = [index for index, item in enumerate(items) if item.get(f"{prefix}aux") is None]
    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        features = aux_encoder([items[index][f"{prefix}aux_rgb"].numpy() for index in chunk]).numpy()
        for index, value in zip(chunk, features):
            items[index][f"{prefix}aux"] = value


def prepare_mirrors(items: list[dict], image_size: int, aux_size: int = 0) -> int:
    """Mirrored inputs for the flip-TTA subset only. Returns how many files had to be decoded again.

    Pixels: ``flip(pixels)`` equals the pixels of the mirrored image bit for bit (resizing commutes with mirroring;
    tested on real images). Aux letterbox: flipped with the odd-padding shift (``mirror_letterboxed``), also exact.
    Only an image whose original codes / aux tokens came from a cache without the mirrored key is decoded again.
    """
    decodes = 0
    for item in items:
        if item.get("mirror_codes") is None and item.get("mirror_pixels") is None:
            if item.get("pixels") is not None:
                item["mirror_pixels"] = torch.flip(item["pixels"], dims=[-1])
            else:
                item["mirror_pixels"] = pixels_from_pil(prepare_image(item["image_file"], image_size, mirrored=True))
                decodes += 1
        if aux_size and item.get("mirror_aux") is None and item.get("mirror_aux_rgb") is None:
            if item.get("aux_rgb") is not None:
                item["mirror_aux_rgb"] = mirror_letterboxed(item["aux_rgb"], item["aux_odd_padding"])
            else:
                mirrored = aux_image(item["image_file"], aux_size, mirrored=True)
                item["mirror_aux_rgb"] = torch.from_numpy(np.asarray(mirrored, dtype=np.uint8).copy())
                decodes += 1
    return decodes


def perspective_not_scored(logits: dict[str, np.ndarray], threshold: float = 0.95) -> np.ndarray:
    """Images whose predicted background or subject confidently makes perspective unscored (relevance rules)."""
    p_background = np.exp(log_softmax(logits["background"]))
    p_subject = np.exp(log_softmax(logits["subject"]))
    p_scene = p_background[:, CLASS_TO_IDX["background"][NO_PERSPECTIVE_BACKGROUND]]
    no_perspective = [CLASS_TO_IDX["subject"][name] for name in sorted(NO_PERSPECTIVE_SUBJECTS)]
    return (p_scene >= threshold) | (p_subject[:, no_perspective].sum(axis=1) >= threshold)


def fill_ocr(items: list[dict], engine, include_cv: bool, include_ocr: bool, drop_metadata, include_orient: bool = False) -> int:
    """Main-process OCR (``--ocr-gpu``): complete the features and format the prompt text. Returns images OCR'd."""
    from PIL import Image

    done = 0
    for item in items:
        if "text" in item:
            continue
        features = dict(item["features"])
        if item.get("ocr_rgb") is not None:
            features.update(ocr_stats(Image.fromarray(item["ocr_rgb"].numpy()), engine))
            done += 1
        item["text"] = format_user_prompt(item["record"], features, include_cv, include_ocr, drop_metadata, include_orient)
        item.pop("ocr_rgb", None)
    return done


@torch.inference_mode()
def run_model(model, collator, items: list[dict], device: str, batch_size: int, mirrored: bool = False) -> dict[str, np.ndarray]:
    prefix = "mirror_" if mirrored else ""
    entries = [{"image_id": item["image_id"], "text": item[f"{prefix}text"], "codes": item[f"{prefix}codes"], "targets": np.full(6, -100)} for item in items]
    if collator.n_aux_slots:
        for entry, item in zip(entries, items):
            entry["aux"] = item[f"{prefix}aux"]
    order = np.argsort([entry["codes"].size for entry in entries])
    logits = {dimension: np.zeros((len(entries), len(CLASSES[dimension])), dtype=np.float32) for dimension in DIMENSIONS}
    for start in range(0, len(entries), batch_size):
        indices = order[start : start + batch_size]
        batch = collator([entries[i] for i in indices])
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            outputs = model(
                input_ids=batch["input_ids"].to(device, non_blocking=True),
                attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                decision_positions=batch["decision_positions"].to(device, non_blocking=True),
                aux_positions=batch["aux_positions"].to(device, non_blocking=True) if "aux_positions" in batch else None,
                aux=batch["aux"].to(device, non_blocking=True) if "aux" in batch else None,
            )
        for dimension in DIMENSIONS:
            logits[dimension][indices] = outputs[dimension].float().cpu().numpy()
    return logits


def mirror_back_perspective(logits: np.ndarray) -> np.ndarray:
    """Perspective logits of a mirrored image, expressed for the original image (left <-> right)."""
    return logits[:, PERSPECTIVE_MIRROR_PERM]


def required_keys(rows: pd.DataFrame, flip_tta: bool) -> list[str]:
    ids = rows["image_id"].tolist()
    return ids + ([code_key(image_id, True) for image_id in ids] if flip_tta else [])


def predict_part(
    model,
    collator,
    encoder: VisionCodeEncoder,
    rows: pd.DataFrame,
    config: dict,
    device: str = "cuda",
    batch_size: int = 16,
    chunk_size: int = 64,
    workers: int = 8,
    flip_tta: bool = False,
    tta_threshold: float = 1.01,
    features_cache=None,
    codes_cache=None,
    drop_metadata: bool = False,
    aux_encoder=None,
    aux_cache=None,
    ocr_engine=None,
    aux_batch_size: int = 64,
    tta_relevance_gate: bool = True,
    tta_relevance_threshold: float = 0.95,
    orient_cache=None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Logits per dimension (perspective TTA-averaged in probability space if asked) and timing stats.

    ``aux_encoder``/``aux_cache``: required when the checkpoint was trained with soft tokens. ``ocr_engine``: run
    OCR in this process (``--ocr-gpu``) instead of in the CPU workers. ``tta_relevance_gate``: no flip-TTA for
    images whose perspective is confidently not scored (``perspective_not_scored``); counted in
    ``stats["tta_skipped_irrelevant"]``.
    """
    if config.get("aux_encoder") and aux_encoder is None and aux_cache is None:
        raise ValueError(f"the checkpoint reads {config['aux_tokens']} aux soft tokens from {config['aux_encoder']}: pass aux_encoder or aux_cache")
    if aux_encoder is None and aux_cache is not None:  # cache only: every key must be in it
        missing = [key for key in required_keys(rows, flip_tta) if key not in aux_cache]
        if missing:
            raise ValueError(f"{len(missing)} images are not in the aux cache (e.g. {missing[:3]}); load the aux encoder instead")
    model.eval()  # inference: no dropout, whatever mode the caller left the model in
    ocr_in_main = ocr_engine is not None and bool(config.get("include_ocr", True))
    dataset = InferenceItems(rows, config, flip_tta, features_cache, codes_cache, drop_metadata, aux_cache, ocr_in_main, orient_cache)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=chunk_size, num_workers=workers, collate_fn=_as_list, worker_init_fn=_worker_init if workers else None,
        prefetch_factor=4 if workers else None, persistent_workers=False,
    )
    logits = {dimension: [] for dimension in DIMENSIONS}
    tta_logits = []
    tta_used = tta_skipped_irrelevant = image_decodes = mirror_decodes = 0
    aux_size = int(config.get("aux_image_size") or 224) if aux_encoder is not None else 0
    timings = {"cpu_worker_s": 0.0, "ocr_gpu_s": 0.0, "tokenizer_s": 0.0, "aux_s": 0.0, "llm_s": 0.0, "tta_s": 0.0}
    include_cv, include_ocr = bool(config.get("include_cv", True)), bool(config.get("include_ocr", True))
    include_orient = bool(config.get("include_orient", False))
    started = time.time()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for items in loader:
        timings["cpu_worker_s"] += sum(item["cpu_seconds"] for item in items)
        image_decodes += sum(item["decodes"] for item in items)
        tick = time.time()
        fill_ocr(items, ocr_engine, include_cv, include_ocr, drop_metadata, include_orient)
        timings["ocr_gpu_s"] += time.time() - tick
        tick = time.time()
        encode_missing_codes(encoder, items)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        timings["tokenizer_s"] += time.time() - tick
        if aux_encoder is not None:
            tick = time.time()
            encode_missing_aux(aux_encoder, items, batch_size=aux_batch_size)
            timings["aux_s"] += time.time() - tick
        tick = time.time()
        chunk_logits = run_model(model, collator, items, device, batch_size)
        timings["llm_s"] += time.time() - tick
        for dimension in DIMENSIONS:
            logits[dimension].append(chunk_logits[dimension])
        perspective = chunk_logits["perspective"]
        if flip_tta:
            tick = time.time()
            low_confidence = np.exp(log_softmax(perspective)).max(axis=1) < tta_threshold
            if tta_relevance_gate:
                irrelevant = perspective_not_scored(chunk_logits, tta_relevance_threshold)
            else:
                irrelevant = np.zeros(len(items), dtype=bool)
            uncertain = np.flatnonzero(low_confidence & ~irrelevant).tolist()
            tta_skipped_irrelevant += int((low_confidence & irrelevant).sum())
            averaged = perspective.copy()
            if uncertain:
                subset = [items[index] for index in uncertain]
                mirror_decodes += prepare_mirrors(subset, int(config["image_size"]), aux_size)
                encode_missing_codes(encoder, subset, prefix="mirror_")
                if aux_encoder is not None:
                    encode_missing_aux(aux_encoder, subset, prefix="mirror_", batch_size=aux_batch_size)
                mirrored = mirror_back_perspective(run_model(model, collator, subset, device, batch_size, mirrored=True)["perspective"])
                original_probs = np.exp(log_softmax(perspective[uncertain]))
                mirrored_probs = np.exp(log_softmax(mirrored))
                averaged[uncertain] = np.log((original_probs + mirrored_probs) / 2 + 1e-9)
                tta_used += len(uncertain)
            tta_logits.append(averaged)
            timings["tta_s"] += time.time() - tick
    elapsed = time.time() - started
    result = {dimension: np.concatenate(values) if values else np.zeros((0, len(CLASSES[dimension]))) for dimension, values in logits.items()}
    if flip_tta:
        result["perspective_no_tta"] = result["perspective"]
        result["perspective"] = np.concatenate(tta_logits)
    stats = {
        "images": len(rows),
        "seconds": round(elapsed, 2),
        "images_per_s": round(len(rows) / max(elapsed, 1e-9), 2),
        "tta_images": tta_used,
        "tta_skipped_irrelevant": tta_skipped_irrelevant,
        "image_decodes": image_decodes,
        "mirror_decodes": mirror_decodes,
        "ocr_in_main_process": ocr_in_main,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if device.startswith("cuda") else 0.0,
        **{name: round(value, 2) for name, value in timings.items()},
    }
    return result, stats


def build_collator(processor, config: dict) -> ApertusJevCollator:
    """The training collator of a checkpoint: same template, text budget and aux slots (``jev_config.json``)."""
    template = PromptTemplate.from_processor(processor, SYSTEM_PROMPTS[config.get("system_prompt", "short")], config.get("prompt_order", "image_first"))
    image_token_offset = config["image_token_offset"]
    n_aux = int(config.get("aux_tokens") or 0) if config.get("aux_encoder") else 0
    return ApertusJevCollator(
        processor.tokenizer, template, image_token_offset,
        max_text_tokens=config.get("max_text_tokens", DEFAULT_MAX_TEXT_TOKENS), n_aux_slots=n_aux,
    )


def rows_for_part(part: str, config: dict, fold: int | None, limit: int = 0) -> pd.DataFrame:
    from .paths import read_part
    from .splits import load_splits

    if part in ("val", "train"):
        rows = read_part("train")
        if part == "val":
            fold = config.get("fold") if fold is None else fold
            if fold in (None, "all"):
                raise ValueError("--part val needs a fold (the checkpoint was trained on all folds)")
            folds = rows["product_id"].map(load_splits()["product_fold"])
            rows = rows[folds == int(fold)].reset_index(drop=True)
    else:
        rows = read_part(part)
    return rows.head(limit).reset_index(drop=True) if limit else rows


def main() -> None:
    from .eval_utils import evaluate, format_report, predictions_frame, summary_row
    from .features import features_path, load_features
    from .model import find_vision_tokenizer, load_for_inference
    from .paths import read_sample_submission

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--part", choices=["val", "dev", "final", "train"], required=True)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--out-dir", default=None, help="default: <checkpoint>/predictions")
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--flip-tta", action="store_true")
    parser.add_argument("--tta-threshold", type=float, default=1.01, help="mirror only if top perspective prob < this")
    parser.add_argument(
        "--tta-relevance-gate", action=argparse.BooleanOptionalAction, default=True,
        help="skip flip-TTA when background/subject confidently make perspective unscored (default: on)",
    )
    parser.add_argument("--tta-relevance-threshold", type=float, default=0.95, help="confidence for --tta-relevance-gate")
    # Run 0 on the L40S: bs 1 is the fastest decoder setting at 256/384/512 px (18.1 vs 13.1 img/s at bs 16, 256 px)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--use-caches", action="store_true", help="reuse cached features/codes (not for speed numbers)")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--no-merge-lora", action="store_true")
    parser.add_argument("--device", default="cuda", help="cuda; cpu only for tiny-random smoke runs")
    parser.add_argument("--drop-metadata", action="store_true", help="robustness check: no catalog context at all")
    parser.add_argument("--ocr-gpu", action="store_true", help="OCR in the main process on the GPU (onnxruntime-gpu), workers do CV only")
    parser.add_argument("--aux-batch-size", type=int, default=64)
    parser.add_argument(
        "--ocr-max-side", type=int, default=None,
        help="OCR input long side; default: the checkpoint's jev_config ocr_max_side (1280 = the cached features)",
    )
    parser.add_argument(
        "--orient-parquet", nargs="+", default=None,
        help="orient_* values (image_id + orient columns) for checkpoints trained with the orientation hint",
    )
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    device = args.device
    load_started = time.time()
    model, full_model, processor, config = load_for_inference(args.checkpoint, device=device, merge_lora=not args.no_merge_lora)
    if (config.get("include_cv", True) or config.get("include_ocr", True)) and config.get("prompt_version", 1) != PROMPT_VERSION:
        print(f"WARNING: checkpoint prompt_version {config.get('prompt_version', 1)} != code {PROMPT_VERSION}: CV/OCR prompt lines differ from training")
    trained_side = int(config.get("ocr_max_side") or OCR_MAX_SIDE)
    if args.ocr_max_side is not None and args.ocr_max_side != trained_side:
        print(f"WARNING: --ocr-max-side {args.ocr_max_side} but the checkpoint was trained with OCR at {trained_side} px")
        config["ocr_max_side"] = args.ocr_max_side
    encoder = VisionCodeEncoder(find_vision_tokenizer(full_model), device)
    collator = build_collator(processor, config)
    load_seconds = time.time() - load_started

    rows = rows_for_part(args.part, config, args.fold, args.limit)
    features_cache = codes_cache = None
    if args.use_caches:
        source = "train" if args.part in ("val", "train") else args.part
        if features_path(source).exists():
            features_cache = load_features(source).to_dict("index")
        if cache_path(source, config["image_size"]).exists():
            codes_cache = CodeCache.load(cache_path(source, config["image_size"]))
    aux_encoder = aux_cache = None
    if config.get("aux_encoder"):
        from .aux_cache import load_aux_caches
        from .model import AuxImageEncoder

        if args.use_caches:
            source = "train" if args.part in ("val", "train") else args.part
            aux_cache = load_aux_caches([source], config["aux_encoder"], int(config["aux_tokens"]), config.get("aux_image_size"))
            aux_cache = aux_cache if len(aux_cache) else None
        if aux_cache is None or not all(key in aux_cache for key in required_keys(rows, args.flip_tta)):
            aux_encoder = AuxImageEncoder(config["aux_encoder"], int(config["aux_tokens"]), device=device, image_size=int(config.get("aux_image_size") or 224))
    orient_cache = None
    if config.get("include_orient", False):
        from .features import ORIENT_COLUMNS, ORIENT_MIRROR_COLUMNS, read_orient_parquet

        if args.orient_parquet:
            orient_cache = read_orient_parquet(args.orient_parquet).set_index("image_id").to_dict("index")
        with_values = sum(
            1 for image_id in rows["image_id"]
            if (orient_cache and image_id in orient_cache)
            or (features_cache and "orient_azimuth" in features_cache.get(image_id, {}) and pd.notna(features_cache[image_id]["orient_azimuth"]))
        )
        print(f"orientation hint: {with_values} of {len(rows)} images have orient values ({len(ORIENT_COLUMNS + ORIENT_MIRROR_COLUMNS)} known columns)")
        if not with_values:
            print("WARNING: the checkpoint was trained with orientation hints but no image has orient values: pass --orient-parquet")
    elif args.orient_parquet:
        print("note: --orient-parquet ignored, the checkpoint was trained without orientation hints")
    ocr_engine = None
    if args.ocr_gpu and config.get("include_ocr", True) and features_cache is None:
        from .features import get_ocr_engine

        ocr_engine = get_ocr_engine(threads=1, use_cuda=True)
    print(
        f"{args.part}: {len(rows)} images; model loaded in {load_seconds:.0f}s; caches: features {features_cache is not None}, "
        f"codes {codes_cache is not None}, aux {'cache' if aux_cache is not None else ('encoder' if aux_encoder else 'off')}; "
        f"OCR {'main process' if ocr_engine is not None else 'workers'}"
    )

    logits, stats = predict_part(
        model, collator, encoder, rows, config, device, args.batch_size, args.chunk_size, args.workers,
        args.flip_tta, args.tta_threshold, features_cache, codes_cache, args.drop_metadata,
        aux_encoder=aux_encoder, aux_cache=aux_cache, ocr_engine=ocr_engine, aux_batch_size=args.aux_batch_size,
        tta_relevance_gate=args.tta_relevance_gate, tta_relevance_threshold=args.tta_relevance_threshold,
        orient_cache=orient_cache,
    )
    stats["load_seconds"] = round(load_seconds, 1)
    stats["usd_per_100k_images_l40s"] = round(100_000 / max(stats["images_per_s"], 1e-9) / 3600 * 1.80, 2)
    print(json.dumps(stats, indent=1))

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint) / ("predictions_no_metadata" if args.drop_metadata else "predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    image_ids = rows["image_id"].tolist()
    extra = {"logits_perspective_no_tta": logits["perspective_no_tta"]} if "perspective_no_tta" in logits else {}
    save_logits(out_dir / f"{args.part}_logits.npz", image_ids, logits, {"stats": stats, "checkpoint": args.checkpoint, "flip_tta": args.flip_tta, "tta_threshold": args.tta_threshold, "tta_relevance_gate": args.tta_relevance_gate}, **extra)
    calibration = load_calibration(args.calibration)
    final_scores = apply_calibration(logits, calibration) if calibration else logits
    predictions = predictions_frame(image_ids, final_scores)
    predictions.to_csv(out_dir / f"{args.part}_predictions.csv", index=False)

    if args.part in ("val", "train"):
        report = {}
        variants = {"raw": logits}
        if "perspective_no_tta" in logits:
            variants["raw_no_tta"] = {**logits, "perspective": logits["perspective_no_tta"]}
        if calibration:
            variants["calibrated"] = final_scores
        for name, scores in variants.items():
            metrics = evaluate(rows, predictions_frame(image_ids, scores))
            print(format_report(metrics, f"\n{args.part} {name}"))
            report[name] = summary_row(metrics)
        (out_dir / f"{args.part}_report.json").write_text(json.dumps({"stats": stats, "scores": report}, indent=1))
    else:
        sample = read_sample_submission()
        parts = [predictions]
        other = "final" if args.part == "dev" else "dev"
        other_path = out_dir / f"{other}_predictions.csv"
        if other_path.exists():
            parts.insert(0, pd.read_csv(other_path, dtype=str, keep_default_na=False))
        submission = build_submission(sample, parts)
        submission.to_csv(out_dir / "submission.csv", index=False)
        print(f"submission written to {out_dir / 'submission.csv'} ({len(submission)} rows, validated)")
        print(f'kaggle competitions submit -c hackapertus-galaxus -f {out_dir / "submission.csv"} -m "jev apertus"')


if __name__ == "__main__":
    main()
