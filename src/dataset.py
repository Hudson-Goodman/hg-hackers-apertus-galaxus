"""Training/eval examples and the collator that lays out one single-forward-pass Apertus sequence per image.

Sequence (Apertus 1.5 chat template, thinking off, image first by default)::

    <s><|system_start|>SYSTEM<|system_end|><|developer_start|>Deliberation: disabled\\nTool Capabilities: disabled
    <|developer_end|><|user_start|>[aux slots]<|img_start|>H*W<|img_token_start|>v v v<|img_end_of_row|>v v v...
    <|img_end|>PRODUCT CONTEXT + CV LINE + OCR LINE<|user_end|><|assistant_start|>[D1][D2][D3][D4][D5][D6]

``v`` are visual token ids (``image_token_offset + Emu3.5 code``), read from the code cache. ``[D1..D6]`` are six
decision slots whose input embeddings the model replaces with six learned query vectors; the final hidden state at
each slot feeds one classification head. No token is generated.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from .constants import CLASS_TO_IDX, CLASSES, DIMENSIONS, IGNORE_INDEX, METADATA_FIELDS, MIRROR_PERSPECTIVE_MAP, NUM_CLASSES, PERSPECTIVE_MIRROR_PERM
from .eval_utils import target_matrix, training_targets_and_weights
from .features import format_user_prompt, mirror_features
from .vision_codes import code_key

PERSPECTIVE = DIMENSIONS.index("perspective")
TEXT_DIMENSIONS = (DIMENSIONS.index("text_classification"), DIMENSIONS.index("text_language"))

SYSTEM_PROMPT_SHORT = (
    "You classify one product image of an online shop along six dimensions: subject, background, perspective, "
    "individuals, text_classification and text_language."
)
SYSTEM_PROMPT_LONG = (
    SYSTEM_PROMPT_SHORT
    + " subject: what the image shows. background: the physical backdrop (white means brightness 250 or more). "
    "perspective: where the product's front points, as on a clock seen from above with the camera at 6. "
    "individuals: a real person or animal in the photo. text_classification: text or elements added digitally on "
    "top of the photo, or a nutrition label. text_language: the dominant language of the visible words that say "
    "something, not brand names."
)
# All six dimensions with their exact class names (as in the Qwen reference prompt) plus the four Galaxus rules behind
# most hard errors. About 290 Apertus tokens: the 41 class names alone cost 142, so it is an ablation, not a default.
SYSTEM_PROMPT_GUIDELINE = (
    "Classify one online-shop product image along six dimensions.\n"
    + "\n".join(f"{dimension}: {', '.join(CLASSES[dimension])}." for dimension in DIMENSIONS)
    + "\nRules: 1) Food, drinks, pet food or supplements in their own pack are full_product, not packaging; "
    "package_and_product if the food itself is also shown. "
    "2) white: backdrop brightness 250+, a clean cutout or a full-bleed cover. "
    "3) perspective: clock seen from above, camera at 6; front pointing to 7-8 is front_angle_left, to 4-5 "
    "front_angle_right; kettle and mug handles are at the back; a screen is the front. "
    "4) text_language ignores brand, model and technical terms (USB-C, 4K, Pro); nutritional_info wins over other overlays."
)
SYSTEM_PROMPTS = {"short": SYSTEM_PROMPT_SHORT, "long": SYSTEM_PROMPT_LONG, "guideline": SYSTEM_PROMPT_GUIDELINE}
# p99 of the real prompts with the CV + OCR lines (Apertus tokenizer): 288 in Phase A, 320 since the Phase D lines
# (p99 319, 0.9% truncated; see execution_summary_phase_d.md). Checkpoints keep their own value in jev_config.json.
DEFAULT_MAX_TEXT_TOKENS = 320
LOGIT_OFFSETS = np.cumsum([0] + [NUM_CLASSES[dimension] for dimension in DIMENSIONS])  # flat 41-logit layout


# ----------------------------------------------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------------------------------------------


def has_text(row: Mapping) -> bool:
    """Text is visible: a mirror would garble it, so text targets of a mirrored copy are masked."""
    return row.get("text_classification", "none") != "none" or row.get("text_language", "none") != "none"


def mirror_targets(targets: np.ndarray, row: Mapping) -> np.ndarray:
    """Targets of the mirrored image: left/right perspectives swap, text targets are masked if text is present."""
    mirrored = targets.copy()
    perspective = int(targets[PERSPECTIVE])
    if perspective != IGNORE_INDEX:
        name = row["perspective"]
        mirrored[PERSPECTIVE] = CLASS_TO_IDX["perspective"][MIRROR_PERSPECTIVE_MAP.get(name, name)]
    if has_text(row):
        for column in TEXT_DIMENSIONS:
            mirrored[column] = IGNORE_INDEX
    return mirrored


def mirror_teacher(logits: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flat (41,) teacher logits and (6,) mask of the mirrored image: perspective permuted, text dimensions masked."""
    logits = logits.copy()
    start, end = LOGIT_OFFSETS[PERSPECTIVE], LOGIT_OFFSETS[PERSPECTIVE + 1]
    logits[start:end] = logits[start:end][PERSPECTIVE_MIRROR_PERM]
    mask = mask.copy()
    for column in TEXT_DIMENSIONS:
        mask[column] = False
    return logits, mask


def load_soft_targets(paths: str | Sequence[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Teacher logits for distillation: ``image_id -> (flat (41,) float32 logits, (6,) bool mask)``.

    Each file is in the ``save_logits`` format (``image_ids``, ``logits_<dimension>``), optionally with boolean
    ``mask_<dimension>`` arrays (trusted / relevant cells). Without masks, the relevance rules are applied to the
    teacher's own argmax predictions. Later files override earlier ones for the same image.
    """
    from .eval_utils import relevance_flags

    soft: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for path in [paths] if isinstance(paths, str) else list(paths):
        with np.load(path, allow_pickle=False) as data:
            image_ids = data["image_ids"].tolist()
            logits = {dimension: np.asarray(data[f"logits_{dimension}"], dtype=np.float32) for dimension in DIMENSIONS}
            masks = {dimension: np.asarray(data[f"mask_{dimension}"], dtype=bool) for dimension in DIMENSIONS if f"mask_{dimension}" in data}
        if len(masks) not in (0, len(DIMENSIONS)):
            raise ValueError(f"{path}: give mask_<dimension> for all six dimensions or none")
        flat = np.concatenate([logits[dimension] for dimension in DIMENSIONS], axis=1)
        if not masks:
            predicted = {dimension: logits[dimension].argmax(1) for dimension in DIMENSIONS}
            flags = [
                relevance_flags({dimension: CLASSES[dimension][predicted[dimension][row]] for dimension in DIMENSIONS})
                for row in range(len(image_ids))
            ]
            mask = np.array([[flag[dimension] for dimension in DIMENSIONS] for flag in flags], dtype=bool).reshape(-1, len(DIMENSIONS))
        else:
            mask = np.stack([masks[dimension] for dimension in DIMENSIONS], axis=1)
        for row, image_id in enumerate(image_ids):
            soft[image_id] = (flat[row], mask[row])
    return soft


def is_mirror_eligible(targets: np.ndarray, row: Mapping, mode: str) -> bool:
    if mode == "none":
        return False
    if mode == "all":
        return True
    return targets[PERSPECTIVE] != IGNORE_INDEX and row["perspective"] in MIRROR_PERSPECTIVE_MAP


def repeat_counts(targets: np.ndarray, rare_target: int = 200, max_repeats: int = 3) -> np.ndarray:
    """Per row, how often it is shown per epoch: enough to lift its rarest scored class towards ``rare_target``."""
    if rare_target <= 0 or max_repeats <= 1:
        return np.ones(len(targets), dtype=np.int64)
    counts = Counter()
    for column in range(targets.shape[1]):
        counts.update((column, int(value)) for value in targets[:, column] if value != IGNORE_INDEX)
    repeats = np.ones(len(targets), dtype=np.int64)
    for index, row_targets in enumerate(targets):
        rarest = min((counts[(column, int(value))] for column, value in enumerate(row_targets) if value != IGNORE_INDEX), default=None)
        if rarest:
            repeats[index] = min(max_repeats, max(1, math.ceil(rare_target / rarest)))
    return repeats


def apply_label_overrides(rows: pd.DataFrame, overrides: pd.DataFrame | None) -> pd.DataFrame:
    """Cleaned train labels: rows of ``image_id,dimension,suggested_label`` replace the label (source stays human)."""
    if overrides is None or overrides.empty:
        return rows
    rows = rows.copy()
    position = {image_id: index for index, image_id in enumerate(rows["image_id"])}
    for _, override in overrides.iterrows():
        index = position.get(override["image_id"])
        if index is None:
            continue
        dimension, label = override["dimension"], override["suggested_label"]
        if label not in CLASS_TO_IDX[dimension]:
            raise ValueError(f"override {override.to_dict()}: unknown class")
        rows.iat[index, rows.columns.get_loc(dimension)] = label
        rows.iat[index, rows.columns.get_loc(f"{dimension}_source")] = "human"
    return rows


# ----------------------------------------------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Example:
    row_index: int
    mirrored: bool = False


class GalaxusJevDataset(torch.utils.data.Dataset):
    """Rows + cached features + cached vision codes -> prompt text, codes and masked targets.

    Every cell whose source is not ``human`` or whose ``relevant`` flag is not ``true`` gets ``IGNORE_INDEX``. Rows
    without labels (dev/final) get all ``IGNORE_INDEX``. Training-only options:

    - ``include_irrelevant_human``: human labels of non-relevant cells become targets with ``irrelevant_weight``
      (items then carry ``weights``); evaluation datasets (``train=False``) always use the scored cells only.
    - ``soft_targets``: ``image_id -> (flat 41 teacher logits, (6,) bool mask)`` for knowledge distillation (items
      then carry ``teacher_logits`` and ``teacher_mask``; mirrored copies get mirrored teacher logits).
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        features: Mapping[str, Mapping] | pd.DataFrame | None = None,
        codes=None,
        train: bool = False,
        augment_mirror: str = "none",
        metadata_dropout_prob: float = 0.0,
        include_cv: bool = True,
        include_ocr: bool = True,
        rare_repeat_target: int = 0,
        max_repeats: int = 1,
        mirrored_only: bool = False,
        seed: int = 42,
        aux_features: Mapping[str, np.ndarray] | None = None,
        include_irrelevant_human: bool = False,
        irrelevant_weight: float = 0.5,
        soft_targets: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
        include_orient: bool = False,
    ):
        self.rows = rows.reset_index(drop=True)
        self.records = self.rows.to_dict("records")
        if isinstance(features, pd.DataFrame):
            features = features.to_dict("index")
        self.features = features
        self.codes = codes
        self.train = train
        self.metadata_dropout_prob = metadata_dropout_prob if train else 0.0
        self.include_cv = include_cv
        self.include_ocr = include_ocr
        self.include_orient = include_orient  # explicit (train.py resolves "auto"); False = prompts as before Phase E
        self.seed = seed
        self.epoch = 0
        self.aux_features = aux_features
        self.soft_targets = soft_targets
        labelled = all(f"{dimension}_source" in self.rows for dimension in DIMENSIONS)
        self.emit_weights = bool(train and labelled and include_irrelevant_human)
        if self.emit_weights:
            self.targets, self.weights = training_targets_and_weights(self.rows, True, irrelevant_weight)
        else:
            self.targets = (
                target_matrix(self.rows)
                if labelled
                else np.full((len(self.rows), len(DIMENSIONS)), IGNORE_INDEX, dtype=np.int64)
            )
            self.weights = (self.targets != IGNORE_INDEX).astype(np.float32)
        repeats = repeat_counts(self.targets, rare_repeat_target, max_repeats) if train else np.ones(len(self.rows), np.int64)
        self.examples: list[Example] = []
        if mirrored_only:
            self.examples = [Example(index, True) for index in range(len(self.rows))]
        else:
            for index, count in enumerate(repeats):
                self.examples.extend([Example(index, False)] * int(count))
            if labelled:
                for index, record in enumerate(self.records):
                    if is_mirror_eligible(self.targets[index], record, augment_mirror):
                        self.examples.append(Example(index, True))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def example_targets(self, example: Example) -> tuple[np.ndarray, np.ndarray]:
        targets = self.targets[example.row_index]
        if example.mirrored:
            targets = mirror_targets(targets, self.records[example.row_index])
        weights = np.where(targets != IGNORE_INDEX, self.weights[example.row_index], 0.0).astype(np.float32)
        return targets, weights

    def effective_class_counts(self, smoothing: float = 1.0) -> dict[str, np.ndarray]:
        """Per-dimension class counts of what one epoch actually shows the loss: every example (rare-class repeats
        and mirrored copies with their mirrored targets), each valid cell counted with its loss weight.

        Use these, not the raw row counts, for loss priors: with repeats on, raw counts understate the rare classes'
        share of an epoch, so a prior from raw counts would boost them a second time.
        """
        counts = {dimension: np.full(NUM_CLASSES[dimension], smoothing, dtype=np.float64) for dimension in DIMENSIONS}
        for example in self.examples:
            targets, weights = self.example_targets(example)
            for column, dimension in enumerate(DIMENSIONS):
                if targets[column] != IGNORE_INDEX:
                    counts[dimension][targets[column]] += weights[column]
        return counts

    def __len__(self) -> int:
        return len(self.examples)

    def example_features(self, record: Mapping, mirrored: bool) -> Mapping | None:
        if self.features is None or not (self.include_cv or self.include_ocr or self.include_orient):
            return None
        features = self.features[record["image_id"]]
        return mirror_features(features) if mirrored else features

    def dropped_fields(self, index: int) -> set[str]:
        if self.metadata_dropout_prob <= 0:
            return set()
        rng = random.Random(hash((self.seed, self.epoch, index)) & 0xFFFFFFFF)
        return {name for name in METADATA_FIELDS if rng.random() < self.metadata_dropout_prob}

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        record = self.records[example.row_index]
        image_id = record["image_id"]
        key = code_key(image_id, example.mirrored)
        targets, weights = self.example_targets(example)
        text = format_user_prompt(
            record,
            self.example_features(record, example.mirrored),
            include_cv=self.include_cv,
            include_ocr=self.include_ocr,
            drop_metadata=self.dropped_fields(index),
            include_orient=self.include_orient,
        )
        item = {
            "image_id": image_id,
            "key": key,
            "mirrored": example.mirrored,
            "text": text,
            "targets": np.asarray(targets, dtype=np.int64),
        }
        if self.codes is not None:
            item["codes"] = self.codes[key]
        if self.aux_features is not None:
            item["aux"] = self.aux_features[key]
        if self.emit_weights:
            item["weights"] = weights
        if self.soft_targets is not None:
            teacher = self.soft_targets.get(image_id)
            if teacher is None:
                item["teacher_logits"] = np.zeros(int(LOGIT_OFFSETS[-1]), dtype=np.float32)
                item["teacher_mask"] = np.zeros(len(DIMENSIONS), dtype=bool)
            else:
                logits, mask = (np.asarray(teacher[0], np.float32), np.asarray(teacher[1], bool))
                if example.mirrored:
                    logits, mask = mirror_teacher(logits, mask)
                item["teacher_logits"], item["teacher_mask"] = logits, mask
        return item


# ----------------------------------------------------------------------------------------------------------------
# Prompt template and collator
# ----------------------------------------------------------------------------------------------------------------

IMAGE_PLACEHOLDER = "<|image|>"
TEXT_SENTINEL = "TEXT"


@dataclass
class PromptTemplate:
    """The chat template rendered around one image and one text part: ``prefix + media + suffix``.

    ``from_processor`` renders the model's own chat template; ``default`` reproduces it for tests and offline use.
    """

    prefix: str
    suffix: str
    order: str = "image_first"
    special: dict = field(
        default_factory=lambda: {
            "image": "<|image|>",
            "boi": "<|img_start|>",
            "wrapper": "<|img_token_start|>",
            "eol": "<|img_end_of_row|>",
            "eoi": "<|img_end|>",
        }
    )

    @classmethod
    def default(cls, system_prompt: str = SYSTEM_PROMPT_SHORT, order: str = "image_first", bos: str = "<s>"):
        prefix = (
            f"{bos}<|system_start|>{system_prompt}<|system_end|><|developer_start|>Deliberation: disabled\n"
            "Tool Capabilities: disabled<|developer_end|><|user_start|>"
        )
        return cls(prefix=prefix, suffix="<|user_end|><|assistant_start|>", order=order)

    @classmethod
    def from_processor(cls, processor, system_prompt: str = SYSTEM_PROMPT_SHORT, order: str = "image_first"):
        parts = [{"type": "image"}, {"type": "text", "text": TEXT_SENTINEL}]
        if order == "text_first":
            parts.reverse()
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": parts}]
        renderer = processor if hasattr(processor, "apply_chat_template") else processor.tokenizer
        rendered = renderer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        if isinstance(rendered, list):
            rendered = rendered[0]
        first, second = (IMAGE_PLACEHOLDER, TEXT_SENTINEL) if order == "image_first" else (TEXT_SENTINEL, IMAGE_PLACEHOLDER)
        prefix, rest = rendered.split(first, 1)
        between, suffix = rest.split(second, 1)
        if between:
            raise ValueError(f"unexpected text between image and text parts: {between!r}")
        template = cls(prefix=prefix, suffix=suffix, order=order)
        tokenizer = getattr(processor, "tokenizer", processor)
        for name, attribute in (("image", "image_token"), ("boi", "boi_token"), ("wrapper", "image_wrapper_token"), ("eol", "eol_token"), ("eoi", "eoi_token")):
            value = getattr(processor, attribute, None) or getattr(tokenizer, attribute, None)
            if value:
                template.special[name] = value
        return template


class ApertusJevCollator:
    """Builds right-padded ``input_ids`` with visual codes inlined and six decision slots at the end.

    Returns ``input_ids``, ``attention_mask``, ``decision_positions`` (B, 6), ``targets`` (B, 6), optional
    ``aux_positions`` (B, n_aux) and ``aux`` features, plus ``image_ids``/``keys``/``mirrored`` for bookkeeping.
    """

    def __init__(
        self,
        tokenizer,
        template: PromptTemplate,
        image_token_offset: int,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        n_aux_slots: int = 0,
        slot_token_id: int | None = None,
        pad_to_multiple_of: int = 8,
    ):
        self.tokenizer = tokenizer
        self.template = template
        self.image_token_offset = int(image_token_offset)
        self.max_text_tokens = max_text_tokens
        self.n_aux_slots = n_aux_slots
        self.pad_to_multiple_of = pad_to_multiple_of
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.pad_id = int(pad_id)
        self.slot_id = int(slot_token_id if slot_token_id is not None else self.pad_id)
        self.prefix_ids = self._encode(template.prefix)
        self.suffix_ids = self._encode(template.suffix)
        ids = {name: tokenizer.convert_tokens_to_ids(token) for name, token in template.special.items()}
        unk = getattr(tokenizer, "unk_token_id", None)
        for name, token_id in ids.items():
            if token_id is None or (unk is not None and token_id == unk and name != "image"):
                raise ValueError(f"tokenizer lacks the special token {template.special[name]!r}")
        self.boi_id, self.wrapper_id, self.eol_id, self.eoi_id = ids["boi"], ids["wrapper"], ids["eol"], ids["eoi"]
        self.image_token_id = ids["image"]

    def _encode(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    @lru_cache(maxsize=4096)  # noqa: B019 - a handful of grid sizes, the collator lives for the whole run
    def _grid_header(self, grid_h: int, grid_w: int) -> tuple[int, ...]:
        return tuple(self._encode(f"{grid_h}*{grid_w}"))

    def image_block(self, codes: np.ndarray) -> np.ndarray:
        """``<|img_start|>H*W<|img_token_start|>`` + rows of visual ids separated by ``<|img_end_of_row|>`` + ``<|img_end|>``."""
        grid_h, grid_w = codes.shape
        body = np.empty((grid_h, grid_w + 1), dtype=np.int64)
        body[:, :grid_w] = codes.astype(np.int64) + self.image_token_offset
        body[:, grid_w] = self.eol_id
        body = body.reshape(-1)[:-1]
        header = np.array([self.boi_id, *self._grid_header(grid_h, grid_w), self.wrapper_id], dtype=np.int64)
        return np.concatenate([header, body, np.array([self.eoi_id], dtype=np.int64)])

    def placeholder_block(self, grid_h: int, grid_w: int) -> np.ndarray:
        """The processor's layout with ``<|image|>`` placeholders (for checks against the official processor)."""
        return self.image_block(np.full((grid_h, grid_w), self.image_token_id - self.image_token_offset))

    def sequence(self, codes: np.ndarray, text_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        aux = np.full(self.n_aux_slots, self.slot_id, dtype=np.int64)
        image = self.image_block(codes)
        text = np.asarray(text_ids[: self.max_text_tokens], dtype=np.int64)
        media = [aux, image, text] if self.template.order == "image_first" else [text, aux, image]
        prefix = np.asarray(self.prefix_ids, dtype=np.int64)
        aux_start = len(prefix) + (0 if self.template.order == "image_first" else len(text))
        ids = np.concatenate([prefix, *media, np.asarray(self.suffix_ids, dtype=np.int64), np.full(6, self.slot_id, dtype=np.int64)])
        decision_positions = np.arange(len(ids) - 6, len(ids))
        aux_positions = np.arange(aux_start, aux_start + self.n_aux_slots)
        return ids, decision_positions, aux_positions

    def __call__(self, items: list[dict]) -> dict:
        texts = [item["text"] for item in items]
        text_ids = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
        sequences = [self.sequence(item["codes"], ids) for item, ids in zip(items, text_ids)]
        length = max(len(ids) for ids, _, _ in sequences)
        if self.pad_to_multiple_of:
            length = int(math.ceil(length / self.pad_to_multiple_of) * self.pad_to_multiple_of)
        input_ids = torch.full((len(items), length), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(items), length), dtype=torch.long)
        for row, (ids, _, _) in enumerate(sequences):
            input_ids[row, : len(ids)] = torch.from_numpy(ids)
            attention_mask[row, : len(ids)] = 1
        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decision_positions": torch.from_numpy(np.stack([positions for _, positions, _ in sequences])),
            "targets": torch.from_numpy(np.stack([item["targets"] for item in items])),
            "image_ids": [item["image_id"] for item in items],
            "keys": [item.get("key", item["image_id"]) for item in items],
            "mirrored": torch.tensor([bool(item.get("mirrored", False)) for item in items]),
        }
        if self.n_aux_slots:
            batch["aux_positions"] = torch.from_numpy(np.stack([positions for _, _, positions in sequences]))
            batch["aux"] = torch.from_numpy(np.stack([np.asarray(item["aux"], dtype=np.float32) for item in items]))
        if "weights" in items[0]:
            batch["weights"] = torch.from_numpy(np.stack([np.asarray(item["weights"], dtype=np.float32) for item in items]))
        if "teacher_logits" in items[0]:
            batch["teacher_logits"] = torch.from_numpy(np.stack([item["teacher_logits"] for item in items]).astype(np.float32))
            batch["teacher_mask"] = torch.from_numpy(np.stack([item["teacher_mask"] for item in items]).astype(bool))
        return batch
