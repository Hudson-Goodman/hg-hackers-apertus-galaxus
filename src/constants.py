"""Canonical dimensions, classes and index maps. Class lists are the sorted ``metric.VALID_CLASSES``.

They are spelled out here (and checked against metric.py in the tests) so that the model code, saved heads and
calibration files never depend on the data directory being present.
"""

from __future__ import annotations

DIMENSIONS: tuple[str, ...] = (
    "subject",
    "background",
    "perspective",
    "individuals",
    "text_classification",
    "text_language",
)

CLASSES: dict[str, list[str]] = {
    "subject": sorted(
        [
            "full_product",
            "detail_closeup",
            "accessories",
            "packaging",
            "package_and_product",
            "multipack_trade_unit",
            "delivery_scope",
            "product_grouping",
            "multiview",
            "energy_label",
            "infographic",
            "logo",
            "placeholder",
        ]
    ),
    "background": sorted(["white", "color", "scene_lifestyle"]),
    "perspective": sorted(
        [
            "front_head_on",
            "front_angle_left",
            "front_angle_right",
            "back_head_on",
            "back_angle_left",
            "back_angle_right",
            "left_side",
            "right_side",
            "top_down",
            "bottom_up",
        ]
    ),
    "individuals": sorted(["individual_present", "none"]),
    "text_classification": sorted(
        ["certification_seal", "technical_specs", "promotional_text", "other", "nutritional_info", "none"]
    ),
    "text_language": sorted(["German", "English", "French", "Italian", "Dutch", "other", "none"]),
}

NUM_CLASSES: dict[str, int] = {dimension: len(classes) for dimension, classes in CLASSES.items()}
CLASS_TO_IDX: dict[str, dict[str, int]] = {
    dimension: {name: index for index, name in enumerate(classes)} for dimension, classes in CLASSES.items()
}
IDX_TO_CLASS: dict[str, dict[int, str]] = {
    dimension: dict(enumerate(classes)) for dimension, classes in CLASSES.items()
}
IGNORE_INDEX = -100

# Horizontal mirroring swaps left and right; every other perspective is mirror invariant.
MIRROR_PERSPECTIVE_MAP: dict[str, str] = {
    "front_angle_left": "front_angle_right",
    "front_angle_right": "front_angle_left",
    "back_angle_left": "back_angle_right",
    "back_angle_right": "back_angle_left",
    "left_side": "right_side",
    "right_side": "left_side",
}
# Index permutation of the perspective logits under a mirror: mirrored_logits = logits[:, PERSPECTIVE_MIRROR_PERM].
PERSPECTIVE_MIRROR_PERM: list[int] = [
    CLASS_TO_IDX["perspective"][MIRROR_PERSPECTIVE_MAP.get(name, name)] for name in CLASSES["perspective"]
]

# Relevance rules (eval_utils.relevance_flags): perspective is not scored when the subject is one of these or the
# background is scene_lifestyle (36.3% of train images). predict.py skips flip-TTA when the model is confident of either.
NO_PERSPECTIVE_SUBJECTS: frozenset[str] = frozenset(
    {
        "logo",
        "placeholder",
        "energy_label",
        "infographic",
        "delivery_scope",
        "detail_closeup",
        "product_grouping",
    }
)
NO_PERSPECTIVE_BACKGROUND = "scene_lifestyle"

DECISION_TOKENS: tuple[str, ...] = (
    "<|cls_subject|>",
    "<|cls_background|>",
    "<|cls_perspective|>",
    "<|cls_individuals|>",
    "<|cls_text_classification|>",
    "<|cls_text_language|>",
)

METADATA_FIELDS: tuple[str, ...] = ("product_title", "brand", "product_type", "category", "subcategory")

DEFAULT_MODEL_ID = "swiss-ai/Apertus-v1.5-8B"
SEED = 42
