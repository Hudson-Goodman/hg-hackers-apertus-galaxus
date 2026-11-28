"""Local CPU tests: no Apertus weights needed.

The model tests build a *tiny random instance of the real* ``Apertus1p5ForConditionalGeneration`` (2 decoder
layers, a 5-stage Emu3.5-style vision tokenizer with a 32-entry codebook, pruned LM head), so they exercise the same
classes, module paths and forward signatures as the 8B checkpoint. Data tests read the competition files from
``GALAXUS_DATA_DIR`` and are skipped when it is absent.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.calibrate import apply_calibration, fit_calibration, fit_dimension, log_softmax
from src.constants import CLASS_TO_IDX, CLASSES, DIMENSIONS, IGNORE_INDEX, MIRROR_PERSPECTIVE_MAP, NUM_CLASSES, PERSPECTIVE_MIRROR_PERM
from src.dataset import ApertusJevCollator, GalaxusJevDataset, PromptTemplate, has_text, mirror_targets
from src.eval_utils import build_solution, fast_macro_f1, scored_mask, target_matrix
from src.features import cv_stats, format_user_prompt, mirror_features, neutral_features
from src.image_prep import native_aspect_size, opaque_rgb_on_white, resize_native_aspect
from src.losses import MultiHeadClassificationLoss, class_counts_from_targets
from src.paths import data_dir, load_metric, read_part, read_sample_submission, work_dir

HAS_DATA = (data_dir() / "train.csv").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="competition data not available (set GALAXUS_DATA_DIR)")


# ------------------------------------------------------------------------------------------------------------------
# Fixtures: tiny real-architecture Apertus 1.5 and a tokenizer with its special tokens
# ------------------------------------------------------------------------------------------------------------------

from src.testing import CODEBOOK, IMAGE_TOKEN_ID, IMAGE_TOKEN_OFFSET, FakeTokenizer, tiny_config, tiny_model  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    return FakeTokenizer()


@pytest.fixture(scope="module")
def collator(tokenizer):
    return ApertusJevCollator(tokenizer, PromptTemplate.default(), IMAGE_TOKEN_OFFSET, max_text_tokens=64)


def random_images(sizes, seed=0):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for w, h in sizes]


def tiny_batch(full_model, collator, n=3, targets=None):
    from src.model import find_vision_tokenizer
    from src.vision_codes import VisionCodeEncoder

    encoder = VisionCodeEncoder(find_vision_tokenizer(full_model), "cpu")
    images = random_images([(48, 32), (32, 32), (16, 64)][:n] + [(32, 48)] * max(0, n - 3))
    codes = encoder.encode(images)
    if targets is None:
        targets = [np.array([1, 0, 2, 1, 3, 4]), np.array([0, 2, IGNORE_INDEX, 0, 5, 6]), np.array([12, 1, 9, 1, 0, 0])]
    items = [
        {"image_id": f"img_{i}", "text": f"Product: thing {i}\nBrand: b{i}", "codes": codes[i], "targets": np.asarray(targets[i % len(targets)])}
        for i in range(n)
    ]
    return collator(items)


def model_inputs(batch):
    return {key: batch[key] for key in ("input_ids", "attention_mask", "decision_positions")}


# ------------------------------------------------------------------------------------------------------------------
# Constants and metric
# ------------------------------------------------------------------------------------------------------------------


@needs_data
def test_classes_match_metric():
    metric = load_metric()
    assert tuple(metric.DIMENSIONS) == DIMENSIONS
    for dimension in DIMENSIONS:
        assert CLASSES[dimension] == sorted(metric.VALID_CLASSES[dimension])
    assert sum(NUM_CLASSES.values()) == 41
    assert [NUM_CLASSES[d] for d in DIMENSIONS] == [13, 3, 10, 2, 6, 7]


def test_perspective_mirror_permutation_is_an_involution():
    perm = np.array(PERSPECTIVE_MIRROR_PERM)
    assert sorted(perm.tolist()) == list(range(10))
    assert (perm[perm] == np.arange(10)).all()
    for name, mirrored in MIRROR_PERSPECTIVE_MAP.items():
        assert CLASSES["perspective"][perm[CLASS_TO_IDX["perspective"][name]]] == mirrored


@needs_data
def test_fast_macro_f1_matches_metric():
    metric = load_metric()
    rng = np.random.default_rng(0)
    for dimension in ("subject", "text_language"):
        n, k = 400, NUM_CLASSES[dimension]
        labels = rng.integers(0, k - 2, n)  # two classes never labelled: predicting them must cost F1
        predictions = np.where(rng.random(n) < 0.6, labels, rng.integers(0, k, n))
        solution = pd.DataFrame({"image_id": [f"i{i}" for i in range(n)], **{d: None for d in DIMENSIONS}})
        submission = pd.DataFrame({"image_id": solution.image_id, **{d: CLASSES[d][0] for d in DIMENSIONS}})
        solution[dimension] = [CLASSES[dimension][i] for i in labels]
        submission[dimension] = [CLASSES[dimension][i] for i in predictions]
        expected = metric.evaluate(solution, submission, "image_id")[dimension]["f1_macro"]
        assert fast_macro_f1(labels, predictions, k) == pytest.approx(expected, abs=1e-12)


# ------------------------------------------------------------------------------------------------------------------
# 1. Image preparation
# ------------------------------------------------------------------------------------------------------------------


def test_opaque_rgb_on_white_synthetic_modes():
    rgba = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    rgba.putpixel((4, 4), (255, 0, 0, 255))
    out = opaque_rgb_on_white(rgba)
    assert out.mode == "RGB" and out.getpixel((0, 0)) == (255, 255, 255) and out.getpixel((4, 4)) == (255, 0, 0)
    assert rgba.convert("RGB").getpixel((0, 0)) == (255, 0, 0)  # the naive conversion keeps the hidden colour
    gray = Image.new("L", (5, 3), 128)
    assert opaque_rgb_on_white(gray).getpixel((0, 0)) == (128, 128, 128)
    palette = Image.new("P", (4, 4), 0)
    palette.putpalette([0, 0, 0, 10, 200, 30] + [0] * 762)
    palette.info["transparency"] = 0
    palette.putpixel((1, 1), 1)
    out = opaque_rgb_on_white(palette)
    assert out.getpixel((0, 0)) == (255, 255, 255) and out.getpixel((1, 1)) == (10, 200, 30)
    la = Image.new("LA", (3, 3), (0, 0))
    assert opaque_rgb_on_white(la).getpixel((1, 1)) == (255, 255, 255)


@needs_data
def test_opaque_rgb_on_white_real_transparent_pngs():
    rows = read_part("train")
    checked = 0
    for path in rows.loc[rows.image_path.str.endswith(".png"), "image_file"]:
        with Image.open(path) as image:
            if image.mode != "RGBA":
                continue
            alpha = np.asarray(image.getchannel("A"))
            if not (alpha == 0).any():
                continue
            composited = np.asarray(opaque_rgb_on_white(image))
        transparent = alpha == 0
        assert (composited[transparent] == 255).all()
        checked += 1
        if checked >= 5:
            break
    assert checked >= 3


@needs_data
def test_unusual_real_images_load_and_resize():
    audit_path = work_dir() / "image_audit.json"
    rows = read_part("train").set_index("image_id")
    names = ["img_10703", "img_18535", "img_08491", "img_05242", "img_04921"]  # 1x1, 1x1, 2x2, 16x396, 21x883
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())["train"]
        names += [name.split(".")[0] for _, _, name in audit["tiny_lt32"][:6]]
    for image_id in dict.fromkeys(names):
        if image_id not in rows.index:
            continue
        with Image.open(rows.loc[image_id, "image_file"]) as image:
            rgb = opaque_rgb_on_white(image)
        for target in (384, 512):
            resized = resize_native_aspect(rgb, target)
            width, height = resized.size
            assert width % 16 == 0 and height % 16 == 0 and min(width, height) >= 16
            assert max(width, height) <= 8 * target
            assert (width // 16) * (height // 16) <= 1.3 * (target // 16) ** 2


def test_native_aspect_size_edge_cases():
    assert native_aspect_size(1, 1, 384) == (384, 384)
    assert native_aspect_size(2048, 2048, 384) == (384, 384)
    width, height = native_aspect_size(5000, 3, 384)
    assert height == 16 and width == 8 * 384
    width, height = native_aspect_size(1024, 768, 512)
    assert width % 16 == 0 and height % 16 == 0 and abs(width * height - 512 * 512) / (512 * 512) < 0.05


# ------------------------------------------------------------------------------------------------------------------
# 2. Splits
# ------------------------------------------------------------------------------------------------------------------


@needs_data
def test_splits_grouped_balanced_and_deterministic():
    from src.splits import load_splits, make_folds, rare_class_table, splits_path

    rows = read_part("train")
    product_fold = make_folds(rows, 5, 42)
    assert product_fold == make_folds(rows, 5, 42)
    folds = rows.product_id.map(product_fold).to_numpy()
    for first in range(5):
        for second in range(first + 1, 5):
            assert not set(rows.product_id[folds == first]) & set(rows.product_id[folds == second])
    table, _ = rare_class_table(rows, folds, 5, top=12)
    assert (table.loc["text_language/Dutch"].drop("total") >= 3).all()
    assert (table.loc["text_classification/certification_seal"].drop("total") >= 10).all()
    sizes = np.bincount(folds)
    assert sizes.min() > 0.18 * len(rows) and sizes.max() < 0.22 * len(rows)
    if splits_path().exists():
        assert load_splits()["product_fold"] == product_fold


# ------------------------------------------------------------------------------------------------------------------
# 3. Label masking
# ------------------------------------------------------------------------------------------------------------------


@needs_data
def test_label_masking_matches_scoring_rules():
    rows = read_part("train")
    dataset = GalaxusJevDataset(rows)
    targets = dataset.targets
    solution = build_solution(rows)
    for column, dimension in enumerate(DIMENSIONS):
        unscored = (rows[f"{dimension}_source"] != "human") | (rows[f"{dimension}_relevant"] != "true")
        assert (targets[unscored.to_numpy(), column] == IGNORE_INDEX).all()
        scored = ~unscored.to_numpy()
        expected = [CLASS_TO_IDX[dimension][label] for label in rows.loc[scored, dimension]]
        assert (targets[scored, column] == expected).all()
        assert solution[dimension].isna().to_numpy().tolist() == unscored.tolist()
    model_cells = sum(int((rows[f"{d}_source"] == "model").sum()) for d in DIMENSIONS)
    assert model_cells > 10000  # about a fifth of the cells are prelabels, none of them reach the loss


# ------------------------------------------------------------------------------------------------------------------
# 4. Smart mirroring and metadata dropout
# ------------------------------------------------------------------------------------------------------------------


def labelled_row(**values):
    row = {"image_id": "img_x", "product_id": "p", "product_title": "T", "brand": "B", "product_type": "PT", "category": "C", "subcategory": "S"}
    defaults = {"subject": "full_product", "background": "white", "perspective": "front_angle_left", "individuals": "none", "text_classification": "none", "text_language": "none"}
    defaults.update(values)
    for dimension, value in defaults.items():
        row[dimension] = value
        row[f"{dimension}_source"] = "human"
        row[f"{dimension}_relevant"] = "true"
    return row


def test_mirror_targets_swap_and_text_masking():
    for name, mirrored_name in MIRROR_PERSPECTIVE_MAP.items():
        row = labelled_row(perspective=name)
        targets = target_matrix(pd.DataFrame([row]))[0]
        mirrored = mirror_targets(targets, row)
        assert CLASSES["perspective"][mirrored[2]] == mirrored_name
        assert (mirrored[[0, 1, 3, 4, 5]] == targets[[0, 1, 3, 4, 5]]).all()
    row = labelled_row(perspective="left_side", text_classification="promotional_text", text_language="German")
    mirrored = mirror_targets(target_matrix(pd.DataFrame([row]))[0], row)
    assert mirrored[4] == IGNORE_INDEX and mirrored[5] == IGNORE_INDEX and CLASSES["perspective"][mirrored[2]] == "right_side"
    row = labelled_row(perspective="right_side", text_language="English")  # product text only, no overlay
    assert has_text(row)
    mirrored = mirror_targets(target_matrix(pd.DataFrame([row]))[0], row)
    assert mirrored[4] == IGNORE_INDEX and mirrored[5] == IGNORE_INDEX


def test_mirror_features_swap_edges_and_drop_ocr():
    features = neutral_features()
    features.update(edge_touch_left=0.7, edge_touch_right=0.1, ocr_done=True, ocr_text="Hallo", ocr_box_count=3)
    mirrored = mirror_features(features)
    assert mirrored["edge_touch_left"] == 0.1 and mirrored["edge_touch_right"] == 0.7
    assert mirrored["ocr_text"] == "" and not mirrored["ocr_done"]
    assert "OCR: not available" in format_user_prompt(labelled_row(), mirrored)
    assert features["edge_touch_left"] == 0.7  # the original is untouched


@needs_data
def test_dataset_mirroring_counts_and_targets():
    rows = read_part("train").head(3000)
    features = {image_id: neutral_features() for image_id in rows.image_id}
    dataset = GalaxusJevDataset(rows, features=features, train=True, augment_mirror="lr")
    perspective_scored = scored_mask(rows, "perspective") & rows.perspective.isin(MIRROR_PERSPECTIVE_MAP.keys())
    mirrored = [example for example in dataset.examples if example.mirrored]
    assert len(mirrored) == int(perspective_scored.sum())
    for example in mirrored[:200]:
        record = dataset.records[example.row_index]
        item = dataset[dataset.examples.index(example)]
        assert item["key"].endswith("#m")
        assert CLASSES["perspective"][item["targets"][2]] == MIRROR_PERSPECTIVE_MAP[record["perspective"]]
        if has_text(record):
            assert item["targets"][4] == IGNORE_INDEX and item["targets"][5] == IGNORE_INDEX
        else:
            assert (item["targets"][[4, 5]] == dataset.targets[example.row_index][[4, 5]]).all()


def test_metadata_dropout_is_random_but_reproducible():
    rows = pd.DataFrame([labelled_row(perspective="top_down") | {"image_id": f"i{i}"} for i in range(200)])
    always = GalaxusJevDataset(rows, train=True, metadata_dropout_prob=1.0, include_cv=False, include_ocr=False)
    assert all(always[i]["text"] == "Product: unknown" for i in range(20))
    never = GalaxusJevDataset(rows, train=True, metadata_dropout_prob=0.0, include_cv=False, include_ocr=False)
    assert all("Brand: B" in never[i]["text"] for i in range(20))
    some = GalaxusJevDataset(rows, train=True, metadata_dropout_prob=0.15, include_cv=False, include_ocr=False)
    texts = [some[i]["text"] for i in range(200)]
    assert texts == [some[i]["text"] for i in range(200)]
    dropped_brand = sum("Brand:" not in text for text in texts) / 200
    assert 0.05 < dropped_brand < 0.3
    some.set_epoch(1)
    assert texts != [some[i]["text"] for i in range(200)]
    evaluation = GalaxusJevDataset(rows, train=False, metadata_dropout_prob=1.0, include_cv=False, include_ocr=False)
    assert "Brand: B" in evaluation[0]["text"]


# ------------------------------------------------------------------------------------------------------------------
# Features and prompt
# ------------------------------------------------------------------------------------------------------------------


def test_cv_stats_white_border_and_edge_contact():
    canvas = Image.new("RGB", (200, 100), (255, 255, 255))
    canvas.paste((0, 0, 0), (80, 30, 120, 70))
    info = {"orig_w": 200, "orig_h": 100, "had_alpha": False, "alpha_transparent_frac": 0.0}
    stats = cv_stats(canvas, info)
    assert stats["border_white_frac_250"] == 1.0 and stats["edge_touch_left"] == 0.0 and stats["border_rgb_std"] == 0.0
    canvas.paste((0, 0, 0), (0, 30, 40, 70))
    stats = cv_stats(canvas, info)
    assert stats["edge_touch_left"] == pytest.approx(0.4) and stats["edge_touch_right"] == 0.0
    grey = cv_stats(Image.new("RGB", (50, 50), (240, 240, 240)), info | {"orig_w": 50, "orig_h": 50})
    assert grey["border_white_frac_250"] == 0.0 and grey["border_luma_median"] == pytest.approx(240, abs=0.5)
    tiny = cv_stats(Image.new("RGB", (1, 1), (10, 10, 10)), info | {"orig_w": 1, "orig_h": 1})
    assert tiny["edge_touch_top"] == 1.0


def test_prompt_is_deterministic_and_complete():
    features = neutral_features() | {"orig_w": 800, "orig_h": 600, "aspect_ratio": 800 / 600, "ocr_done": True, "ocr_box_count": 2, "ocr_text": "Nährwerte | Energie", "ocr_has_nutrition_kw": True, "ocr_nutrient_concepts": 2}
    row = labelled_row()
    text = format_user_prompt(row, features)
    assert text == format_user_prompt(row, features)
    lines = text.split("\n")
    assert lines[0] == "Product: T" and lines[3] == "Category: C / S"
    assert lines[4].startswith("Image facts: 800x600 px") and lines[5].startswith("OCR: 2 text boxes")
    assert format_user_prompt(row, features, include_cv=False, include_ocr=False).count("\n") == 3
    assert "Brand" not in format_user_prompt(row, features, drop_metadata={"brand"})


# ------------------------------------------------------------------------------------------------------------------
# Collator layout
# ------------------------------------------------------------------------------------------------------------------


def test_collator_layout_matches_official_processor_expansion(tokenizer, collator):
    from transformers.models.apertus1p5.processing_apertus1p5 import Apertus1p5Processor

    fake_processor = SimpleNamespace(
        image_token="<|image|>", boi_token="<|img_start|>", eoi_token="<|img_end|>", image_wrapper_token="<|img_token_start|>", eol_token="<|img_end_of_row|>"
    )
    for grid_h, grid_w in ((2, 3), (1, 1), (4, 1), (24, 24)):
        expanded = Apertus1p5Processor.replace_image_token(fake_processor, {"image_grids": [[grid_h, grid_w]]}, 0)
        text = "Product: x"
        official = tokenizer.encode(collator.template.prefix + expanded + text + collator.template.suffix)
        codes = np.random.default_rng(grid_h * grid_w).integers(0, CODEBOOK, (grid_h, grid_w))
        ours, decision, _ = collator.sequence(codes, tokenizer.encode(text))
        placeholder = np.array(official) == IMAGE_TOKEN_ID
        substituted = np.array(official)
        substituted[placeholder] = codes.reshape(-1) + IMAGE_TOKEN_OFFSET
        assert placeholder.sum() == grid_h * grid_w
        assert (ours[:-6] == substituted).all()
        assert (decision == np.arange(len(ours) - 6, len(ours))).all()


def test_collator_batch_padding_and_positions(collator):
    items = [
        {"image_id": "a", "text": "short", "codes": np.zeros((2, 2), int), "targets": np.zeros(6, int)},
        {"image_id": "b", "text": "a much longer product text " * 3, "codes": np.ones((3, 5), int), "targets": np.full(6, IGNORE_INDEX)},
    ]
    batch = collator(items)
    assert batch["input_ids"].shape[1] % 8 == 0
    for row in range(2):
        length = int(batch["attention_mask"][row].sum())
        assert (batch["attention_mask"][row, :length] == 1).all() and (batch["attention_mask"][row, length:] == 0).all()
        assert batch["decision_positions"][row].tolist() == list(range(length - 6, length))
    assert batch["targets"].shape == (2, 6)


# ------------------------------------------------------------------------------------------------------------------
# 5. Model: tiny real Apertus 1.5
# ------------------------------------------------------------------------------------------------------------------


def test_code_path_equals_official_pixel_path(collator, tokenizer):
    from src.model import find_text_backbone, find_vision_tokenizer
    from src.vision_codes import VisionCodeEncoder, pixels_from_pil

    full = tiny_model()
    encoder = VisionCodeEncoder(find_vision_tokenizer(full), "cpu")
    for image in random_images([(48, 32), (16, 80)], seed=3):
        codes = encoder.encode([image])[0]
        text_ids = tokenizer.encode("Product: lamp")
        ours, _, _ = collator.sequence(codes, text_ids)
        official = ours.copy()
        image_positions = (ours >= IMAGE_TOKEN_OFFSET) & (ours < IMAGE_TOKEN_OFFSET + CODEBOOK)
        official[image_positions] = IMAGE_TOKEN_ID
        assert image_positions.sum() == codes.size
        with torch.no_grad():
            pixel_path = full.model(
                input_ids=torch.from_numpy(official)[None],
                pixel_values=pixels_from_pil(image)[None],
                image_sizes=torch.tensor([[image.height, image.width]]),
            ).last_hidden_state
            code_path = find_text_backbone(full)(input_ids=torch.from_numpy(ours)[None]).last_hidden_state
        assert torch.equal(pixel_path, code_path)


def test_vision_tokenizer_kept_in_float32():
    from transformers import Apertus1p5ForConditionalGeneration

    from src.model import ensure_vision_tokenizer_fp32, find_vision_tokenizer

    half = Apertus1p5ForConditionalGeneration._from_config(tiny_config(), dtype=torch.bfloat16)
    assert next(find_vision_tokenizer(half).parameters()).dtype == torch.bfloat16  # a naive cast breaks it ...
    ensure_vision_tokenizer_fp32(half)  # ... the loader restores and asserts float32
    assert {p.dtype for p in find_vision_tokenizer(half).parameters()} == {torch.float32}
    assert next(half.model.language_model.parameters()).dtype == torch.bfloat16


def test_from_pretrained_loader_picks_sdpa_for_the_decoder_only(tmp_path):
    """The real loading path (from_pretrained, not the tiny-random shortcut) on a saved tiny Apertus 1.5.

    Regression for the first GPU job: attn_implementation="sdpa" applies to every sub-model and the Emu3.5 vision
    tokenizer has no SDPA dispatch, so from_pretrained raised before any weights were used.
    """
    from src.model import find_vision_tokenizer, load_full_model

    tiny_model().save_pretrained(tmp_path)
    full = load_full_model(str(tmp_path), dtype=torch.bfloat16, device="cpu")
    assert type(full).__name__ == "Apertus1p5ForConditionalGeneration" and not full.training
    assert full.config.text_config._attn_implementation == "sdpa"  # fast attention where the decoder supports it
    assert full.config.vision_tokenizer_config._attn_implementation == "eager"
    assert {p.dtype for p in find_vision_tokenizer(full).parameters()} == {torch.float32}
    assert next(full.model.language_model.parameters()).dtype == torch.bfloat16
    with pytest.raises(RuntimeError, match="does not support an attention implementation"):
        load_full_model(str(tmp_path), dtype=torch.bfloat16, device="cpu", attn_implementation="sdpa")


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_jev_forward_backward_shapes_masking_and_gradients(collator, tokenizer, gradient_checkpointing):
    from src.model import build_jev_model

    full = tiny_model()
    jev = build_jev_model(full, tokenizer=tokenizer, lora_r=4, lora_alpha=8, lora_dropout=0.0, gradient_checkpointing=gradient_checkpointing)
    jev.train()
    batch = tiny_batch(full, collator)
    targets = batch["targets"].clone()
    targets[:, DIMENSIONS.index("text_language")] = IGNORE_INDEX  # a whole dimension masked in this batch
    logits = jev(**model_inputs(batch))
    assert [tuple(logits[d].shape) for d in DIMENSIONS] == [(3, 13), (3, 3), (3, 10), (3, 2), (3, 6), (3, 7)]
    assert all(logits[d].dtype == torch.float32 for d in DIMENSIONS)
    loss, parts = MultiHeadClassificationLoss("ce")(logits, targets)
    assert torch.isfinite(loss) and parts["text_language"] == 0.0
    loss.backward()
    named = dict(jev.named_parameters())
    lora_b = [p for n, p in named.items() if "lora_B" in n]
    assert lora_b and all(p.grad is not None and p.grad.abs().sum() > 0 for p in lora_b)
    assert jev.decision_embeddings.grad is not None and jev.decision_embeddings.grad.abs().sum() > 0
    for dimension in DIMENSIONS[:-1]:
        assert jev.heads[dimension][-1].weight.grad.abs().sum() > 0
    assert jev.heads["text_language"][-1].weight.grad.abs().sum() == 0  # fully masked: no signal, no crash
    frozen = [p for n, p in named.items() if "lora_" not in n and not n.startswith(("heads.", "decision_embeddings", "aux_proj"))]
    assert all(not p.requires_grad for p in frozen)
    assert full.lm_head.calls == 0
    with pytest.raises(RuntimeError):
        full.lm_head(torch.zeros(1, 64))


def test_save_and_reload_is_bit_identical(collator, tokenizer, tmp_path):
    from src.model import JevifiedApertusModel, build_jev_model, find_text_backbone, strip_for_classification

    full = tiny_model(seed=0)
    jev = build_jev_model(full, tokenizer=tokenizer, lora_r=4, lora_alpha=8, lora_dropout=0.0, gradient_checkpointing=False, config={"image_size": 384})
    torch.manual_seed(1)
    with torch.no_grad():
        for name, parameter in jev.named_parameters():
            if "lora_B" in name or name.startswith("heads."):
                parameter.add_(torch.randn_like(parameter) * 0.05)
    jev.eval()
    batch = tiny_batch(full, collator)
    with torch.no_grad():
        before = jev(**model_inputs(batch))
    jev.save_pretrained(tmp_path / "ckpt", extra_config={"note": "test"})
    assert {path.name for path in (tmp_path / "ckpt").iterdir()} == {"adapter", "jev_heads.safetensors", "jev_config.json"}

    fresh = tiny_model(seed=0)
    backbone = find_text_backbone(fresh)
    strip_for_classification(fresh)
    reloaded = JevifiedApertusModel.from_pretrained(tmp_path / "ckpt", backbone).eval()
    with torch.no_grad():
        after = reloaded(**model_inputs(batch))
    for dimension in DIMENSIONS:
        assert torch.equal(before[dimension], after[dimension]), dimension
    merged = reloaded.backbone.merge_and_unload()
    reloaded.backbone = merged
    with torch.no_grad():
        merged_logits = reloaded(**model_inputs(batch))
    for dimension in DIMENSIONS:
        torch.testing.assert_close(before[dimension], merged_logits[dimension], atol=1e-5, rtol=1e-5)
    config = json.loads((tmp_path / "ckpt" / "jev_config.json").read_text())
    assert config["image_size"] == 384 and config["classes"] == CLASSES and config["note"] == "test"


def test_aux_soft_tokens_reach_the_decoder(tokenizer):
    from src.model import build_jev_model

    full = tiny_model()
    collator = ApertusJevCollator(tokenizer, PromptTemplate.default(), IMAGE_TOKEN_OFFSET, n_aux_slots=2)
    jev = build_jev_model(full, tokenizer=tokenizer, lora_r=4, gradient_checkpointing=False, aux_dim=12).eval()
    codes = np.zeros((2, 2), dtype=np.int64)
    rng = np.random.default_rng(0)
    items = [{"image_id": "a", "text": "x", "codes": codes, "targets": np.zeros(6, int), "aux": rng.normal(size=(2, 12)).astype(np.float32)} for _ in range(2)]
    batch = collator(items)
    with torch.no_grad():
        logits = jev(**model_inputs(batch), aux_positions=batch["aux_positions"], aux=batch["aux"])
    assert not torch.equal(logits["subject"][0], logits["subject"][1])


# ------------------------------------------------------------------------------------------------------------------
# Losses
# ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("loss_type", ["ce", "weighted_ce", "logit_adjusted", "focal"])
def test_losses_finite_masked_and_differentiable(loss_type):
    torch.manual_seed(0)
    targets = np.stack([np.random.default_rng(i).integers(0, NUM_CLASSES[d], 64) for i, d in enumerate(DIMENSIONS)], 1)
    counts = class_counts_from_targets(targets)
    criterion = MultiHeadClassificationLoss(loss_type, counts)
    logits = {d: torch.randn(8, NUM_CLASSES[d], requires_grad=True) for d in DIMENSIONS}
    batch_targets = torch.from_numpy(targets[:8]).clone()
    batch_targets[:, 0] = IGNORE_INDEX
    loss, parts = criterion(logits, batch_targets)
    loss.backward()
    assert torch.isfinite(loss) and parts["subject"] == 0.0
    assert logits["background"].grad.abs().sum() > 0
    if loss_type == "ce":
        expected = sum(torch.nn.functional.cross_entropy(logits[d], batch_targets[:, i]) for i, d in enumerate(DIMENSIONS) if i) / 6
        torch.testing.assert_close(loss, expected)


def test_weighted_ce_weights_are_normalised():
    counts = {d: np.arange(1, NUM_CLASSES[d] + 1, dtype=float) * 10 for d in DIMENSIONS}
    criterion = MultiHeadClassificationLoss("weighted_ce", counts, gamma=0.5)
    for dimension in DIMENSIONS:
        weights = getattr(criterion, f"class_weights_{dimension}")
        prior = torch.tensor(counts[dimension] / counts[dimension].sum(), dtype=torch.float32)
        assert float((weights * prior).sum()) == pytest.approx(1.0, abs=1e-5)
        assert weights[0] > weights[-1]


# ------------------------------------------------------------------------------------------------------------------
# 6. Calibration and submission
# ------------------------------------------------------------------------------------------------------------------


def test_calibration_improves_macro_f1_on_imbalanced_logits():
    rng = np.random.default_rng(0)
    n = 1500
    labels = rng.choice(3, n, p=[0.85, 0.12, 0.03])
    logits = rng.normal(0, 1, (n, 3))
    logits[np.arange(n), labels] += 1.2
    logits[:, 0] += 2.5  # a model strongly biased towards the frequent class
    fitted = fit_dimension(logits, labels, prior=np.bincount(labels, minlength=3) / n)
    assert fitted["f1_after"] >= fitted["f1_before"] + 0.05
    scores = log_softmax(logits)
    grid = np.round(np.arange(-1, 6, 0.1), 2)
    brute = max(fast_macro_f1(labels, (scores + np.array([0, b1, b2])).argmax(1), 3) for b1 in grid for b2 in grid)
    assert fitted["f1_after"] >= brute - 0.005  # coordinate ascent reaches the grid optimum
    identity = apply_calibration({d: np.zeros((2, NUM_CLASSES[d])) for d in DIMENSIONS}, None)
    assert np.allclose(identity["subject"], log_softmax(np.zeros((2, 13))))
    targets = np.full((n, 6), IGNORE_INDEX)
    targets[:, 1] = labels
    full = fit_calibration({d: (logits if d == "background" else np.zeros((n, NUM_CLASSES[d]))) for d in DIMENSIONS}, targets, {d: np.ones(NUM_CLASSES[d]) / NUM_CLASSES[d] for d in DIMENSIONS})
    assert set(full) == {"background"} and set(full["background"]["bias"]) == set(CLASSES["background"])


@needs_data
def test_submission_builder_matches_sample_and_metric_checks():
    from src.eval_utils import predictions_frame
    from src.predict import build_submission, validate_submission

    sample = read_sample_submission()
    dev = read_part("dev")
    rng = np.random.default_rng(0)
    predicted = predictions_frame(dev.image_id, {d: rng.normal(size=(len(dev), NUM_CLASSES[d])) for d in DIMENSIONS})
    submission = build_submission(sample, [predicted.sample(frac=1.0, random_state=0)])  # order must not matter
    assert submission.image_id.tolist() == sample.image_id.tolist()
    assert submission.notna().all().all() and (submission != "").all().all()
    dev_ids = set(dev.image_id)
    final_rows = ~submission.image_id.isin(dev_ids)
    assert (submission[final_rows].reset_index(drop=True) == sample[final_rows].reset_index(drop=True)).all().all()
    merged = submission.set_index("image_id").loc[predicted.image_id].reset_index()
    assert (merged[list(DIMENSIONS)].to_numpy() == predicted[list(DIMENSIONS)].to_numpy()).all()
    metric = load_metric()
    metric._check_columns(submission, "image_id")
    metric._check_row_ids(sample, submission, "image_id")
    metric._check_classes(submission.set_index("image_id")[list(DIMENSIONS)])
    broken = submission.copy()
    broken.loc[0, "text_language"] = "None"
    with pytest.raises(AssertionError):
        validate_submission(broken, sample)
    shuffled = submission.sample(frac=1.0, random_state=1)
    with pytest.raises(AssertionError):
        validate_submission(shuffled, sample)


@needs_data
def test_relevance_rules_reproduce_train_flags():
    from src.eval_utils import relevance_flags

    rows = read_part("train")
    computed = pd.DataFrame(
        [relevance_flags({d: r[d] for d in DIMENSIONS}, {d: r[f"{d}_source"] for d in DIMENSIONS}) for r in rows.to_dict("records")]
    )
    for dimension in DIMENSIONS:
        assert (computed[dimension].to_numpy() == (rows[f"{dimension}_relevant"] == "true").to_numpy()).all(), dimension


def test_pseudo_labels_respect_threshold_and_relevance():
    from src.pseudo_labels import pseudo_label_frame

    logits = {d: np.zeros((2, NUM_CLASSES[d])) for d in DIMENSIONS}
    logits["subject"][0, CLASS_TO_IDX["subject"]["logo"]] = 20.0  # confident logo: background etc. not relevant
    logits["background"][0, 0] = 20.0
    logits["background"][1, 0] = 20.0
    frame = pseudo_label_frame(["a", "b"], logits, 0.9)
    assert frame.loc[0, "subject"] == "logo" and frame.loc[0, "background"] == ""
    assert frame.loc[1, "background"] == CLASSES["background"][0] and frame.loc[1, "subject"] == ""


# ==================================================================================================================
# Phase A
# ==================================================================================================================

from src.heads import HEAD_REGISTRY  # noqa: E402

HEAD_TYPES = ["linear", "mlp", "cross_dim", "cosine"]


def perturb_trainables(jev, seed=1, scale=0.05):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, parameter in jev.named_parameters():
            if "lora_B" in name or name.startswith("heads."):
                parameter.add_(torch.randn_like(parameter) * scale)


# ---------------------------------------------------------------- A1: head registry, semantic init


def test_head_registry_has_the_four_builtin_heads():
    assert set(HEAD_TYPES) <= set(HEAD_REGISTRY)
    from src.heads import build_head, get_head_class

    assert get_head_class("src.heads:CosineHead") is HEAD_REGISTRY["cosine"]
    with pytest.raises(ValueError):
        build_head("nope", 16)


@pytest.mark.parametrize("head_type", HEAD_TYPES)
def test_heads_shapes_gradients_and_bit_identical_reload(collator, tokenizer, tmp_path, head_type):
    from src.model import JevifiedApertusModel, build_jev_model, find_text_backbone, strip_for_classification

    full = tiny_model(seed=0)
    kwargs = {"mixer_dim": 16, "num_heads": 2} if head_type == "cross_dim" else {}
    jev = build_jev_model(full, tokenizer=tokenizer, lora_r=4, lora_alpha=8, lora_dropout=0.0, gradient_checkpointing=False, head_type=head_type, head_kwargs=kwargs)
    perturb_trainables(jev)  # also makes the zero-initialised cross_dim output projection non-zero
    jev.train()
    batch = tiny_batch(full, collator)
    logits = jev(**model_inputs(batch))
    assert {d: tuple(logits[d].shape) for d in DIMENSIONS} == {d: (3, NUM_CLASSES[d]) for d in DIMENSIONS}
    assert all(logits[d].dtype == torch.float32 for d in DIMENSIONS)
    loss, _ = MultiHeadClassificationLoss("ce")(logits, batch["targets"])
    loss.backward()
    head_parameters = dict(jev.heads.named_parameters())
    without_grad = [name for name, p in head_parameters.items() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not without_grad, without_grad
    assert full.lm_head.calls == 0

    jev.eval()
    with torch.no_grad():
        before = jev(**model_inputs(batch))
    jev.save_pretrained(tmp_path / "ckpt")
    config = json.loads((tmp_path / "ckpt" / "jev_config.json").read_text())
    assert config["head_type"] == head_type and config["head_kwargs"] == kwargs
    fresh = tiny_model(seed=0)
    backbone = find_text_backbone(fresh)
    strip_for_classification(fresh)
    reloaded = JevifiedApertusModel.from_pretrained(tmp_path / "ckpt", backbone).eval()
    with torch.no_grad():
        after = reloaded(**model_inputs(batch))
    for dimension in DIMENSIONS:
        assert torch.equal(before[dimension], after[dimension]), dimension


def test_cross_dim_head_starts_as_linear_and_then_mixes_dimensions():
    from src.heads import CrossDimHead, LinearHead

    torch.manual_seed(0)
    head = CrossDimHead(32, dropout=0.0, mixer_dim=16, num_heads=2).eval()
    linear = LinearHead(32, dropout=0.0).eval()
    linear.load_state_dict({k: v for k, v in head.state_dict().items() if not k.startswith("mixer.")})
    states = torch.randn(4, 6, 32)
    with torch.no_grad():
        start = head(states)
        assert all(torch.equal(start[d], linear(states)[d]) for d in DIMENSIONS)  # zero-init: identical to linear
        head.mixer.up.weight.normal_(std=0.1)
        changed = states.clone()
        changed[:, DIMENSIONS.index("text_language")] += torch.randn(4, 32)  # only the text_language slot changes
        assert not torch.allclose(head(states)["subject"], head(changed)["subject"])  # subject now sees it
        assert torch.equal(linear(states)["subject"], linear(changed)["subject"])  # the linear head cannot


def test_semantic_head_init_reads_lm_head_before_the_guard(collator, tokenizer):
    from src.heads import semantic_class_vectors
    from src.model import LMHeadGuard, build_jev_model

    full = tiny_model(seed=0)
    expected = semantic_class_vectors(full.lm_head.weight.detach().clone(), tokenizer)
    reference = build_jev_model(tiny_model(seed=0), tokenizer=tokenizer, lora_r=4, gradient_checkpointing=False)
    jev = build_jev_model(full, tokenizer=tokenizer, lora_r=4, gradient_checkpointing=False, semantic_head_init=True)
    assert isinstance(full.lm_head, LMHeadGuard) and full.lm_head.calls == 0
    for dimension in DIMENSIONS:
        layer = jev.heads[dimension][-1]
        cosine = torch.nn.functional.cosine_similarity(layer.weight.detach(), expected[dimension], dim=1)
        assert (cosine > 0.9999).all(), dimension
        assert torch.equal(layer.bias, torch.zeros_like(layer.bias))
        default_norm = reference.heads[dimension][-1].weight.norm(dim=1).mean()
        torch.testing.assert_close(layer.weight.norm(dim=1), default_norm.expand(NUM_CLASSES[dimension]), rtol=1e-4, atol=1e-6)
    assert not torch.allclose(jev.heads["subject"][-1].weight, reference.heads["subject"][-1].weight)
    jev.train()
    batch = tiny_batch(full, collator)
    loss, _ = MultiHeadClassificationLoss("ce")(jev(**model_inputs(batch)), batch["targets"])
    loss.backward()
    assert full.lm_head.calls == 0

    # a pruned LM head: ids past its rows are ignored (no IndexError), classes without a valid id keep their init
    weight = tiny_model(seed=0).lm_head.weight.detach()
    pruned = semantic_class_vectors(weight[:100], tokenizer)
    ids = [i for i in dict.fromkeys(tokenizer.encode("Dutch") + tokenizer.encode(" Dutch")) if i < 100]
    manual = torch.nn.functional.normalize(weight[ids].float().mean(0), dim=0)
    torch.testing.assert_close(pruned["text_language"][CLASS_TO_IDX["text_language"]["Dutch"]], manual)
    from src.heads import LinearHead

    head = LinearHead(64)
    untouched = head.state_dict()["subject.2.weight"].clone()
    assert head.init_from_class_vectors(semantic_class_vectors(weight[:30], tokenizer)) == 0  # every id >= 30
    assert torch.equal(head.state_dict()["subject.2.weight"], untouched)


# ---------------------------------------------------------------- A2: DINOv2 aux encoder, cache, predict parity


@pytest.mark.parametrize("registers", [0, 4])
@pytest.mark.parametrize("n_tokens", [1, 5, 17])
def test_aux_encoder_skips_registers_and_pools_the_patch_grid(registers, n_tokens):
    from src.model import AuxImageEncoder
    from src.testing import tiny_aux_model

    model = tiny_aux_model(num_register_tokens=registers, image_size=64, patch_size=8)
    encoder = AuxImageEncoder(model=model, n_tokens=n_tokens, device="cpu", image_size=64)
    images = random_images([(64, 64), (40, 80)], seed=5)
    tokens = encoder(images)
    assert tokens.shape == (2, n_tokens, 32) and tokens.dtype == torch.float32
    with torch.no_grad():
        hidden = model(pixel_values=encoder.pixels(images)).last_hidden_state
    assert hidden.shape[1] == 1 + registers + 64
    torch.testing.assert_close(tokens[:, 0], hidden[:, 0].half().float())
    if n_tokens > 1:
        cells = int((n_tokens - 1) ** 0.5)
        grid = hidden[:, 1 + registers :].reshape(2, 8, 8, 32).permute(0, 3, 1, 2)
        pooled = torch.nn.functional.adaptive_avg_pool2d(grid, cells).flatten(2).transpose(1, 2)
        torch.testing.assert_close(tokens[:, 1:], pooled.half().float())


def test_aux_encoder_without_cls_and_layout_errors():
    from src.model import AuxImageEncoder
    from src.testing import tiny_aux_model

    encoder = AuxImageEncoder(model=tiny_aux_model(num_register_tokens=0, image_size=32), n_tokens=5, device="cpu", image_size=32)
    patches_only = torch.randn(2, 16, 32)  # SigLIP-style: no CLS, no registers
    pooled = torch.randn(2, 32)
    tokens = encoder.tokens(patches_only, grid_hw=(4, 4), pooled=pooled)
    torch.testing.assert_close(tokens[:, 0], pooled.half().float())
    tokens = encoder.tokens(patches_only, grid_hw=(4, 4))
    torch.testing.assert_close(tokens[:, 0], patches_only.mean(1).half().float())
    with pytest.raises(RuntimeError):
        encoder.tokens(torch.randn(2, 19, 32), grid_hw=(4, 4))  # 3 extra tokens: neither CLS nor 0 registers
    with pytest.raises(ValueError):
        AuxImageEncoder(model=tiny_aux_model(), n_tokens=3, device="cpu")


def synthetic_rows(tmp_path, n=5):
    """Image files of odd sizes and modes on disk plus catalog rows (no competition data needed)."""
    rng = np.random.default_rng(0)
    records = []
    for index, (width, height) in enumerate([(96, 64), (64, 64), (40, 120), (130, 50), (64, 96), (80, 80)][:n]):
        path = tmp_path / f"img_{index}.{'png' if index % 2 else 'jpg'}"
        image = Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
        if index % 2:
            image = image.convert("RGBA")
        image.save(path)
        records.append({"image_id": f"img_{index}", "image_file": str(path), "product_title": f"thing {index}", "brand": "Acme", "product_type": "T", "category": "C", "subcategory": "S"})
    return pd.DataFrame(records)


def test_aux_cache_roundtrip_with_mirror_keys(tmp_path):
    from src.aux_cache import AuxCache, compute_aux_features
    from src.model import AuxImageEncoder
    from src.vision_codes import jobs_for_rows

    rows = synthetic_rows(tmp_path, 3)
    encoder = AuxImageEncoder("dummy-aux", 5, device="cpu")
    features = compute_aux_features(encoder, jobs_for_rows(rows, "all"), workers=0, batch_size=2)
    assert len(features) == 6 and features["img_0"].dtype == np.float16 and features["img_0"].shape == (5, 32)
    assert not np.array_equal(features["img_0"], features["img_0#m"])
    AuxCache(features, {"model_id": "dummy-aux"}).save(tmp_path / "aux.npz")
    loaded = AuxCache.load(tmp_path / "aux.npz")
    assert set(loaded.keys()) == set(features) and all(np.array_equal(loaded[k], features[k]) for k in features)
    again = encoder([Image.open(rows.image_file[0])]).numpy()[0]  # on-the-fly == cached (float16-exact)
    from src.image_prep import aux_image

    assert np.array_equal(encoder([aux_image(rows.image_file[0], encoder.image_size)]).numpy()[0], features["img_0"].astype(np.float32))
    assert again.shape == (5, 32)


def build_parity_setup(tmp_path, tokenizer, aux=True):
    from src.aux_cache import compute_aux_features
    from src.model import AuxImageEncoder, build_jev_model, find_vision_tokenizer
    from src.vision_codes import VisionCodeEncoder, build_code_cache, jobs_for_rows

    rows = synthetic_rows(tmp_path)
    full = tiny_model(seed=0)
    code_encoder = VisionCodeEncoder(find_vision_tokenizer(full), "cpu")
    aux_encoder = AuxImageEncoder("dummy-aux", 5, device="cpu") if aux else None
    config = {"image_size": 64, "include_cv": True, "include_ocr": False, "aux_encoder": "dummy-aux" if aux else None, "aux_tokens": 5 if aux else 0, "aux_image_size": aux_encoder.image_size if aux else None}
    jev = build_jev_model(full, tokenizer=tokenizer, lora_r=4, gradient_checkpointing=False, aux_dim=aux_encoder.dim if aux else 0, keep_vision_tokenizer=True, config=config)
    perturb_trainables(jev)
    jev.eval()
    collator = ApertusJevCollator(tokenizer, PromptTemplate.default(), IMAGE_TOKEN_OFFSET, n_aux_slots=5 if aux else 0)
    jobs = jobs_for_rows(rows, "all")
    codes = build_code_cache(code_encoder, jobs, 64, workers=0)
    aux_features = compute_aux_features(aux_encoder, jobs, workers=0, batch_size=4) if aux else None
    return rows, jev, collator, code_encoder, aux_encoder, config, codes, aux_features


def test_predict_matches_train_logits_with_aux_encoder(tmp_path, tokenizer):
    """predict.py's on-the-fly path (decode, CV, codes, DINOv2 soft tokens) == train.py's cached path."""
    from src.features import extract_features
    from src.predict import predict_part
    from src.train import collect_logits

    rows, jev, collator, code_encoder, aux_encoder, config, codes, aux_features = build_parity_setup(tmp_path, tokenizer)
    features = {row.image_id: extract_features(row.image_file, with_ocr=False) for row in rows.itertuples()}
    dataset = GalaxusJevDataset(rows, features=features, codes=codes, include_cv=True, include_ocr=False, aux_features=aux_features)
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, collate_fn=collator)
    _, train_logits, _ = collect_logits(jev, loader, "cpu")

    predicted, stats = predict_part(jev, collator, code_encoder, rows, config, "cpu", batch_size=2, chunk_size=3, workers=0, aux_encoder=aux_encoder)
    for dimension in DIMENSIONS:
        torch.testing.assert_close(torch.from_numpy(predicted[dimension]), torch.from_numpy(train_logits[dimension]), atol=1e-5, rtol=1e-5)
    assert "aux_s" in stats and stats["images"] == len(rows)

    from src.aux_cache import AuxCache

    cached, _ = predict_part(jev, collator, code_encoder, rows, config, "cpu", batch_size=2, chunk_size=3, workers=0, flip_tta=True, aux_cache=AuxCache(aux_features))
    torch.testing.assert_close(torch.from_numpy(cached["perspective_no_tta"]), torch.from_numpy(train_logits["perspective"]), atol=1e-5, rtol=1e-5)
    tta, stats = predict_part(jev, collator, code_encoder, rows, config, "cpu", batch_size=2, chunk_size=3, workers=0, flip_tta=True, aux_encoder=aux_encoder)
    assert stats["tta_images"] == len(rows)
    np.testing.assert_allclose(tta["perspective"], cached["perspective"], atol=1e-5)
    with pytest.raises(ValueError):
        predict_part(jev, collator, code_encoder, rows, config, "cpu", workers=0)  # the soft tokens cannot be skipped


def test_build_collator_reads_aux_slots_and_text_budget_from_config():
    from src.dataset import DEFAULT_MAX_TEXT_TOKENS
    from src.predict import build_collator
    from src.testing import FakeProcessor

    collator = build_collator(FakeProcessor(), {"image_token_offset": IMAGE_TOKEN_OFFSET, "aux_encoder": "dummy-aux", "aux_tokens": 17})
    assert collator.n_aux_slots == 17 and collator.max_text_tokens == DEFAULT_MAX_TEXT_TOKENS
    assert build_collator(FakeProcessor(), {"image_token_offset": IMAGE_TOKEN_OFFSET, "aux_tokens": 17}).n_aux_slots == 0


def test_ocr_gpu_path_matches_worker_ocr(tmp_path, tokenizer, monkeypatch):
    """--ocr-gpu (CV in the workers, OCR in the main process) gives exactly the worker-OCR prompts and logits."""
    import src.features as features_module
    from src.predict import predict_part

    class FakeOCR:
        def __call__(self, array, use_cls=False):
            return [[[[0, 0], [20, 0], [20, 8], [0, 8]], f"Inhalt {int(array.mean())} Gramm", 0.9]], None

    engine = FakeOCR()
    monkeypatch.setattr(features_module, "get_ocr_engine", lambda *args, **kwargs: engine)
    rows, jev, collator, code_encoder, _, config, _, _ = build_parity_setup(tmp_path, tokenizer, aux=False)
    config = {**config, "include_ocr": True}
    workers_path, stats_workers = predict_part(jev, collator, code_encoder, rows, config, "cpu", batch_size=2, chunk_size=3, workers=0)
    main_path, stats_main = predict_part(jev, collator, code_encoder, rows, config, "cpu", batch_size=2, chunk_size=3, workers=0, ocr_engine=engine)
    assert stats_main["ocr_in_main_process"] and not stats_workers["ocr_in_main_process"]
    for dimension in DIMENSIONS:
        assert np.array_equal(workers_path[dimension], main_path[dimension]), dimension


# ---------------------------------------------------------------- A3: effective counts, irrelevant human labels, prompt


def test_effective_class_counts_follow_repeats_and_mirrors():
    rows = pd.DataFrame(
        [labelled_row(perspective="front_head_on") | {"image_id": f"f{i}"} for i in range(20)]
        + [labelled_row(perspective="left_side", subject="logo") | {"image_id": "rare"}]
        + [labelled_row(perspective="left_side", text_language="German") | {"image_id": "text"}]
    )
    rows.loc[rows.image_id == "rare", [f"{d}_relevant" for d in ("background", "perspective", "individuals", "text_classification")]] = "false"
    dataset = GalaxusJevDataset(rows, train=True, augment_mirror="lr", rare_repeat_target=4, max_repeats=3, include_cv=False, include_ocr=False)
    repeats = {dataset.records[e.row_index]["image_id"]: 0 for e in dataset.examples}
    for example in dataset.examples:
        repeats[dataset.records[example.row_index]["image_id"]] += 0 if example.mirrored else 1
    assert repeats["rare"] == 3  # logo is the rarest class: shown 3x per epoch
    effective = dataset.effective_class_counts(smoothing=0.0)
    raw = class_counts_from_targets(dataset.targets, smoothing=0.0)
    subject = CLASS_TO_IDX["subject"]
    assert raw["subject"][subject["logo"]] == 1 and effective["subject"][subject["logo"]] == 3
    perspective = CLASS_TO_IDX["perspective"]
    # "text" is left_side (relevant) and shown once + mirrored once (as right_side); "rare" has perspective masked
    assert effective["perspective"][perspective["left_side"]] == repeats["text"]
    assert effective["perspective"][perspective["right_side"]] == 1
    language = CLASS_TO_IDX["text_language"]
    assert effective["text_language"][language["German"]] == repeats["text"]  # the mirrored copy's text is masked
    manual = {d: np.zeros(NUM_CLASSES[d]) for d in DIMENSIONS}
    for example in dataset.examples:
        for column, dimension in enumerate(DIMENSIONS):
            value = dataset[dataset.examples.index(example)]["targets"][column]
            if value != IGNORE_INDEX:
                manual[dimension][value] += 1
    assert all(np.array_equal(manual[d], effective[d]) for d in DIMENSIONS)


def test_irrelevant_human_labels_train_with_weight_but_never_score():
    from src.eval_utils import training_targets_and_weights

    rows = pd.DataFrame([labelled_row(perspective="top_down") | {"image_id": f"i{i}"} for i in range(3)])
    rows.loc[1, "background_relevant"] = "false"  # human label, not relevant
    rows.loc[2, "background_source"] = "model"  # prelabel
    rows.loc[2, "background_relevant"] = "false"
    column = DIMENSIONS.index("background")
    targets, weights = training_targets_and_weights(rows)
    assert targets[1, column] == IGNORE_INDEX and weights[1, column] == 0
    targets, weights = training_targets_and_weights(rows, include_irrelevant_human=True, irrelevant_weight=0.5)
    assert targets[1, column] == CLASS_TO_IDX["background"]["white"] and weights[1, column] == 0.5
    assert targets[0, column] != IGNORE_INDEX and weights[0, column] == 1.0
    assert targets[2, column] == IGNORE_INDEX and weights[2, column] == 0.0  # model prelabels: never
    train_set = GalaxusJevDataset(rows, train=True, include_irrelevant_human=True, irrelevant_weight=0.5, include_cv=False, include_ocr=False)
    assert train_set[1]["weights"][column] == 0.5 and train_set[1]["targets"][column] != IGNORE_INDEX
    val_set = GalaxusJevDataset(rows, train=False, include_irrelevant_human=True, include_cv=False, include_ocr=False)
    assert "weights" not in val_set[1] and val_set[1]["targets"][column] == IGNORE_INDEX
    assert (val_set.targets == target_matrix(rows)).all()
    solution = build_solution(rows)  # what evaluate() scores: human and relevant only
    assert solution.loc[0, "background"] == "white" and solution.loc[1, "background"] is None and solution.loc[2, "background"] is None

    logits = {d: torch.randn(3, NUM_CLASSES[d], requires_grad=True) for d in DIMENSIONS}
    criterion = MultiHeadClassificationLoss("ce")
    plain, _ = criterion(logits, torch.from_numpy(target_matrix(rows)))
    ones = torch.from_numpy((target_matrix(rows) != IGNORE_INDEX).astype(np.float32))
    torch.testing.assert_close(criterion(logits, torch.from_numpy(target_matrix(rows)), ones)[0], plain)
    weighted, parts = criterion(logits, torch.from_numpy(targets), torch.from_numpy(weights))
    per_cell = torch.nn.functional.cross_entropy(logits["background"][:2], torch.from_numpy(targets[:2, column]), reduction="none")
    assert parts["background"] == pytest.approx(float((per_cell.detach() * torch.tensor([1.0, 0.5])).sum() / 1.5), rel=1e-5)


@needs_data
def test_irrelevant_human_cells_in_train_csv():
    from src.eval_utils import training_targets_and_weights

    rows = read_part("train")
    scored, _ = training_targets_and_weights(rows)
    targets, weights = training_targets_and_weights(rows, include_irrelevant_human=True)
    extra = (targets != IGNORE_INDEX) & (scored == IGNORE_INDEX)
    assert int(extra.sum()) == 1777 and (weights[extra] == 0.5).all()
    assert (scored == target_matrix(rows)).all()


def test_guideline_system_prompt_renders_and_lists_every_class(tokenizer):
    from src.dataset import SYSTEM_PROMPT_GUIDELINE, SYSTEM_PROMPTS
    from src.testing import FakeProcessor

    assert SYSTEM_PROMPTS["guideline"] == SYSTEM_PROMPT_GUIDELINE
    template = PromptTemplate.from_processor(FakeProcessor(), SYSTEM_PROMPT_GUIDELINE)
    assert template.prefix == PromptTemplate.default(SYSTEM_PROMPT_GUIDELINE).prefix
    for dimension in DIMENSIONS:
        assert all(name in SYSTEM_PROMPT_GUIDELINE for name in CLASSES[dimension])
    # about 290 Apertus tokens (measured with the Apertus 1.5 tokenizer, about 4.2 characters per token)
    assert len(SYSTEM_PROMPT_GUIDELINE) < 1300
    collator = ApertusJevCollator(tokenizer, template, IMAGE_TOKEN_OFFSET)
    batch = collator([{"image_id": "a", "text": "Product: x", "codes": np.zeros((2, 2), int), "targets": np.zeros(6, int)}])
    assert batch["decision_positions"][0, -1] == int(batch["attention_mask"][0].sum()) - 1


def test_smart_ocr_snippet_drops_brand_and_number_noise_without_leaking_brand():
    from src.features import format_ocr_line, smart_ocr_snippet

    features = neutral_features() | {
        "ocr_done": True, "ocr_box_count": 6, "ocr_area_frac": 0.2,
        "ocr_text": "ACME | 250 | Nährwerte pro 100 g | 12,5% | A C M E | Voedingswaarde",
        "ocr_full_text": "ACME 250 Nährwerte pro 100 g Zutaten: Wasser, Zucker ACME 12,5% Voedingswaarde 2024",
    }
    snippet = smart_ocr_snippet(features, brand="Acme")
    segments = snippet.split(" | ")
    assert "ACME" not in segments and "A C M E" not in segments  # brand, also with OCR spacing
    assert segments[:3] == ["Nährwerte pro 100 g", "Voedingswaarde", "Zutaten: Wasser, Zucker"]
    assert segments[-3:] == ["250", "12,5%", "2024"]  # letter-free segments last
    assert len(smart_ocr_snippet(features, brand="Acme", max_chars=30)) <= 30
    assert "ACME" in smart_ocr_snippet(features)  # no brand known: nothing filtered
    row = labelled_row(brand="Acme")
    with_brand = format_user_prompt(row, features, include_cv=False)
    assert "Brand: Acme" in with_brand and '"ACME' not in with_brand and "| ACME" not in with_brand
    dropped = format_user_prompt(row, features, include_cv=False, drop_metadata={"brand"})
    assert dropped == format_user_prompt(row | {"brand": ""}, features, include_cv=False)  # the brand leaks nowhere
    assert "ACME" in dropped and format_user_prompt(row, features, include_cv=False, drop_metadata=True).count("Acme") == 0
    assert format_ocr_line(neutral_features()) == "OCR: not available"


# ---------------------------------------------------------------- A5: distillation, ensemble, soup


def test_distillation_loss_masked_finite_and_zero_without_teacher():
    torch.manual_seed(0)
    n = 6
    logits = {d: torch.randn(n, NUM_CLASSES[d], requires_grad=True) for d in DIMENSIONS}
    teacher = {d: torch.randn(n, NUM_CLASSES[d]) * 2 for d in DIMENSIONS}
    targets = torch.from_numpy(np.stack([np.random.default_rng(i).integers(0, NUM_CLASSES[d], n) for i, d in enumerate(DIMENSIONS)], 1))
    targets[:3] = IGNORE_INDEX  # three rows without human labels
    mask = torch.ones(n, 6, dtype=torch.bool)
    mask[0] = False  # no trusted teacher cell in row 0
    criterion = MultiHeadClassificationLoss("ce", distill_alpha=0.5, distill_temp=2.0)
    plain, _ = MultiHeadClassificationLoss("ce")(logits, targets)
    no_teacher, parts = criterion(logits, targets, teacher_logits=teacher, teacher_mask=torch.zeros(n, 6, dtype=torch.bool))
    torch.testing.assert_close(no_teacher, plain)
    assert parts["kd"] == 0.0
    total, parts = criterion(logits, targets, teacher_logits=teacher, teacher_mask=mask)
    assert torch.isfinite(total) and parts["kd"] > 0
    expected_kd = 0.0
    for dimension in DIMENSIONS:  # KD only on rows 1-2: no human target and a teacher cell
        student = torch.log_softmax(logits[dimension][1:3] / 2, -1)
        target = torch.log_softmax(teacher[dimension][1:3] / 2, -1)
        expected_kd += 4 * (target.exp() * (target - student)).sum(-1).mean() / 6
    torch.testing.assert_close(total, plain + 0.5 * expected_kd)
    total.backward()
    grad = logits["subject"].grad
    assert grad[1:3].abs().sum() > 0 and grad[0].abs().sum() == 0  # row 0: no human label, no teacher
    flat = torch.cat([teacher[d] for d in DIMENSIONS], 1)
    same, _ = criterion(logits, targets, teacher_logits=flat, teacher_mask=mask)
    torch.testing.assert_close(same, total)
    identical = {d: logits[d].detach().clone() for d in DIMENSIONS}
    _, parts = criterion(logits, targets, teacher_logits=identical, teacher_mask=mask)
    assert parts["kd"] == pytest.approx(0.0, abs=1e-6)
    blended, _ = MultiHeadClassificationLoss("ce", distill_alpha=0.5, distill_on_human=True)(logits, targets, teacher_logits=teacher, teacher_mask=mask)
    assert torch.isfinite(blended)


def test_soft_targets_load_mask_and_mirror(tmp_path):
    from src.calibrate import save_logits
    from src.dataset import LOGIT_OFFSETS, load_soft_targets

    logits = {d: np.zeros((2, NUM_CLASSES[d]), np.float32) for d in DIMENSIONS}
    logits["subject"][0, CLASS_TO_IDX["subject"]["logo"]] = 9.0  # teacher says logo: background etc. not relevant
    logits["perspective"][1, CLASS_TO_IDX["perspective"]["left_side"]] = 9.0
    save_logits(tmp_path / "teacher.npz", ["t0", "t1"], logits)
    soft = load_soft_targets(str(tmp_path / "teacher.npz"))
    assert soft["t0"][1].tolist() == [True, False, False, False, False, True]
    assert soft["t1"][1].all()
    rows = pd.DataFrame([labelled_row(perspective="left_side") | {"image_id": "t1"}])
    rows["perspective_source"] = "model"
    dataset = GalaxusJevDataset(rows, train=True, augment_mirror="all", include_cv=False, include_ocr=False, soft_targets=soft)
    original, mirrored = dataset[0], dataset[1]
    start = LOGIT_OFFSETS[DIMENSIONS.index("perspective")]
    assert original["teacher_logits"][start + CLASS_TO_IDX["perspective"]["left_side"]] == 9.0
    assert mirrored["teacher_logits"][start + CLASS_TO_IDX["perspective"]["right_side"]] == 9.0
    assert mirrored["teacher_mask"].tolist() == [True, True, True, True, False, False]
    batch = ApertusJevCollator(FakeTokenizer(), PromptTemplate.default(), IMAGE_TOKEN_OFFSET)([original | {"codes": np.zeros((2, 2), int)}])
    assert batch["teacher_logits"].shape == (1, 41) and batch["teacher_mask"].dtype == torch.bool


def noisy_models(n=800, seed=0):
    rng = np.random.default_rng(seed)
    targets = np.stack([rng.integers(0, NUM_CLASSES[d], n) for d in DIMENSIONS], 1)
    models = []
    for _ in range(2):
        logits = {}
        for column, dimension in enumerate(DIMENSIONS):
            values = rng.normal(0, 1.0, (n, NUM_CLASSES[dimension]))
            values[np.arange(n), targets[:, column]] += 1.0
            logits[dimension] = values.astype(np.float32)
        models.append(logits)
    return [f"i{i:04d}" for i in range(n)], targets, models


def test_ensemble_aligns_orderings_and_beats_single_models(tmp_path):
    from src.calibrate import load_logits, save_logits
    from src.ensemble import align, blend, parse_weights
    from src.eval_utils import fast_overall

    image_ids, targets, (first, second) = noisy_models()
    order = np.random.default_rng(1).permutation(len(image_ids))
    save_logits(tmp_path / "a.npz", image_ids, first)
    save_logits(tmp_path / "b.npz", [image_ids[i] for i in order], {d: second[d][order] for d in DIMENSIONS})
    loaded = [load_logits(tmp_path / "a.npz"), load_logits(tmp_path / "b.npz")]
    ids, aligned = align([l[0] for l in loaded], [l[1] for l in loaded])
    assert ids == image_ids and all(np.array_equal(aligned[1][d], second[d]) for d in DIMENSIONS)
    singles = [fast_overall(targets, model)["overall"] for model in aligned]
    for mode in ("prob", "logit"):
        ensemble = fast_overall(targets, blend(aligned, mode=mode))["overall"]
        assert ensemble >= max(singles) + 0.02, (mode, ensemble, singles)
    only_first = blend(aligned, parse_weights([1.0, 0.0], 2), mode="logit")
    np.testing.assert_allclose(only_first["subject"], log_softmax(first["subject"]), atol=1e-12)
    per_dimension = parse_weights('{"default": [1, 1], "perspective": [3, 1]}', 2)
    assert per_dimension["subject"].tolist() == [0.5, 0.5] and per_dimension["perspective"].tolist() == [0.75, 0.25]
    with pytest.raises(ValueError):
        align([image_ids, image_ids[:-5]], aligned)
    ids, _ = align([image_ids, image_ids[:-5]], [aligned[0], {d: aligned[1][d][:-5] for d in DIMENSIONS}], allow_subset=True)
    assert ids == image_ids[:-5]


@needs_data
def test_ensemble_cli_writes_a_validated_dev_submission(tmp_path):
    from src.calibrate import save_logits
    from src.ensemble import main as ensemble_main
    from src.predict import validate_submission

    dev_ids = read_part("dev").image_id.tolist()
    rng = np.random.default_rng(0)
    for name, ids in (("a", dev_ids), ("b", dev_ids[::-1])):
        save_logits(tmp_path / f"{name}.npz", ids, {d: rng.normal(size=(len(ids), NUM_CLASSES[d])) for d in DIMENSIONS})
    ensemble_main(["--part", "dev", "--logits", str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--weights", "0.7", "0.3", "--out", str(tmp_path / "ens" / "dev_logits.npz")])
    submission = pd.read_csv(tmp_path / "ens" / "submission.csv", dtype=str, keep_default_na=False)
    validate_submission(submission, read_sample_submission())
    assert (tmp_path / "ens" / "dev_predictions.csv").exists()


def test_soup_concat_is_the_exact_lora_average(collator, tokenizer, tmp_path):
    from src.model import JevifiedApertusModel, build_jev_model, find_text_backbone, strip_for_classification
    from src.soup import soup_checkpoints

    batch = tiny_batch(tiny_model(seed=0), collator)
    for seed in (1, 2):
        jev = build_jev_model(tiny_model(seed=0), tokenizer=tokenizer, lora_r=4, lora_alpha=8, gradient_checkpointing=False, seed=seed)
        perturb_trainables(jev, seed=seed)
        jev.save_pretrained(tmp_path / f"m{seed}")

    def merged(directory):
        fresh = tiny_model(seed=0)
        backbone = find_text_backbone(fresh)
        strip_for_classification(fresh)
        model = JevifiedApertusModel.from_pretrained(directory, backbone).eval()
        model.backbone = model.backbone.merge_and_unload()
        return model

    soup_checkpoints([tmp_path / "m1", tmp_path / "m2"], tmp_path / "soup", [0.5, 0.5])
    models = [merged(tmp_path / name) for name in ("m1", "m2", "soup")]
    weight = lambda model: dict(model.backbone.named_parameters())["layers.0.self_attn.q_proj.weight"]  # noqa: E731
    torch.testing.assert_close(weight(models[2]), (weight(models[0]) + weight(models[1])) / 2, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(models[2].decision_embeddings, (models[0].decision_embeddings + models[1].decision_embeddings) / 2)
    soup_checkpoints([tmp_path / "m1", tmp_path / "m2"], tmp_path / "only1", [1.0, 0.0])
    with torch.no_grad():
        expected, got = models[0](**model_inputs(batch)), merged(tmp_path / "only1")(**model_inputs(batch))
    for dimension in DIMENSIONS:
        torch.testing.assert_close(got[dimension], expected[dimension], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------- repository hygiene


def test_no_competition_data_inside_the_repository():
    from src.paths import REPO_DIR

    forbidden = {".csv", ".parquet", ".npz", ".jpg", ".jpeg", ".png", ".jsonl", ".bin", ".7z", ".zip", ".safetensors"}
    skip = {".git", ".venv", "venv", ".pytest_cache", "__pycache__", "node_modules"}
    found = [
        str(path.relative_to(REPO_DIR))
        for path in REPO_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in forbidden and not skip & set(path.relative_to(REPO_DIR).parts)
    ]
    assert not found, found
    assert not (REPO_DIR / "metric.py").exists() and not (REPO_DIR / "splits.json").exists()


# ---------------------------------------------------------------- Phase B: relevance-gated TTA, single decode, flags


def test_no_perspective_subjects_match_relevance_rules():
    """NO_PERSPECTIVE_SUBJECTS + scene_lifestyle are exactly the labels that make perspective unscored."""
    from src.constants import NO_PERSPECTIVE_BACKGROUND, NO_PERSPECTIVE_SUBJECTS
    from src.eval_utils import relevance_flags

    assert NO_PERSPECTIVE_SUBJECTS < set(CLASSES["subject"]) and NO_PERSPECTIVE_BACKGROUND in CLASSES["background"]
    for subject in CLASSES["subject"]:
        for background in CLASSES["background"]:
            for overlay in ("none", "promotional_text"):
                labels = {"subject": subject, "background": background, "text_classification": overlay}
                expected = subject in NO_PERSPECTIVE_SUBJECTS or background == NO_PERSPECTIVE_BACKGROUND
                assert relevance_flags(labels)["perspective"] is (not expected), (subject, background, overlay)
    if HAS_DATA:  # 36.3% of train images: perspective not scored, and the rule reproduces every flag
        train = read_part("train")
        rule = ((train["subject_source"] == "human") & train["subject"].isin(NO_PERSPECTIVE_SUBJECTS)) | (
            (train["background_source"] == "human") & (train["background"] == NO_PERSPECTIVE_BACKGROUND)
        )
        assert (rule == (train["perspective_relevant"] == "false")).all()
        assert int(rule.sum()) == 4306 and len(train) == 11876


def crafted_logits(subject=None, background=None, perspective=None, strength=12.0):
    """Logits for one image: a confident class where given, uniform (maximally uncertain) elsewhere."""
    wanted = {"subject": subject, "background": background, "perspective": perspective}
    out = {}
    for dimension in DIMENSIONS:
        row = np.zeros(NUM_CLASSES[dimension], dtype=np.float32)
        if wanted.get(dimension):
            row[CLASS_TO_IDX[dimension][wanted[dimension]]] = strength
        out[dimension] = row
    return out


def test_relevance_gated_flip_tta_skips_irrelevant_images(tmp_path, tokenizer, monkeypatch):
    import src.predict as predict_module
    from src.predict import perspective_not_scored, predict_part

    rows, jev, collator, code_encoder, _, config, _, _ = build_parity_setup(tmp_path, tokenizer, aux=False)
    rows = rows.head(3)
    crafted = {
        "img_0": crafted_logits(background="scene_lifestyle", subject="full_product"),  # (a) perspective not scored
        "img_1": crafted_logits(subject="detail_closeup", background="white"),  # (b) perspective not scored
        "img_2": crafted_logits(subject="full_product", background="white"),  # (c) perspective scored
    }
    mirrored_calls = []

    def fake_run_model(model, collator, items, device, batch_size, mirrored=False):
        if mirrored:
            mirrored_calls.append([item["image_id"] for item in items])
            assert all(item["mirror_codes"] is not None for item in items)  # the lazy mirrors were encoded
        return {dimension: np.stack([crafted[item["image_id"]][dimension] for item in items]) for dimension in DIMENSIONS}

    monkeypatch.setattr(predict_module, "run_model", fake_run_model)
    kwargs = dict(device="cpu", batch_size=2, chunk_size=3, workers=0, flip_tta=True, tta_threshold=0.9)
    _, gated = predict_part(jev, collator, code_encoder, rows, config, **kwargs)
    assert gated["tta_images"] == 1 and gated["tta_skipped_irrelevant"] == 2
    assert mirrored_calls == [["img_2"]]
    mirrored_calls.clear()
    _, ungated = predict_part(jev, collator, code_encoder, rows, config, tta_relevance_gate=False, **kwargs)
    assert ungated["tta_images"] == 3 and ungated["tta_skipped_irrelevant"] == 0
    assert mirrored_calls == [["img_0", "img_1", "img_2"]]

    # the subject rule sums the probability of all no-perspective subjects; the threshold is inclusive
    logits = {dimension: np.zeros((3, NUM_CLASSES[dimension])) for dimension in DIMENSIONS}
    for name in ("logo", "placeholder"):  # p = 0.49 each -> 0.98 together
        logits["subject"][0, CLASS_TO_IDX["subject"][name]] = 10.0
    logits["subject"][1, CLASS_TO_IDX["subject"]["logo"]] = 10.0
    logits["subject"][1, CLASS_TO_IDX["subject"]["full_product"]] = 10.0  # 0.5 / 0.5: not confident
    np.testing.assert_array_equal(perspective_not_scored(logits, 0.95), [True, False, False])


def test_single_decode_and_lazy_mirror_are_bit_exact(tmp_path):
    """One decode serves features, tokenizer pixels and aux letterbox; flipped tensors equal the mirrored images.

    Synthetic odd-sized JPEG/PNG files always; 60 random real train images (JPEG and PNG) when the data is present.
    """
    import random

    from src.features import OCR_MAX_SIDE, extract_features
    from src.image_prep import aux_image, aux_rgb_from_pil, letterbox_odd_padding, load_rgb, mirror_letterboxed, prepare_image, prepare_rgb
    from src.vision_codes import pixels_from_pil

    paths = synthetic_rows(tmp_path, 6)["image_file"].tolist()
    sizes = [64]
    if HAS_DATA:
        random.seed(1)
        paths += random.sample(read_part("train")["image_file"].tolist(), 60)
        sizes = [256, 384]
    odd_seen = 0
    for path in paths:
        rgb, info = load_rgb(path, draft_side=OCR_MAX_SIDE)
        for size in sizes:
            pixels = pixels_from_pil(prepare_rgb(rgb, size))
            assert torch.equal(pixels, pixels_from_pil(prepare_image(path, size))), path
            assert torch.equal(torch.flip(pixels, dims=[-1]), pixels_from_pil(prepare_image(path, size, mirrored=True))), path
        letterbox = torch.from_numpy(np.asarray(aux_rgb_from_pil(rgb, 224), dtype=np.uint8).copy())
        assert torch.equal(letterbox, torch.from_numpy(np.asarray(aux_image(path, 224), dtype=np.uint8).copy()))
        odd = letterbox_odd_padding(rgb.width, rgb.height, 224)
        odd_seen += odd
        mirrored = np.asarray(aux_image(path, 224, mirrored=True), dtype=np.uint8)
        assert np.array_equal(mirror_letterboxed(letterbox, odd).numpy(), mirrored), path
        assert np.array_equal(mirror_letterboxed(letterbox.numpy(), odd), mirrored), path
        shared = extract_features(path, with_ocr=False, decoded=(rgb, info))
        alone = extract_features(path, with_ocr=False)
        assert {k: v for k, v in shared.items() if not k.endswith("_ms")} == {k: v for k, v in alone.items() if not k.endswith("_ms")}
    assert odd_seen > 0  # the odd-padding shift was exercised
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    try:
        load_rgb(broken)
    except Exception as error:  # noqa: BLE001
        assert extract_features(broken, with_ocr=False, decoded=error)["error"]  # neutral features, never raises


def test_predict_single_decode_and_aux_batch_size(tmp_path, tokenizer, monkeypatch):
    """Uncached predict decodes every file exactly once (TTA included), still equals train.py's logits, and its
    lazy flip-TTA equals TTA from the training-time mirrored caches; aux_batch_size reaches the aux encoder."""
    import src.image_prep as image_prep_module
    from src.aux_cache import AuxCache
    from src.predict import predict_part
    from src.train import collect_logits
    from src.vision_codes import CodeCache

    rows, jev, collator, code_encoder, aux_encoder, config, codes, aux_features = build_parity_setup(tmp_path, tokenizer)
    from src.features import extract_features

    features = {row.image_id: extract_features(row.image_file, with_ocr=False) for row in rows.itertuples()}
    dataset = GalaxusJevDataset(rows, features=features, codes=codes, include_cv=True, include_ocr=False, aux_features=aux_features)
    _, train_logits, _ = collect_logits(jev, torch.utils.data.DataLoader(dataset, batch_size=2, collate_fn=collator), "cpu")

    decodes = []
    original_open = image_prep_module.open_image

    def counting_open(path, draft_side=None):
        decodes.append(str(path))
        return original_open(path, draft_side)

    monkeypatch.setattr(image_prep_module, "open_image", counting_open)
    batches = []

    class RecordingAux:
        def __init__(self, inner):
            self.inner, self.image_size, self.dim = inner, inner.image_size, inner.dim

        def __call__(self, images):
            batches.append(len(images))
            return self.inner(images)

    kwargs = dict(device="cpu", batch_size=2, chunk_size=5, workers=0, flip_tta=True, tta_relevance_gate=False)
    lazy, stats = predict_part(jev, collator, code_encoder, rows, config, aux_encoder=RecordingAux(aux_encoder), aux_batch_size=2, **kwargs)
    assert sorted(decodes) == sorted(rows["image_file"]) and stats["image_decodes"] == len(rows)  # once per file
    assert stats["mirror_decodes"] == 0 and stats["tta_images"] == len(rows)
    assert batches and max(batches) == 2 and sum(batches) == 2 * len(rows)  # originals + mirrors, in batches of 2
    for dimension in DIMENSIONS:
        expected = train_logits[dimension]
        got = lazy["perspective_no_tta"] if dimension == "perspective" else lazy[dimension]
        torch.testing.assert_close(torch.from_numpy(got), torch.from_numpy(expected), atol=1e-5, rtol=1e-5)

    # reference TTA: mirrored codes and aux tokens straight from the training caches (prepare_image / aux_image mirrored)
    decodes.clear()
    cached, cached_stats = predict_part(
        jev, collator, code_encoder, rows, config, features_cache=features, codes_cache=codes, aux_cache=AuxCache(aux_features), **kwargs
    )
    assert decodes == [] and cached_stats["image_decodes"] == 0  # everything cached: no file is opened
    np.testing.assert_allclose(lazy["perspective"], cached["perspective"], atol=1e-5)

    # originals cached, mirrors not: only the TTA images are decoded again, with identical results
    originals = CodeCache({key: value for key, value in codes.codes.items() if not key.endswith("#m")})
    decodes.clear()
    fallback, fallback_stats = predict_part(jev, collator, code_encoder, rows, config, codes_cache=originals, aux_encoder=aux_encoder, **kwargs)
    assert fallback_stats["mirror_decodes"] == len(rows) and fallback_stats["image_decodes"] == len(rows)  # aux still needs the file
    np.testing.assert_allclose(fallback["perspective"], cached["perspective"], atol=1e-5)

    # without TTA no mirrored input is ever made
    plain, plain_stats = predict_part(jev, collator, code_encoder, rows, config, device="cpu", batch_size=2, chunk_size=5, workers=0, aux_encoder=aux_encoder)
    assert plain_stats["tta_images"] == 0 and plain_stats["mirror_decodes"] == 0
    np.testing.assert_allclose(plain["subject"], train_logits["subject"], atol=1e-5)


def test_best_flags_split_keeps_json_values_whole():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from src.flags import split_flags

    assert split_flags('--head-type cross_dim --head-kwargs {"mixer_dim": 512} --aux-tokens 17') == [
        "--head-type", "cross_dim", "--head-kwargs", '{"mixer_dim": 512}', "--aux-tokens", "17"
    ]
    assert split_flags("--head-kwargs '{\"a\": [1, {\"b\": \"x y}\"}]}' --x 1") == ["--head-kwargs", '{"a": [1, {"b": "x y}"}]}', "--x", "1"]
    assert split_flags("") == [] and split_flags("  --mirror-aug  ") == ["--mirror-aug"]
    with pytest.raises(ValueError):
        split_flags('--head-kwargs {"a": 1')
    repo = Path(__file__).resolve().parents[1]
    assert subprocess.run(["bash", "-n", str(repo / "src/run_ablations.sh")]).returncode == 0
    env = {**os.environ, "PY": sys.executable, "BEST_FLAGS": '--head-type cross_dim --head-kwargs {"mixer_dim": 512}'}
    out = subprocess.run(["bash", "src/run_ablations.sh", "flags"], cwd=repo, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == ["--head-type", "cross_dim", "--head-kwargs", '{"mixer_dim": 512}']


def test_every_run_ablations_flag_exists_in_its_module_parser():
    """Each --flag that run_ablations.sh passes to `$PY -m src.<module>` is an option of that module's real parser.

    Regression for the first GPU job: run1/run2 passed --no-cv-features --no-ocr, which train.py did not define.
    """
    import argparse
    import importlib
    import re
    import sys
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "src/run_ablations.sh").read_text().replace("\\\n", " ")
    flags_by_module: dict[str, set[str]] = {}
    for line in script.splitlines():
        for module, rest in re.findall(r"-m (src\.\w+)(.*)", line):
            flags_by_module.setdefault(module, set()).update(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", rest))
    assert {"src.train", "src.predict", "src.calibrate", "src.vision_codes", "src.aux_cache"} <= set(flags_by_module)

    class Captured(Exception):
        pass

    def capture(self, *args, **kwargs):
        raise Captured(self)

    original = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = capture
    old_argv = sys.argv
    try:
        for module, flags in sorted(flags_by_module.items()):
            if not flags:  # src.flags reads BEST_FLAGS from the environment
                continue
            sys.argv = [module]
            loaded = importlib.import_module(module)
            entry = loaded.parse_args if hasattr(loaded, "parse_args") else loaded.main
            try:
                entry()
            except Captured as captured:
                parser = captured.args[0]
            else:
                raise AssertionError(f"{module} never parsed arguments")
            unknown = sorted(flag for flag in flags if flag not in parser._option_string_actions)
            assert not unknown, f"run_ablations.sh passes {unknown} to {module}, which does not define them"
    finally:
        argparse.ArgumentParser.parse_args = original
        sys.argv = old_argv


# ---------------------------------------------------------------- Phase D: language hint, keyword flags, CV signals


def ocr_features(text: str, **values) -> dict:
    return neutral_features() | {"ocr_done": True, "ocr_box_count": 5, "ocr_area_frac": 0.1, "ocr_full_text": text} | values


def test_ocr_language_hint_detects_target_languages_and_filters_brand_and_tech_terms():
    from src.features import format_ocr_line, language_words, ocr_language_hint

    texts = {
        "German": "Mit natürlichen Zutaten hergestellt, ohne künstliche Farbstoffe. Kühl und trocken lagern.",
        "English": "Made with natural ingredients and no artificial colours. Store in a cool and dry place.",
        "French": "Fabriqué avec des ingrédients naturels, sans colorants artificiels. Conserver au frais et au sec.",
        "Italian": "Prodotto con ingredienti naturali, senza coloranti artificiali. Conservare in luogo fresco e asciutto.",
        "Dutch": "Gemaakt met natuurlijke ingrediënten, zonder kunstmatige kleurstoffen. Koel en droog bewaren.",
        "other": "Wyprodukowano z naturalnych składników, bez sztucznych barwników. Przechowywać w suchym miejscu.",
    }
    for expected, text in texts.items():
        hint = ocr_language_hint(ocr_features(text))
        assert hint["lang_hint"] == expected and hint["lang_conf"] >= 0.85 and hint["lang_top2"] == "", (expected, hint)
        assert f"language hint {expected} " in format_ocr_line(ocr_features(text))
    assert ocr_language_hint(ocr_features("", ocr_text="Gemaakt met natuurlijke | ingrediënten zonder kleurstoffen"))["lang_hint"] == "Dutch"

    # guideline: brand, tech terms, product-line suffixes, numbers, units and dimensions are not language
    tech = "ACME Pro Max USB-C HDMI 4K 65W 230 V 12x24cm 100g 50% Wi-Fi Bluetooth LED Ultra Edition"
    assert language_words(tech, brand="Acme") == []
    assert ocr_language_hint(ocr_features(tech), brand="Acme") == {"lang_hint": "none", "lang_conf": 0.0, "lang_top2": "", "lang_word_count": 0}
    assert "language hint none" in format_ocr_line(ocr_features(tech), brand="Acme")
    assert ocr_language_hint(neutral_features())["lang_hint"] == "none"  # OCR off (and mirrored copies) -> none
    assert ocr_language_hint(mirror_features(ocr_features(texts["Dutch"])))["lang_hint"] == "none"

    # the brand filter needs the brand: with it an English-word brand is branding ("none"), without it English
    branded = ocr_features("Happy Garden Company Happy Garden")
    assert ocr_language_hint(branded, brand="Happy Garden Company")["lang_hint"] == "none"
    assert ocr_language_hint(branded)["lang_hint"] == "English"
    row = labelled_row(brand="Happy Garden Company")
    with_brand = format_user_prompt(row, branded, include_cv=False)
    assert "language hint none" in with_brand
    dropped = format_user_prompt(row, branded, include_cv=False, drop_metadata={"brand"})
    assert "Happy Garden Company" not in dropped.split("\n")[1] and "language hint English" in dropped
    assert dropped == format_user_prompt(row | {"brand": ""}, branded, include_cv=False)  # drop_metadata leaks no brand
    assert format_user_prompt(row, branded, drop_metadata=True) == format_user_prompt(row, branded, drop_metadata=True)


def test_rare_overlay_and_nutrition_signals_match_guidelines():
    from src.features import PROMPT_FLAGS, format_ocr_line, ocr_text_signals

    nutrition = [
        "Je Tagesdosis NRV** Vitamin C 80 mg 100% Zink 10 mg 100% Magnesium 56 mg 15%",  # supplement table, % NRV
        "Tableau nutritionnel pour 2 capsules %AR Vitamine B6 0.42mg 30%",
        "Supplement Facts Serving size 1 scoop",
        "Nährstoffbezugswerte pro Kapsel 120 mg",
        "Durchschnittliche Werte pro 100 g Energie 1620 kJ / 385 kcal",
    ]
    for text in nutrition:
        assert ocr_text_signals(ocr_features(text))["nutrition_kw"], text
    assert ocr_text_signals(ocr_features("", ocr_has_nutrition_kw=True))["nutrition_kw"]  # the cached flag still counts
    not_nutrition = [  # guideline: ingredients lists, allergen notices, energy-only badges are not nutrition labels
        "Zutaten: Wasser, Zucker, Salz. Kann Spuren von Nüssen enthalten.",
        "Ingrédients: farine de blé, sucre, huile de colza",
        "250 kcal",
        "Nur 99 kcal pro Riegel",
    ]
    for text in not_nutrition:
        assert not ocr_text_signals(ocr_features(text))["nutrition_kw"], text

    assert ocr_text_signals(ocr_features("Stiftung Warentest Testsieger sehr gut (1,5)"))["cert_kw"]
    specs = ocr_text_signals(ocr_features("Leistung 2000 W, 230 V, Masse 30 x 40 x 12 cm, 3,5 kg"))
    assert specs["spec_kw"] and specs["spec_count"] >= 4
    food = ocr_text_signals(ocr_features("Nährwerte pro 100 g: Fett 3 g, Zucker 12 g, Inhalt 250 ml"))
    assert food["spec_count"] == 0  # food units belong to nutrition tables, not technical specs
    for features in (neutral_features(), ocr_features(""), ocr_features("Hello world, have a nice day")):
        signals = ocr_text_signals(features)
        assert not any(signals[key] for key in ("nutrition_kw", "cert_kw", "promo_kw", "spec_kw")) and signals["spec_count"] == 0

    assert [key for key, _ in PROMPT_FLAGS] == ["cert_kw", "spec_kw"]  # promo_kw failed the keep/drop gate
    line = format_ocr_line(ocr_features("Stiftung Warentest Testsieger 2000 W 230 V NEU"))
    assert line.endswith('"Stiftung Warentest Testsieger 2000 W 230 V NEU"')
    assert ", signals certification words, technical measurements:" in line and "promo" not in line
    assert "signals" not in format_ocr_line(ocr_features("Hello world, have a nice day"))
    assert "nutrition table keywords yes" in format_ocr_line(ocr_features(nutrition[0]))


def test_new_cv_stats_single_decode_and_mirror_parity(tmp_path):
    from PIL import ImageOps

    from src.features import (
        CV_COLUMNS, FEATURE_COLUMNS, extract_features, extract_frame, format_cv_line, load_features, update_cv_columns,
    )
    from src.image_prep import load_rgb

    info = {"orig_w": 300, "orig_h": 420, "had_alpha": False, "alpha_transparent_frac": 0.0}
    label = Image.new("RGB", (300, 420), "white")  # an EU energy label: A..G bars, green on top, growing to the right
    colours = [(0, 150, 64), (80, 175, 50), (190, 215, 40), (255, 240, 0), (250, 180, 0), (240, 100, 30), (230, 30, 40)]
    for index, colour in enumerate(colours):
        label.paste(colour, (20, 40 + 50 * index, 120 + 25 * index, 80 + 50 * index))
    stats = cv_stats(label, info)
    assert stats["energy_bar_score"] >= 4
    assert cv_stats(label.transpose(Image.Transpose.FLIP_TOP_BOTTOM), info)["energy_bar_score"] <= 2  # red on top
    mirrored = cv_stats(ImageOps.mirror(label), info)
    assert all(mirrored[key] == stats[key] for key in ("energy_bar_score", "fg_component_count", "fg_area_frac"))
    assert cv_stats(Image.new("RGB", (200, 200), (30, 160, 60)), info)["energy_bar_score"] <= 1  # one green area

    canvas = Image.new("RGB", (400, 200), "white")
    canvas.paste((20, 20, 20), (30, 50, 150, 170))
    one = cv_stats(canvas, info)
    canvas.paste((90, 90, 90), (250, 50, 370, 170))
    two = cv_stats(canvas, info)
    assert (one["fg_component_count"], two["fg_component_count"]) == (1, 2) and two["fg_area_frac"] > one["fg_area_frac"]
    assert cv_stats(Image.new("RGB", (64, 64), "white"), info)["fg_component_count"] == 0
    text = format_cv_line(two)
    assert "energy-label colour bars 0/5, objects 2 (" in text
    features = neutral_features() | two
    assert {key: mirror_features(features)[key] for key in CV_COLUMNS[-3:]} == {key: features[key] for key in CV_COLUMNS[-3:]}

    # --update-cv-only: new CV columns merged in, OCR columns untouched, existing CV columns verified bit-identical
    rows = synthetic_rows(tmp_path, 4)
    full = extract_frame(rows, with_ocr=False, workers=1, progress=False)
    old = full.drop(columns=["energy_bar_score", "fg_component_count", "fg_area_frac"]).assign(ocr_text="CACHED OCR", ocr_box_count=7)
    path = tmp_path / "features_part.parquet"
    old.to_parquet(path, index=False)
    merged = update_cv_columns("part", workers=1, rows=rows, path=path)
    assert list(merged.columns) == ["image_id", *FEATURE_COLUMNS, "error", "cv_ms", "ocr_ms"]
    assert (merged["ocr_text"] == "CACHED OCR").all() and (merged["ocr_box_count"] == 7).all()
    for column in CV_COLUMNS:
        assert np.array_equal(merged[column].to_numpy(), full[column].to_numpy()), column
    assert (tmp_path / "features_part.pre_cv_update.parquet").exists()
    broken = old.assign(border_rgb_std=old["border_rgb_std"] + 1e-9)
    broken.to_parquet(path, index=False)
    with pytest.raises(RuntimeError, match="differs from the cache"):
        update_cv_columns("part", workers=1, rows=rows, path=path)
    assert pd.read_parquet(path).equals(broken)  # nothing written

    if HAS_DATA:  # runtime (one decode, as predict.py) == the updated cache, for random real train images
        cache = load_features("train")
        assert all(column in cache for column in CV_COLUMNS), "run python -m src.features --update-cv-only"
        sample = read_part("train").sample(40, random_state=3)
        for row in sample.itertuples():
            rgb, image_info = load_rgb(row.image_file)
            runtime = extract_features(row.image_file, with_ocr=False, decoded=(rgb, image_info))
            for column in CV_COLUMNS:
                assert runtime[column] == cache.at[row.image_id, column], (row.image_id, column)


def test_predict_default_batch_size_and_ocr_config(tmp_path, monkeypatch):
    import argparse

    import src.predict as predict_module
    from src.features import OCR_MAX_SIDE, PROMPT_VERSION
    from src.train import PROMPT_CONFIG_KEYS

    class Captured(Exception):
        pass

    def capture(self, *args, **kwargs):
        raise Captured(self)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(Captured) as captured:
        predict_module.main()
    parser = captured.value.args[0]
    monkeypatch.undo()
    args = parser.parse_args(["--checkpoint", "x", "--part", "dev"])
    assert args.batch_size == 1 and args.allow_tf32 is False and args.tta_relevance_gate is True
    assert args.ocr_max_side is None and args.ocr_gpu is False
    assert parser.parse_args(["--checkpoint", "x", "--part", "dev", "--batch-size", "4"]).batch_size == 4
    assert {"ocr_max_side", "prompt_version"} <= set(PROMPT_CONFIG_KEYS) and OCR_MAX_SIDE == 1280 and PROMPT_VERSION == 2

    calls = []
    monkeypatch.setattr(predict_module, "extract_features", lambda path, **kwargs: calls.append(kwargs) or neutral_features())
    rows = synthetic_rows(tmp_path, 1)
    for config, expected in (({"image_size": 64}, OCR_MAX_SIDE), ({"image_size": 64, "ocr_max_side": 768}, 768)):
        predict_module.InferenceItems(rows, config, with_mirror=False)[0]
        assert calls[-1]["ocr_max_side"] == expected


# ------------------------------------------------------------------------------------------------------------------
# Phase E: pod bootstrap sync order, orientation seam, multi-GPU safety, benchmark keys, RunPod knobs
# ------------------------------------------------------------------------------------------------------------------


def _bucket_pulls(script: str) -> list[tuple[str, str]]:
    """(bucket prefix, full command) of every `hf buckets sync "hf://buckets/$BUCKET/<prefix>" <local>` pull."""
    import re

    text = script.replace("\\\n", " ")
    return [(match.group(1), match.group(0)) for match in re.finditer(r'hf buckets sync "hf://buckets/\$BUCKET/(\w+)"[^\n]*', text)]


def test_hf_pod_setup_and_runpod_setup_sync_inputs_after_work(tmp_path):
    """inputs/ (canonical features + splits) is pulled after work/, and the work/ pull never brings those files.

    Regression: Stage 1 persisted its 26-column features into work/, which the old order (inputs, then work) let
    overwrite Phase D's 29-column files on the next pod. Download mtimes are "now", so sync alone cannot fix a
    same-size stale copy: the work/ pull must exclude the canonical files.
    """
    import os
    import subprocess
    from pathlib import Path

    from huggingface_hub._buckets import FilterMatcher

    src = Path(__file__).resolve().parents[1] / "src"
    for name in ("hf_pod_setup.sh", "runpod_setup.sh"):
        pulls = _bucket_pulls((src / name).read_text())
        order = [prefix for prefix, _ in pulls]
        assert "work" in order and "inputs" in order, (name, order)
        assert order.index("work") < order.index("inputs"), f"{name}: inputs/ must be pulled after work/ ({order})"
        work_pull = pulls[order.index("work")][1]
        assert '--exclude "features_*.parquet"' in work_pull and '--exclude "splits.json"' in work_pull, (name, work_pull)
    matcher = FilterMatcher(exclude_patterns=["features_*.parquet", "splits.json"])  # the CLI's own matching
    assert not matcher.matches("features_train.parquet") and not matcher.matches("splits.json")
    assert matcher.matches("codes/s256_train.npz") and matcher.matches("runs/r1/val_logits.npz") and matcher.matches("ablations.md")

    # behaviour: `runpod_setup.sh sync` with a logging stub for the hf CLI
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    log = tmp_path / "hf.log"
    (stub_dir / "hf").write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n')
    (stub_dir / "hf").chmod(0o755)
    env = {**os.environ, "PATH": f"{stub_dir}:{os.environ['PATH']}", "BUCKET": "user/bucket", "POD_ROOT": str(tmp_path / "pod")}
    subprocess.run(["bash", str(src / "runpod_setup.sh"), "sync"], check=True, env=env, capture_output=True)
    calls = log.read_text().splitlines()
    sources = [call.split()[2] for call in calls]
    assert sources == ["hf://buckets/user/bucket/code", "hf://buckets/user/bucket/work", "hf://buckets/user/bucket/inputs"]
    assert "--exclude features_*.parquet --exclude splits.json" in calls[1] and "--exclude" not in calls[2]
    assert all(call.split()[3].startswith(str(tmp_path / "pod")) for call in calls)


def test_orient_feature_prompt_and_mirror_parity(tmp_path, monkeypatch):
    import math

    import src.predict as predict_module
    from src.features import ORIENT_COLUMNS, format_orient_line, mirror_orient
    from src.train import resolve_include_orient

    row = labelled_row()
    features = neutral_features()
    before = format_user_prompt(row, features)  # no orient values: every mode gives the unchanged prompt
    for mode in (None, True, False):
        assert format_user_prompt(row, features, include_orient=mode) == before
    assert mirror_orient(features) == {} and mirror_features(features).keys() == features.keys()
    assert format_orient_line({**features, "orient_azimuth": float("nan"), "orient_conf": 0.9}) is None

    oriented = {**features, "orient_azimuth": 315.4, "orient_polar": 12.2, "orient_rotation": 10.0, "orient_conf": 0.871}
    line = "Orientation hint: azimuth 315 deg, polar 12 deg, conf 0.87"
    assert format_orient_line(oriented) == line
    prompt = format_user_prompt(row, oriented).splitlines()
    assert prompt.index(line) == prompt.index(next(p for p in prompt if p.startswith("Image facts"))) + 1  # CV, orient, OCR
    assert prompt[-1].startswith("OCR")
    assert line not in format_user_prompt(row, oriented, include_cv=False)  # auto rides with the CV line
    assert line in format_user_prompt(row, oriented, include_cv=False, include_ocr=False, include_orient=True)
    assert line not in format_user_prompt(row, oriented, include_orient=False)

    mirrored = mirror_features(oriented)  # math: azimuth -> -azimuth, rotation -> -rotation, polar/conf kept
    assert math.isclose(mirrored["orient_azimuth"], 44.6) and mirrored["orient_rotation"] == -10.0
    assert mirrored["orient_polar"] == 12.2 and mirrored["orient_conf"] == 0.871
    assert mirrored["orient_azimuth_mirror"] == 315.4  # the original is kept, never left as the mirrored azimuth
    assert "azimuth 45 deg" in format_user_prompt(row, mirrored)
    twice = mirror_features(mirrored)
    assert all(math.isclose(twice[c], oriented[c]) for c in ORIENT_COLUMNS)
    for azimuth, expected in ((0.0, 0.0), (180.0, 180.0), (90.0, 270.0), (359.9, 0.1)):
        assert math.isclose(mirror_orient({"orient_azimuth": azimuth})["orient_azimuth"], expected, abs_tol=1e-9)

    precomputed = {**oriented, "orient_azimuth_mirror": 50.0, "orient_polar_mirror": 11.0, "orient_conf_mirror": float("nan")}
    mirrored = mirror_features(precomputed)  # the model's own mirrored outputs win, gaps fall back to the math
    assert mirrored["orient_azimuth"] == 50.0 and mirrored["orient_polar"] == 11.0 and mirrored["orient_conf"] == 0.871
    assert mirrored["orient_rotation"] == -10.0
    twice = mirror_features(mirrored)
    assert twice["orient_azimuth"] == 315.4 and twice["orient_polar"] == 12.2 and twice["orient_azimuth_mirror"] == 50.0

    # training dataset: the mirrored copy of a front_angle_left image carries the mirrored azimuth
    rows = pd.DataFrame([labelled_row(image_id="img_o")])
    dataset = GalaxusJevDataset(rows, features={"img_o": oriented}, train=True, augment_mirror="lr", include_orient=True)
    texts = {dataset[i]["mirrored"]: dataset[i]["text"] for i in range(len(dataset))}
    assert "azimuth 315 deg" in texts[False] and "azimuth 45 deg" in texts[True]
    plain = GalaxusJevDataset(rows, features={"img_o": oriented}, train=True, augment_mirror="lr")
    assert all("Orientation" not in plain[i]["text"] for i in range(len(plain)))  # default off: old prompts

    # inference: only checkpoints with include_orient get the line; values can come from --orient-parquet
    monkeypatch.setattr(predict_module, "extract_features", lambda path, **kwargs: neutral_features())
    rows = synthetic_rows(tmp_path, 1)
    cache = {"img_0": {"orient_azimuth": 315.4, "orient_polar": 12.2, "orient_conf": 0.871}}
    item = predict_module.InferenceItems(rows, {"image_size": 64, "include_orient": True}, with_mirror=True, orient_cache=cache)[0]
    assert line in item["text"] and "azimuth 45 deg" in item["mirror_text"]
    item = predict_module.InferenceItems(rows, {"image_size": 64}, with_mirror=True, orient_cache=cache)[0]
    assert "Orientation" not in item["text"] and "Orientation" not in item["mirror_text"]

    assert resolve_include_orient(None, True, 10) is True and resolve_include_orient(None, False, 10) is False
    assert resolve_include_orient(None, True, 0) is False and resolve_include_orient(False, True, 10) is False
    with pytest.raises(SystemExit):
        resolve_include_orient(True, True, 0)


def test_merge_orient_features_validation_backup_and_sign_check(tmp_path):
    from src.features import (
        ORIENT_EXPECTED_AZIMUTH, extract_frame, merge_orient_features, orient_sanity_report, read_orient_parquet,
        update_cv_columns,
    )

    rows = synthetic_rows(tmp_path, 3)
    features = extract_frame(rows, with_ocr=False, workers=1, progress=False)
    path = tmp_path / "features_part.parquet"
    features.to_parquet(path, index=False)
    orient_path = tmp_path / "orient.parquet"
    pd.DataFrame({"image_id": ["img_0", "img_1", "other"], "orient_azimuth": [-45.0, 90.0, 1.0], "orient_conf": [0.9, 0.2, 0.5], "extra": 1}).to_parquet(orient_path)
    orient = read_orient_parquet(orient_path)
    assert orient["orient_azimuth"].tolist() == [315.0, 90.0, 1.0] and "extra" not in orient  # -180..180 normalised
    merged = merge_orient_features("part", orient, path=path)
    assert merged["orient_azimuth"].tolist()[:2] == [315.0, 90.0] and np.isnan(merged["orient_azimuth"].iloc[2])
    reread = pd.read_parquet(path)
    assert reread.drop(columns=["orient_azimuth", "orient_conf"]).equals(features)  # every other column untouched
    assert (tmp_path / "features_part.pre_orient.parquet").exists()
    assert pd.read_parquet(tmp_path / "features_part.pre_orient.parquet").equals(features)
    again = merge_orient_features("part", orient.assign(orient_azimuth=10.0), path=path)  # a re-merge replaces
    assert again["orient_azimuth"].tolist()[:2] == [10.0, 10.0]
    assert pd.read_parquet(tmp_path / "features_part.pre_orient.parquet").equals(features)  # first backup kept
    before = pd.read_parquet(path)
    merge_orient_features("part", orient.assign(image_id=["x", "y", "z"]), path=path)  # no coverage: nothing written
    assert pd.read_parquet(path).equals(before)
    # --update-cv-only keeps merged orient columns (it used to rebuild the frame from FEATURE_COLUMNS only)
    updated = update_cv_columns("part", workers=1, rows=rows, path=path)
    assert updated["orient_azimuth"].tolist()[:2] == [10.0, 10.0]

    for bad, message in (({"orient_polar": [95.0]}, "orient_polar"), ({"orient_conf": [1.5]}, "orient_conf")):
        pd.DataFrame({"image_id": ["a"], "orient_azimuth": [0.0], **bad}).to_parquet(tmp_path / "bad.parquet")
        with pytest.raises(ValueError, match=message):
            read_orient_parquet(tmp_path / "bad.parquet")
    pd.DataFrame({"image_id": ["a", "a"], "orient_azimuth": [0.0, 1.0]}).to_parquet(tmp_path / "dup.parquet")
    with pytest.raises(ValueError, match="duplicated"):
        read_orient_parquet(tmp_path / "dup.parquet")

    # sign-convention check on synthetic labelled rows: negation-consistent vs a model whose front sits at 90 deg
    rng = np.random.default_rng(0)
    classes = [*ORIENT_EXPECTED_AZIMUTH, "top_down"]
    labels = np.repeat(classes, 30)
    azimuth = np.array([ORIENT_EXPECTED_AZIMUTH.get(name, 0) for name in labels]) + rng.normal(0, 10, len(labels))
    joined = pd.DataFrame({"perspective": labels, "perspective_source": "human", "perspective_relevant": "true", "orient_polar": 5.0, "orient_conf": 0.8})
    good = orient_sanity_report(joined.assign(orient_azimuth=azimuth % 360), probe=False)
    assert "consistent**" in good and "NOT" not in good and "left = +90" in good
    flipped = orient_sanity_report(joined.assign(orient_azimuth=(-azimuth) % 360), probe=False)  # other sign: also fine
    assert "NOT" not in flipped and "left = -90" in flipped
    bad = orient_sanity_report(joined.assign(orient_azimuth=(90 - azimuth) % 360), probe=False)
    assert "NOT consistent" in bad


def test_ablation_append_with_lock_writes_valid_jsonl_and_markdown(tmp_path):
    import threading
    import time

    from src.train import ABLATIONS_LOCK, ablations_lock, append_ablation

    def row(index: int) -> dict:
        return {
            "run_name": f"run{index}", "fold": "0", "image_size": 256, "loss": "ce", "include_cv": True, "include_ocr": True,
            "mirror": "lr", "metadata_dropout": 0.15, "epochs": 1, "best": {"overall_f1_macro": 0.5 + index / 1000},
            "tta": {}, "train_minutes": 1.0, "peak_vram_gb": 20.0, "args": {"blob": "x" * 5000},  # long lines
        }

    # the lock is honoured: a writer waits while another process/thread holds it
    blocked = threading.Thread(target=append_ablation, args=(tmp_path, row(999)))
    with ablations_lock(tmp_path):
        blocked.start()
        time.sleep(0.3)
        assert not (tmp_path / "ablations.jsonl").exists(), "append_ablation wrote while the lock was held"
    blocked.join(timeout=10)
    assert (tmp_path / ABLATIONS_LOCK).exists()

    threads = [threading.Thread(target=lambda start=start: [append_ablation(tmp_path, row(start + i)) for i in range(10)]) for start in range(0, 80, 10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    lines = (tmp_path / "ablations.jsonl").read_text().splitlines()
    assert len(lines) == 81 and len({json.loads(line)["run_name"] for line in lines}) == 81  # every line valid JSON
    markdown = (tmp_path / "ablations.md").read_text().splitlines()
    assert markdown[0].startswith("| run |") and markdown[1].startswith("|---") and len(markdown) == 83
    assert sum(line.startswith("| run |") for line in markdown) == 1  # one header, even when runs start together
    assert all(line.startswith("| run") and line.endswith(" |") for line in markdown[2:])


def test_benchmark_apertus_keeps_merged_and_unmerged_keys_distinct(monkeypatch):
    import src.benchmark_apertus as bench

    monkeypatch.setattr(bench, "RESULTS", {"checks": {}, "errors": {}})
    seen = []

    def fake_throughput(jev, collator, codes_by_size, texts, batch_sizes, tokenizer_ips, label):
        seen.append((label, jev.backbone))
        return {f"{label}_256px_bs1": {"decoder_img_per_s": 14.4 if label == "lora_unmerged" else 18.1}}

    class Backbone:
        def merge_and_unload(self):
            return "merged backbone"

    jev = SimpleNamespace(backbone=Backbone())
    monkeypatch.setattr(bench, "inference_throughput", fake_throughput)
    bench.throughput_passes(jev, None, {}, [], [1], {})
    results = bench.RESULTS
    assert results["throughput_unmerged"] == {"lora_unmerged_256px_bs1": {"decoder_img_per_s": 14.4}}
    assert results["throughput_merged"] == {"lora_merged_256px_bs1": {"decoder_img_per_s": 18.1}}
    assert results["checks"][bench.THROUGHPUT_UNMERGED_SECTION]["result"] == results["throughput_unmerged"]
    assert results["checks"][bench.THROUGHPUT_MERGED_SECTION]["result"] == results["throughput_merged"]
    assert bench.THROUGHPUT_MERGED_SECTION == "7. inference throughput"  # the key that held the merged pass before
    assert seen[0][0] == "lora_unmerged" and isinstance(seen[0][1], Backbone) and seen[1] == ("lora_merged", "merged backbone")
    json.dumps(results, default=str)  # serialisable as benchmark_apertus.json

    def failing(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(bench, "inference_throughput", failing)
    bench.throughput_passes(SimpleNamespace(backbone=Backbone()), None, {}, [], [1], {})
    assert bench.RESULTS["throughput_unmerged"] is None and not bench.RESULTS["checks"][bench.THROUGHPUT_UNMERGED_SECTION]["ok"]


def test_run_ablations_batch_accum_and_grad_ckpt_knobs_reach_train(tmp_path):
    """BATCH_SIZE / GRAD_ACCUM / GRAD_CKPT reach every training stage, and train.py's real parser accepts them."""
    import os
    import subprocess
    from pathlib import Path

    from src.train import parse_args

    repo = Path(__file__).resolve().parents[1]
    log = tmp_path / "calls.log"
    stub = tmp_path / "py"
    stub.write_text(f'#!/bin/bash\nprintf "%s\\0" "$@" >> "{log}"\nprintf "\\n" >> "{log}"\n')
    stub.chmod(0o755)

    def train_calls(stage: str, **env) -> list[list[str]]:
        log.write_text("")
        environment = {**os.environ, "PY": str(stub), "GALAXUS_WORK_DIR": str(tmp_path / "work"), "GALAXUS_DATA_DIR": str(tmp_path), **env}
        subprocess.run(["bash", "src/run_ablations.sh", stage], cwd=repo, check=True, env=environment, capture_output=True)
        calls = [record.split("\0") for record in log.read_text().split("\0\n") if record]  # one record per call
        return [call[2:] for call in calls if call[:2] == ["-m", "src.train"]]

    (default,) = train_calls("run1")
    args = parse_args(default)
    assert (args.batch_size, args.grad_accum, args.gradient_checkpointing) == (4, 4, True)
    for stage in ("run1", "run4", "run5", "smoke"):
        for call in train_calls(stage, BATCH_SIZE="8", GRAD_ACCUM="2", GRAD_CKPT="0"):
            args = parse_args(call)
            assert args.batch_size == 8 and args.gradient_checkpointing is False, (stage, call)
            assert args.grad_accum == (1 if stage == "smoke" else 2), (stage, call)


def test_cache_saves_are_atomic(tmp_path, monkeypatch):
    from src.paths import atomic_savez
    from src.vision_codes import CodeCache

    path = tmp_path / "codes" / "s256_train.npz"
    CodeCache({"a": np.ones((2, 3), np.int32)}, {"image_size": 256}).save(path)
    assert CodeCache.load(path)["a"].shape == (2, 3)
    assert [p.name for p in path.parent.iterdir()] == ["s256_train.npz"]  # no temporary file left

    def crash(file, **arrays):  # a crash mid-write must leave the previous cache intact
        Path(file).write_bytes(b"partial")
        raise OSError("disk full")

    from pathlib import Path

    monkeypatch.setattr(np, "savez", crash)
    with pytest.raises(OSError):
        atomic_savez(path, keys=np.array(["b"]))
    monkeypatch.undo()
    assert list(CodeCache.load(path).keys()) == ["a"]
    assert [p.name for p in path.parent.iterdir()] == ["s256_train.npz"]


@needs_data
def test_submission_builder_merges_dev_and_final_predictions():
    """Saturday's merge: dev + final predictions cover every sample_submission row, in the sample's order."""
    from src.eval_utils import predictions_frame
    from src.predict import build_submission, validate_submission

    sample = read_sample_submission()
    dev_ids = set(read_part("dev").image_id)
    final_ids = [image_id for image_id in sample.image_id if image_id not in dev_ids]
    assert len(sample) == 10553 and len(final_ids) == 5292
    rng = np.random.default_rng(1)
    dev = predictions_frame(sorted(dev_ids), {d: rng.normal(size=(len(dev_ids), NUM_CLASSES[d])) for d in DIMENSIONS})
    final = predictions_frame(final_ids, {d: rng.normal(size=(len(final_ids), NUM_CLASSES[d])) for d in DIMENSIONS})
    submission = build_submission(sample, [final.sample(frac=1.0, random_state=0), dev])
    validate_submission(submission, sample)
    indexed = submission.set_index("image_id")
    for frame in (dev, final):
        assert (indexed.loc[frame.image_id, list(DIMENSIONS)].to_numpy() == frame[list(DIMENSIONS)].to_numpy()).all()
    metric = load_metric()
    metric._check_row_ids(sample, submission, "image_id")
    metric._check_classes(indexed[list(DIMENSIONS)])
    assert metric.score(submission.copy(), submission, "image_id") == pytest.approx(1.0)
