"""Train the Jevified Apertus-v1.5-8B classifier (bf16 LoRA + decision slots + six heads) on cached codes.

Every ablation is a flag; each run appends one row to ``<work>/ablations.jsonl`` and ``<work>/ablations.md``.

Examples::

    python -m src.train --fold 0 --image-size 384 --loss ce --no-cv-features --no-ocr --run-name run1_baseline
    python -m src.train --fold 0 --loss logit_adjusted --run-name run2_logit_adjusted
    python -m src.train --fold all --epochs 3 --run-name final_full

Smoke test on a GPU (minutes): ``--limit-train 64 --limit-val 32 --max-steps 10 --eval-every 5``.

Phase A options: ``--head-type {linear,mlp,cross_dim,cosine,pkg.module:Class}`` (+ ``--head-kwargs JSON``,
``--semantic-head-init``), ``--system-prompt guideline``, ``--include-irrelevant-human``, ``--soft-targets-npz``
(knowledge distillation on unverified train cells and unlabelled dev images), ``--aux-encoder`` with a disk cache.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .constants import CLASSES, DEFAULT_MODEL_ID, DIMENSIONS, SEED

MODEL_INPUT_KEYS = ("input_ids", "attention_mask", "decision_positions", "aux_positions", "aux")
PROMPT_CONFIG_KEYS = (
    "image_size", "include_cv", "include_ocr", "system_prompt", "prompt_order", "max_text_tokens", "ocr_max_side",
    "prompt_version", "include_orient",
)


def parse_args(argv=None) -> argparse.Namespace:
    from .dataset import DEFAULT_MAX_TEXT_TOKENS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--fold", default="0", help="validation fold 0-4, or 'all' to train on every train image")
    add("--image-size", type=int, default=384, choices=[256, 320, 384, 448, 512])
    add("--loss", default="ce", choices=["ce", "weighted_ce", "logit_adjusted", "focal"])
    add("--gamma", type=float, default=0.5, help="weighted_ce: weights n_c^-gamma")
    add("--tau", type=float, default=1.0, help="logit_adjusted: tau * log(prior)")
    add("--focal-gamma", type=float, default=2.0)
    add("--label-smoothing", type=float, default=0.0)
    # --use-cv-features/--no-cv-features and --use-ocr/--no-ocr as in plan.md (run_ablations.sh uses --no-cv-features
    # --no-ocr); the second option string generates those, and --no-use-* keeps working
    add("--use-cv-features", "--cv-features", dest="include_cv", action=argparse.BooleanOptionalAction, default=True)
    add("--use-ocr", "--ocr", dest="include_ocr", action=argparse.BooleanOptionalAction, default=True)
    add(
        "--use-orient", "--orient", dest="include_orient", action=argparse.BooleanOptionalAction, default=None,
        help="orientation hint line from orient_* feature columns (src.features --merge-orient); default auto: on "
        "with the CV line when the train features carry orient values. The resolved choice goes into jev_config.json",
    )
    add("--mirror-aug", action=argparse.BooleanOptionalAction, default=True)
    add("--mirror-mode", choices=["lr", "all"], default="lr", help="lr: only left/right perspectives (plan); all: every image")
    add("--metadata-dropout", type=float, default=0.15)
    add("--rare-repeat-target", type=int, default=200, help="repeat rows of rare classes up to this count (0 = off)")
    add("--max-repeats", type=int, default=3)
    add("--epochs", type=float, default=3)
    add("--batch-size", type=int, default=4)
    add("--grad-accum", type=int, default=4)
    add("--lr", type=float, default=2e-4, help="LoRA learning rate")
    add("--head-lr", type=float, default=1e-3, help="heads and decision embeddings")
    add("--weight-decay", type=float, default=0.01)
    add("--warmup-ratio", type=float, default=0.05)
    add("--max-grad-norm", type=float, default=1.0)
    add("--optimizer", choices=["adamw", "adamw8bit"], default="adamw")
    add("--lora-r", type=int, default=32)
    add("--lora-alpha", type=int, default=32)
    add("--lora-dropout", type=float, default=0.05)
    add("--lora-targets", default="q_proj,k_proj,v_proj,o_proj,up_proj,down_proj", help="comma list or all-linear")
    add("--head-type", default="linear", help="linear, mlp, cross_dim, cosine (src/heads.py) or package.module:ClassName")
    add("--head-kwargs", type=json.loads, default={}, help='JSON constructor kwargs of the head, e.g. \'{"mixer_dim": 512}\'')
    add("--semantic-head-init", action=argparse.BooleanOptionalAction, default=False, help="init class rows from the LM head")
    add("--semantic-init-scale", type=float, default=1.0)
    add("--head-dropout", type=float, default=0.1)
    add("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    add("--system-prompt", choices=["short", "long", "guideline"], default="short")
    add("--prompt-order", choices=["image_first", "text_first"], default="image_first")
    add("--max-text-tokens", type=int, default=DEFAULT_MAX_TEXT_TOKENS, help="p99 of the real prompt texts (Apertus tokenizer)")
    add("--include-irrelevant-human", action=argparse.BooleanOptionalAction, default=False, help="train on human labels of non-relevant cells")
    add("--irrelevant-weight", type=float, default=0.5)
    add("--soft-targets-npz", nargs="+", default=None, help="teacher logits (save_logits format, optional mask_<dim>) for KD")
    add("--distill-alpha", type=float, default=0.5)
    add("--distill-temp", type=float, default=2.0)
    add("--distill-on-human", action=argparse.BooleanOptionalAction, default=False, help="also distil on human-labelled cells")
    add("--extra-pseudo-csv", default=None, help="image_id + six class columns (dev pseudo-labels); empty = unlabelled")
    add("--label-overrides-csv", default=None, help="image_id,dimension,suggested_label rows replacing train labels")
    add("--aux-encoder", default=None, help="e.g. facebook/dinov2-with-registers-base: frozen soft tokens read by Apertus")
    add("--aux-tokens", type=int, default=17, help="1, 5 (2x2 grid) or 17 (4x4 grid)")
    add("--eval-every", type=int, default=0, help="optimizer steps between validations (0 = once per epoch)")
    add("--eval-batch-size", type=int, default=16)
    add("--eval-tta", action=argparse.BooleanOptionalAction, default=True, help="score perspective flip-TTA on val at the end")
    add("--model-id", default=DEFAULT_MODEL_ID)
    add("--revision", default=None)
    add("--seed", type=int, default=SEED)
    add("--run-name", default=None)
    add("--max-steps", type=int, default=0)
    add("--limit-train", type=int, default=0)
    add("--limit-val", type=int, default=0)
    add("--workers", type=int, default=4)
    add("--device", default="cuda", help="cuda; cpu only for --model-id tiny-random smoke runs")
    add("--log-every", type=int, default=25)
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pseudo_rows(path: str, image_size: int) -> pd.DataFrame:
    """Dev rows with pseudo-labels as human labels where given (relevance rules applied to the given labels)."""
    from .paths import read_part

    pseudo = pd.read_csv(path, dtype=str, keep_default_na=False)
    dev = read_part("dev").set_index("image_id")
    rows = dev.loc[pseudo["image_id"]].reset_index()
    for dimension in DIMENSIONS:
        values = pseudo[dimension].to_numpy() if dimension in pseudo else np.array([""] * len(pseudo))
        rows[dimension] = values
        rows[f"{dimension}_source"] = np.where(values != "", "human", "model")
        rows[f"{dimension}_relevant"] = np.where(values != "", "true", "false")
    return rows


def cosine_schedule(optimizer, total_steps: int, warmup_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_optimizer(model, args):
    groups = model.trainable_parameter_groups()
    decay_heads = [p for p in groups["heads"] if p.dim() > 1 and p is not model.decision_embeddings]
    no_decay_heads = [p for p in groups["heads"] if not (p.dim() > 1 and p is not model.decision_embeddings)]
    param_groups = [
        {"params": groups["lora"], "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": decay_heads, "lr": args.head_lr, "weight_decay": args.weight_decay},
        {"params": no_decay_heads, "lr": args.head_lr, "weight_decay": 0.0},
    ]
    if args.optimizer == "adamw8bit":
        import bitsandbytes

        return bitsandbytes.optim.AdamW8bit(param_groups, lr=args.lr)
    return torch.optim.AdamW(param_groups, lr=args.lr, fused=torch.cuda.is_available())


@torch.no_grad()
def collect_logits(model, loader, device: str) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    model.eval()
    image_ids, targets = [], []
    logits = {dimension: [] for dimension in DIMENSIONS}
    for batch in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            outputs = model(**{key: value.to(device) for key, value in batch.items() if key in MODEL_INPUT_KEYS})
        for dimension in DIMENSIONS:
            logits[dimension].append(outputs[dimension].float().cpu().numpy())
        image_ids.extend(batch["image_ids"])
        targets.append(batch["targets"].numpy())
    model.train()
    return image_ids, {dimension: np.concatenate(values) for dimension, values in logits.items()}, np.concatenate(targets)


ABLATIONS_LOCK = ".ablations.lock"


@contextlib.contextmanager
def ablations_lock(work_dir: Path):
    """Exclusive advisory lock on ``<work>/.ablations.lock`` for the ablation table writes.

    Several Fold-0 runs can share one work directory, one per GPU (``CUDA_VISIBLE_DEVICES=0 ... &`` on a multi-GPU
    pod). Without the lock, two runs ending together could both write the markdown header or interleave their rows.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    with (work_dir / ABLATIONS_LOCK).open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def append_ablation(work_dir: Path, row: dict) -> None:
    with ablations_lock(work_dir):
        _append_ablation_unlocked(work_dir, row)


def _append_ablation_unlocked(work_dir: Path, row: dict) -> None:
    with (work_dir / "ablations.jsonl").open("a") as handle:
        handle.write(json.dumps(row, default=str) + "\n")
    markdown = work_dir / "ablations.md"
    columns = ["run", "fold", "img", "loss", "cv", "ocr", "mirror", "meta_drop", "epochs", "variant", "overall", "weighted", *[d[:8] for d in DIMENSIONS], "tta_overall", "train_min", "peak_gb"]
    if not markdown.exists():
        markdown.write_text("| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n")
    scores = row.get("best", {})
    values = [
        row["run_name"], row["fold"], row["image_size"], row["loss"], row["include_cv"], row["include_ocr"],
        row["mirror"], row["metadata_dropout"], row["epochs"], row.get("variant", ""),
        f"{scores.get('overall_f1_macro', float('nan')):.4f}", f"{scores.get('overall_f1_weighted', float('nan')):.4f}",
        *[f"{scores.get(f'{d}_f1_macro', float('nan')):.4f}" for d in DIMENSIONS],
        f"{row.get('tta', {}).get('overall_f1_macro', float('nan')):.4f}", f"{row['train_minutes']:.1f}", f"{row['peak_vram_gb']:.1f}",
    ]
    with markdown.open("a") as handle:
        handle.write("| " + " | ".join(str(value) for value in values) + " |\n")


def restore_best(model, directory: Path, device: str) -> None:
    """Load the best adapter, decision embeddings and heads back into the live (training) model."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from .model import ADAPTER_DIR, HEADS_FILE

    heads = load_file(str(directory / HEADS_FILE))
    with torch.no_grad():
        model.decision_embeddings.copy_(heads["decision_embeddings"].to(device))
        model.heads.load_state_dict({k[len("heads."):]: v for k, v in heads.items() if k.startswith("heads.")})
        if model.aux_proj is not None:
            model.aux_proj.load_state_dict({k[len("aux_proj."):]: v for k, v in heads.items() if k.startswith("aux_proj.")})
    adapter_path = directory / ADAPTER_DIR / "adapter_model.safetensors"
    if adapter_path.exists():
        set_peft_model_state_dict(model.backbone, load_file(str(adapter_path), device=str(device)))


def variant_label(args) -> str:
    """The non-default Phase A options of a run, for the ablation table."""
    parts = []
    if args.head_type != "linear" or args.head_kwargs:
        parts.append(f"head={args.head_type}" + (f"{json.dumps(args.head_kwargs, separators=(',', ':'))}" if args.head_kwargs else ""))
    if args.semantic_head_init:
        parts.append("sem_init")
    if args.system_prompt != "short":
        parts.append(f"prompt={args.system_prompt}")
    if args.aux_encoder:
        parts.append(f"aux={args.aux_encoder.split('/')[-1]}x{args.aux_tokens}")
    if args.include_irrelevant_human:
        parts.append(f"irrel={args.irrelevant_weight}")
    if args.soft_targets_npz:
        parts.append(f"kd={args.distill_alpha}@T{args.distill_temp}" + ("+human" if args.distill_on_human else ""))
    if args.rare_repeat_target != 200:
        parts.append(f"repeat={args.rare_repeat_target}")
    if getattr(args, "include_orient", False):
        parts.append("orient")
    return " ".join(parts)


def resolve_include_orient(requested: bool | None, include_cv: bool, orient_images: int) -> bool:
    """``--use-orient`` / ``--no-use-orient`` / auto (None): on with the CV line when train images carry orient values.

    The result is stored in jev_config.json, so predict.py formats exactly the prompts this run trained on.
    """
    if requested is None:
        return bool(include_cv and orient_images)
    if requested and not orient_images:
        raise SystemExit("--use-orient: features_train.parquet has no orient_azimuth values (python -m src.features --merge-orient ...)")
    return bool(requested)


def unlabelled_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows without labels (dev) in the train.csv schema: every cell a non-relevant model prelabel (no CE target)."""
    rows = rows.copy()
    for dimension in DIMENSIONS:
        rows[dimension] = ""
        rows[f"{dimension}_source"] = "model"
        rows[f"{dimension}_relevant"] = "false"
    return rows


def text_length_report(tokenizer, texts: list[str], max_text_tokens: int) -> str:
    lengths = np.array([len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]])
    return (
        f"prompt text tokens over {len(texts)} examples: p50 {np.percentile(lengths, 50):.0f}, p95 {np.percentile(lengths, 95):.0f}, "
        f"max {lengths.max()}; {100 * (lengths > max_text_tokens).mean():.1f}% truncated at --max-text-tokens {max_text_tokens}"
    )


def rare_class_report(raw: dict, effective: dict, top: int = 5) -> str:
    """Raw scored counts vs per-epoch effective counts of the rarest classes (checks there is no double boosting)."""
    ranked = sorted((raw[d][i], d, i) for d in DIMENSIONS for i in range(len(raw[d])) if raw[d][i] > 1)[:top]  # present classes
    lines = ["rarest classes: raw scored count -> effective count per epoch (repeats + mirrors, loss weights)"]
    for count, dimension, index in ranked:
        raw_share = count / raw[dimension].sum()
        effective_share = effective[dimension][index] / effective[dimension].sum()
        lines.append(
            f"  {dimension}/{CLASSES[dimension][index]}: {count - 1:.0f} -> {effective[dimension][index] - 1:.1f} "
            f"(share {100 * raw_share:.2f}% -> {100 * effective_share:.2f}%)"
        )
    return "\n".join(lines)


def main(argv=None) -> None:
    from .calibrate import save_logits
    from .aux_cache import ensure_aux_features
    from .dataset import SYSTEM_PROMPTS, ApertusJevCollator, GalaxusJevDataset, PromptTemplate, apply_label_overrides, load_soft_targets
    from .eval_utils import evaluate, format_report, predictions_frame, summary_row
    from .features import FEATURE_COLUMNS, OCR_MAX_SIDE, PROMPT_VERSION, load_features
    from .losses import MultiHeadClassificationLoss, class_counts_from_targets
    from .model import build_jev_model, find_vision_tokenizer, load_apertus
    from .paths import read_part, work_dir
    from .predict import mirror_back_perspective
    from .splits import load_splits
    from .vision_codes import CodeCache, VisionCodeEncoder, build_code_cache, cache_path, jobs_for_rows

    args = parse_args(argv)
    set_seed(args.seed)
    device = args.device
    on_cuda = device.startswith("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    work = work_dir()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"fold{args.fold}_s{args.image_size}_{args.loss}_{stamp}"
    run_dir = work / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    log_file = (run_dir / "train_log.jsonl").open("a")

    def log(record: dict) -> None:
        log_file.write(json.dumps(record, default=str) + "\n")
        log_file.flush()

    # ---------------------------------------------------------------- data
    rows = read_part("train")
    if args.label_overrides_csv:
        rows = apply_label_overrides(rows, pd.read_csv(args.label_overrides_csv, dtype=str, keep_default_na=False))
    splits = load_splits()
    folds = rows["product_id"].map(splits["product_fold"])
    if args.fold == "all":
        train_rows, val_rows = rows, rows.iloc[:0]
    else:
        train_rows = rows[folds != int(args.fold)].reset_index(drop=True)
        val_rows = rows[folds == int(args.fold)].reset_index(drop=True)
    if args.limit_train:
        train_rows = train_rows.sample(n=min(args.limit_train, len(train_rows)), random_state=args.seed).reset_index(drop=True)
    if args.limit_val:
        val_rows = val_rows.head(args.limit_val)
    parts = ["train"]
    if args.extra_pseudo_csv:
        pseudo = load_pseudo_rows(args.extra_pseudo_csv, args.image_size)
        train_rows = pd.concat([train_rows, pseudo], ignore_index=True)
        parts.append("dev")
    soft_targets = None
    if args.soft_targets_npz:
        soft_targets = load_soft_targets(args.soft_targets_npz)
        dev = read_part("dev")
        new_dev = dev[dev["image_id"].isin(soft_targets.keys()) & ~dev["image_id"].isin(set(train_rows["image_id"]))]
        if args.limit_train:
            new_dev = new_dev.head(args.limit_train)
        if len(new_dev):
            train_rows = pd.concat([train_rows, unlabelled_rows(new_dev)], ignore_index=True)
            if "dev" not in parts:
                parts.append("dev")
        covered = int(train_rows["image_id"].isin(soft_targets.keys()).sum())
        print(f"distillation: {len(soft_targets)} teacher images, {covered} of {len(train_rows)} training rows covered ({len(new_dev)} unlabelled dev rows added)")
    features = None
    orient_images = 0
    if args.include_cv or args.include_ocr or args.include_orient:
        features = {}
        for part in parts:
            frame = load_features(part)
            missing = [column for column in FEATURE_COLUMNS if column not in frame]
            if missing:  # an older cache: the prompt would silently differ from predict.py's runtime features
                raise SystemExit(f"features_{part}.parquet lacks {missing}: run python -m src.features --update-cv-only --parts {part}")
            if part == "train" and "orient_azimuth" in frame:
                orient_images = int(frame["orient_azimuth"].notna().sum())
            features.update(frame.to_dict("index"))
    args.include_orient = resolve_include_orient(args.include_orient, args.include_cv, orient_images)
    if args.include_orient:
        print(f"orientation hint: on ({orient_images} train images have orient values; the others get no line)")

    # ---------------------------------------------------------------- model
    load_started = time.time()
    full_model, processor = load_apertus(args.model_id, revision=args.revision, device=device)
    image_token_offset = int(full_model.config.image_token_offset)
    mirror_mode = args.mirror_mode if args.mirror_aug else "none"
    codes = CodeCache()
    for part in parts:
        path = cache_path(part, args.image_size)
        if path.exists():
            codes.update(CodeCache.load(path))
    needed = [
        job
        for job in jobs_for_rows(train_rows, "all" if mirror_mode == "all" else ("lr" if mirror_mode == "lr" else "none"))
        + jobs_for_rows(val_rows, "all" if args.eval_tta else "none")
        if job[0] not in codes
    ]
    if needed:
        print(f"encoding {len(needed)} missing code grids with the fp32 vision tokenizer (cached for later runs)")
        encoder = VisionCodeEncoder(find_vision_tokenizer(full_model), device)
        fresh = build_code_cache(encoder, needed, args.image_size, workers=args.workers)
        codes.update(fresh)
        if not args.limit_train:
            for part in parts:
                path = cache_path(part, args.image_size)
                stored = CodeCache.load(path) if path.exists() else CodeCache(meta={"image_size": args.image_size})
                ids = set(read_part(part)["image_id"])
                stored.update({key: value for key, value in fresh.codes.items() if key.split("#")[0] in ids})
                stored.save(path)
    aux_cache = None
    if args.aux_encoder:
        jobs = jobs_for_rows(train_rows, "all" if mirror_mode == "all" else ("lr" if mirror_mode == "lr" else "none"))
        jobs += jobs_for_rows(val_rows, "all" if args.eval_tta else "none")
        train_ids = set(read_part("train")["image_id"])
        jobs_by_part = {"train": [job for job in jobs if job[0].split("#")[0] in train_ids]}
        jobs_by_part["dev"] = [job for job in jobs if job[0].split("#")[0] not in train_ids]
        aux_cache = ensure_aux_features(
            args.aux_encoder, args.aux_tokens, {part: jobs for part, jobs in jobs_by_part.items() if jobs}, device,
            workers=args.workers, save=not args.limit_train,
        )
    aux_dim = int(next(iter(aux_cache.values())).shape[-1]) if aux_cache else 0

    prompt_config = {
        "image_size": args.image_size,
        "include_cv": args.include_cv,
        "include_ocr": args.include_ocr,
        "include_orient": bool(args.include_orient),
        "system_prompt": args.system_prompt,
        "prompt_order": args.prompt_order,
        "max_text_tokens": args.max_text_tokens,
        "ocr_max_side": OCR_MAX_SIDE,  # the cached features' OCR input size; predict.py reads it back
        "prompt_version": PROMPT_VERSION,
    }
    model = build_jev_model(
        full_model,
        tokenizer=processor.tokenizer,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=args.lora_targets if args.lora_targets == "all-linear" else tuple(args.lora_targets.split(",")),
        head_type=args.head_type,
        head_dropout=args.head_dropout,
        gradient_checkpointing=args.gradient_checkpointing,
        aux_dim=aux_dim,
        keep_vision_tokenizer=False,
        head_kwargs=args.head_kwargs,
        semantic_head_init=args.semantic_head_init,
        semantic_init_scale=args.semantic_init_scale,
        config={
            "model_id": args.model_id,
            "model_revision": args.revision,
            "image_token_offset": image_token_offset,
            "fold": args.fold,
            "aux_encoder": args.aux_encoder,
            "aux_tokens": args.aux_tokens if args.aux_encoder else 0,
            "aux_image_size": aux_cache.meta.get("image_size", 224) if aux_cache else None,
            **prompt_config,
        },
        seed=args.seed,
    )
    if on_cuda:
        torch.cuda.empty_cache()
    trainable = sum(p.numel() for group in model.trainable_parameter_groups().values() for p in group)
    print(f"model ready in {time.time() - load_started:.0f}s, {trainable / 1e6:.1f}M trainable parameters")

    template = PromptTemplate.from_processor(processor, SYSTEM_PROMPTS[args.system_prompt], args.prompt_order)
    collator = ApertusJevCollator(
        processor.tokenizer, template, image_token_offset, args.max_text_tokens, n_aux_slots=args.aux_tokens if aux_cache else 0
    )
    common = {
        "features": features, "codes": codes, "include_cv": args.include_cv, "include_ocr": args.include_ocr,
        "include_orient": bool(args.include_orient), "aux_features": aux_cache, "seed": args.seed,
    }
    train_set = GalaxusJevDataset(
        train_rows, train=True, augment_mirror=mirror_mode, metadata_dropout_prob=args.metadata_dropout,
        rare_repeat_target=args.rare_repeat_target, max_repeats=args.max_repeats,
        include_irrelevant_human=args.include_irrelevant_human, irrelevant_weight=args.irrelevant_weight,
        soft_targets=soft_targets, **common,
    )
    val_set = GalaxusJevDataset(val_rows, **common) if len(val_rows) else None
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=args.workers,
        # not persistent: workers are re-forked each epoch so they see train_set.set_epoch() (fresh metadata dropout)
        generator=generator, drop_last=True, persistent_workers=False,
    )
    val_loader = (
        torch.utils.data.DataLoader(val_set, batch_size=args.eval_batch_size, collate_fn=collator, num_workers=args.workers)
        if val_set
        else None
    )
    print(f"train: {len(train_rows)} rows -> {len(train_set)} examples/epoch (repeats + mirrors); val: {len(val_rows)} rows")
    sample = np.random.default_rng(args.seed).choice(len(train_set), size=min(512, len(train_set)), replace=False)
    print(text_length_report(processor.tokenizer, [train_set[int(i)]["text"] for i in sample], args.max_text_tokens))

    # ---------------------------------------------------------------- loss & optimisation
    # loss priors from what an epoch actually shows (repeats, mirrors, loss weights): no double boosting of rare classes
    effective_counts = train_set.effective_class_counts()
    raw_counts = class_counts_from_targets(train_set.targets)
    print(rare_class_report(raw_counts, effective_counts))
    log({"class_counts": {"raw": {d: raw_counts[d].tolist() for d in DIMENSIONS}, "effective": {d: effective_counts[d].tolist() for d in DIMENSIONS}}})
    criterion = MultiHeadClassificationLoss(
        args.loss, effective_counts, gamma=args.gamma, tau=args.tau,
        focal_gamma=args.focal_gamma, label_smoothing=args.label_smoothing,
        distill_alpha=args.distill_alpha if soft_targets else 0.0, distill_temp=args.distill_temp, distill_on_human=args.distill_on_human,
    ).to(device)
    optimizer = make_optimizer(model, args)
    steps_per_epoch = len(train_loader) // args.grad_accum
    total_steps = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
    scheduler = cosine_schedule(optimizer, total_steps, int(args.warmup_ratio * total_steps))
    eval_every = args.eval_every or steps_per_epoch
    print(f"{total_steps} optimizer steps ({steps_per_epoch}/epoch), eval every {eval_every}")

    best = {"overall_f1_macro": -1.0}
    best_step = 0
    step = 0
    tokens_seen = 0
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    window_started = time.time()
    window_start_step = 0
    model.train()

    def evaluate_and_maybe_save() -> None:
        nonlocal best, best_step
        if val_loader is None:
            return
        tick = time.time()
        image_ids, logits, _ = collect_logits(model, val_loader, device)
        eval_seconds = time.time() - tick
        metrics = evaluate(val_rows, predictions_frame(image_ids, logits))
        scores = summary_row(metrics)
        print(format_report(metrics, f"\n[step {step}] fold {args.fold} validation ({len(image_ids) / eval_seconds:.1f} img/s cached-codes eval)"))
        log({"step": step, "eval": scores, "eval_img_per_s": len(image_ids) / eval_seconds})
        if scores["overall_f1_macro"] > best["overall_f1_macro"]:
            best, best_step = scores, step
            model.save_pretrained(run_dir / "best", extra_config={"train_args": vars(args), "best_step": step, "best_scores": scores})
            save_logits(run_dir / "val_logits.npz", image_ids, logits, {"fold": args.fold, "step": step, "run": run_name})
            print(f"new best {scores['overall_f1_macro']:.4f} saved to {run_dir / 'best'}")

    epoch = 0
    done = False
    accumulated = 0
    while not done:
        train_set.set_epoch(epoch)
        for batch in train_loader:
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items() if key in MODEL_INPUT_KEYS}
            targets = batch["targets"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=on_cuda):
                logits = model(**inputs)
            loss, parts_loss = criterion(
                logits, targets, batch["weights"].to(device) if "weights" in batch else None,
                batch["teacher_logits"].to(device) if "teacher_logits" in batch else None,
                batch["teacher_mask"].to(device) if "teacher_mask" in batch else None,
            )
            (loss / args.grad_accum).backward()
            tokens_seen += int(batch["attention_mask"].sum())
            accumulated += 1
            if accumulated % args.grad_accum:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == 1:
                elapsed = time.time() - window_started
                record = {
                    "step": step, "epoch": epoch, "loss": loss.item(), "parts": parts_loss, "grad_norm": float(grad_norm),
                    "lr": scheduler.get_last_lr()[0], "tokens_per_s": tokens_seen / max(elapsed, 1e-9),
                    "seconds_per_step": elapsed / max(step - window_start_step, 1),  # optimizer steps in this window
                    "peak_gb": torch.cuda.max_memory_allocated() / 1024**3 if on_cuda else 0.0,
                }
                print(
                    f"step {step}/{total_steps} loss {record['loss']:.4f} gn {record['grad_norm']:.2f} lr {record['lr']:.2e} "
                    f"{record['tokens_per_s']:.0f} tok/s peak {record['peak_gb']:.1f} GB "
                    + " ".join(f"{d[:4]} {v:.3f}" for d, v in parts_loss.items()),
                    flush=True,
                )
                log(record)
                tokens_seen, window_started, window_start_step = 0, time.time(), step
            if step % eval_every == 0 or step == total_steps:
                evaluate_and_maybe_save()
            if step >= total_steps:
                done = True
                break
        epoch += 1

    train_minutes = (time.time() - started) / 60
    if val_loader is None:
        model.save_pretrained(run_dir / "best", extra_config={"train_args": vars(args), "best_step": step})

    tta_scores = {}
    if val_loader is not None and args.eval_tta and best_step:
        if best_step != step:
            restore_best(model, run_dir / "best", device)
        mirrored_set = GalaxusJevDataset(val_rows, mirrored_only=True, **common)
        mirrored_loader = torch.utils.data.DataLoader(mirrored_set, batch_size=args.eval_batch_size, collate_fn=collator, num_workers=args.workers)
        image_ids, logits, _ = collect_logits(model, val_loader, device)
        _, mirrored_logits, _ = collect_logits(model, mirrored_loader, device)
        from .calibrate import log_softmax

        probs = np.exp(log_softmax(logits["perspective"]))
        mirrored_probs = np.exp(log_softmax(mirror_back_perspective(mirrored_logits["perspective"])))
        tta_logits = {**logits, "perspective": np.log((probs + mirrored_probs) / 2 + 1e-9)}
        metrics = evaluate(val_rows, predictions_frame(image_ids, tta_logits))
        tta_scores = summary_row(metrics)
        print(format_report(metrics, "\nbest checkpoint + perspective flip-TTA"))
        save_logits(run_dir / "val_logits_tta.npz", image_ids, tta_logits, {"fold": args.fold, "run": run_name, "tta": True})

    row = {
        "run_name": run_name,
        "timestamp": stamp,
        "fold": args.fold,
        "image_size": args.image_size,
        "loss": args.loss,
        "include_cv": args.include_cv,
        "include_ocr": args.include_ocr,
        "mirror": mirror_mode,
        "metadata_dropout": args.metadata_dropout,
        "epochs": args.epochs,
        "variant": variant_label(args),
        "head_type": args.head_type,
        "best_step": best_step,
        "best": best if best_step else {},
        "tta": tta_scores,
        "train_minutes": train_minutes,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3 if on_cuda else 0.0,
        "args": vars(args),
    }
    append_ablation(work, row)
    log({"final": row})
    print(f"done in {train_minutes:.1f} min; best overall macro F1 {best.get('overall_f1_macro')} at step {best_step}; run dir {run_dir}")


if __name__ == "__main__":
    main()
