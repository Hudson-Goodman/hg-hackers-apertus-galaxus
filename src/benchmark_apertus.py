"""Run 0 on the GPU (about 5-10 minutes): inspect Apertus 1.5, verify our assumptions, measure speed and memory.

Checks, each isolated so that one failure does not stop the rest (results in ``<work>/benchmark_apertus.json``):

1. Module tree, parameter dtypes: the Emu3.5 vision tokenizer must be float32, the decoder bf16.
2. Config: vocabulary, pruned LM head width, image token id/offset, special tokens of the processor.
3. Zero-shot generation on one image (sanity of the official path).
4. Layout: our collator's ids == the official processor's ids with placeholders replaced by the codes, and the
   decoder's hidden states from our code path == the official pixel path (max abs diff). Visual tokens per size.
5. Vision tokenizer: images/s at batch 1 vs size-bucketed batches, code agreement batch vs single, TF32 vs fp32,
   bf16 vs fp32 (the reason to keep it fp32).
6. Training smoke test: 10 LoRA steps forward+backward at each size (gradient checkpointing on/off), step time,
   tokens/s, peak VRAM, loss trend; the guarded LM head must never be called.
7. Inference throughput at batch 1/4/8/16 per size, LoRA unmerged and merged: images/s (decoder only and with
   the tokenizer), peak VRAM, $ per 100k images on an L40S at $1.80/h. The two passes are stored separately:
   ``throughput_unmerged`` / ``throughput_merged`` (and checks "7a. ... (LoRA unmerged)" / "7. inference throughput").

    python -m src.benchmark_apertus --sizes 256 384 512 --batch-sizes 1 4 8 16
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .constants import DEFAULT_MODEL_ID, DIMENSIONS, NUM_CLASSES

L40S_USD_PER_HOUR = 1.80
RESULTS: dict = {"checks": {}, "errors": {}}


def run_section(name: str, function, *args, **kwargs):
    """Run one check in isolation under ``RESULTS["checks"][name]``; a failure is recorded and returns None."""
    print(f"\n{'=' * 100}\n{name}\n{'=' * 100}", flush=True)
    started = time.time()
    try:
        result = function(*args, **kwargs)
        RESULTS["checks"][name] = {"ok": True, "seconds": round(time.time() - started, 1), "result": result}
        return result
    except Exception as error:  # noqa: BLE001 - report and continue with the next section
        traceback.print_exc()
        RESULTS["errors"][name] = f"{type(error).__name__}: {error}"
        RESULTS["checks"][name] = {"ok": False, "error": RESULTS["errors"][name]}
        return None
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def section(name: str):
    def decorator(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            return run_section(name, function, *args, **kwargs)

        return wrapper

    return decorator


def usd_per_100k(images_per_s: float) -> float:
    return round(100_000 / max(images_per_s, 1e-9) / 3600 * L40S_USD_PER_HOUR, 2)


def module_summary(module: torch.nn.Module, depth: int = 3, prefix: str = "", level: int = 0) -> list[str]:
    lines = []
    for name, child in module.named_children():
        parameters = list(child.parameters())
        count = sum(p.numel() for p in parameters)
        dtypes = sorted({str(p.dtype).replace("torch.", "") for p in parameters})
        lines.append(f"{'  ' * level}{prefix}{name}: {type(child).__name__} | {count / 1e6:.1f}M params | {','.join(dtypes)}")
        if level + 1 < depth and not name.isdigit():
            lines.extend(module_summary(child, depth, "", level + 1))
    return lines


@section("1. module tree and dtypes")
def inspect_modules(full_model):
    from .model import find_text_backbone, find_vision_tokenizer

    lines = module_summary(full_model, depth=3)
    print("\n".join(lines[:80]))
    vision = find_vision_tokenizer(full_model)
    backbone = find_text_backbone(full_model)
    vision_dtypes = sorted({str(p.dtype) for p in vision.parameters()}) if vision is not None else []
    backbone_dtypes = sorted({str(p.dtype) for p in backbone.parameters()})
    print(f"vision tokenizer: {type(vision).__name__} dtypes {vision_dtypes}")
    print(f"text backbone: {type(backbone).__name__} dtypes {backbone_dtypes}")
    assert vision_dtypes == ["torch.float32"], "vision tokenizer is not float32"
    return {"tree": lines[:80], "vision_tokenizer_dtypes": vision_dtypes, "backbone_dtypes": backbone_dtypes}


@section("2. config and special tokens")
def inspect_config(full_model, processor):
    config = full_model.config
    text = config.text_config
    tokenizer = processor.tokenizer
    special = {}
    for token in ("<|image|>", "<|img_start|>", "<|img_token_start|>", "<|img_end_of_row|>", "<|img_end|>", "<|user_start|>", "<|assistant_start|>", "<pad>", "<s>"):
        special[token] = tokenizer.convert_tokens_to_ids(token)
    image_processor = processor.image_processor
    info = {
        "vocab_size": text.vocab_size,
        "output_vocab_size": getattr(text, "output_vocab_size", None),
        "hidden_size": text.hidden_size,
        "num_hidden_layers": text.num_hidden_layers,
        "intermediate_size": text.intermediate_size,
        "num_attention_heads": text.num_attention_heads,
        "num_key_value_heads": text.num_key_value_heads,
        "hidden_act": text.hidden_act,
        "image_token_id": config.image_token_id,
        "image_token_offset": config.image_token_offset,
        "codebook_size": config.vision_tokenizer_config.codebook_size,
        "lm_head_shape": list(full_model.lm_head.weight.shape) if hasattr(full_model.lm_head, "weight") else None,
        "pad_token_id": tokenizer.pad_token_id,
        "padding_side": tokenizer.padding_side,
        "special_tokens": special,
        "image_processor": {k: getattr(image_processor, k, None) for k in ("min_pixels", "max_pixels", "spatial_factor", "resample")},
        "attn_implementation": getattr(config, "_attn_implementation", None),
    }
    print(json.dumps(info, indent=1, default=str))
    assert special["<|image|>"] == config.image_token_id, "processor and model disagree on the image token"
    return info


@section("3. zero-shot generation sanity")
def zero_shot(full_model, processor, image):
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "What product is shown? Answer in one short sentence."}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(full_model.device)
    started = time.time()
    with torch.inference_mode():
        output = full_model.generate(**inputs, max_new_tokens=40, do_sample=False)
    answer = processor.decode(output[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
    print(f"prompt tokens {inputs['input_ids'].shape[-1]}, {time.time() - started:.1f}s: {answer!r}")
    return {"answer": answer, "prompt_tokens": int(inputs["input_ids"].shape[-1])}


def official_inputs(processor, image, system_prompt: str, text: str):
    """The official processor's inputs for a pre-resized image, with a pixel budget that keeps our size."""
    messages =[{"role": "system", "content": system_prompt}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    budget = {"min_pixels": 16 * 16, "max_pixels": 4096 * 4096}
    # as processor.apply_chat_template(tokenize=True) does: the rendered template already starts with <s>, so the
    # tokenizer must not add a second one (with it, every id comparison was off by one BOS)
    bos = processor.tokenizer.bos_token
    special = {"add_special_tokens": not (bos and rendered.startswith(bos))}
    try:
        inputs = processor(text=[rendered], images=[image], return_tensors="pt", **budget, **special)
    except TypeError:
        inputs = processor(text=[rendered], images=[image], return_tensors="pt", images_kwargs=budget, **special)
    return inputs


@section("4. layout and code-path equivalence")
def layout_check(full_model, processor, images, sizes, texts):
    from .dataset import SYSTEM_PROMPT_SHORT, ApertusJevCollator, PromptTemplate
    from .image_prep import resize_native_aspect
    from .model import find_text_backbone, find_vision_tokenizer
    from .vision_codes import VisionCodeEncoder

    template = PromptTemplate.from_processor(processor, SYSTEM_PROMPT_SHORT)
    default = PromptTemplate.default(SYSTEM_PROMPT_SHORT)
    print(f"template prefix {template.prefix!r}\ntemplate suffix {template.suffix!r}")
    template_matches_default = (template.prefix, template.suffix) == (default.prefix, default.suffix)
    print(f"rendered template == built-in default: {template_matches_default}")
    collator = ApertusJevCollator(processor.tokenizer, template, full_model.config.image_token_offset)
    encoder = VisionCodeEncoder(find_vision_tokenizer(full_model), full_model.device)
    backbone = find_text_backbone(full_model)
    results = {"template_matches_default": template_matches_default, "per_size": {}}
    for size in sizes:
        per_image = []
        for image, text in zip(images, texts):
            resized = resize_native_aspect(image, size)
            inputs = official_inputs(processor, resized, SYSTEM_PROMPT_SHORT, text).to(full_model.device)
            official_ids = inputs["input_ids"][0].cpu().numpy()
            codes = encoder.encode([resized])[0]
            text_ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"]
            ours, _, _ = collator.sequence(codes, text_ids)
            ours = ours[:-6]
            substituted = official_ids.copy()
            placeholder = official_ids == full_model.config.image_token_id
            substituted[placeholder] = codes.reshape(-1) + full_model.config.image_token_offset
            same_ids = len(substituted) == len(ours) and bool((substituted == ours).all())
            with torch.inference_mode():
                official_hidden = full_model.model(**{k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask", "pixel_values", "image_sizes")}).last_hidden_state
                our_hidden = backbone(input_ids=torch.from_numpy(ours)[None].to(full_model.device)).last_hidden_state
            diff = float((official_hidden.float() - our_hidden.float()).abs().max()) if official_hidden.shape == our_hidden.shape else float("nan")
            per_image.append(
                {
                    "resized": list(resized.size),
                    "visual_tokens": int(placeholder.sum()),
                    "expected_visual_tokens": int(codes.size),
                    "sequence_tokens": int(len(official_ids)),
                    "ids_identical": same_ids,
                    "hidden_max_abs_diff": diff,
                }
            )
            print(f"{size}px {resized.size}: {per_image[-1]}")
        results["per_size"][size] = {
            "images": per_image,
            "mean_visual_tokens": float(np.mean([r["visual_tokens"] for r in per_image])),
            "mean_sequence_tokens": float(np.mean([r["sequence_tokens"] for r in per_image])),
            "all_ids_identical": all(r["ids_identical"] for r in per_image),
            "max_hidden_diff": max(r["hidden_max_abs_diff"] for r in per_image),
        }
    return results


@section("5. vision tokenizer speed and code stability")
def tokenizer_check(full_model, images, sizes):
    from .image_prep import resize_native_aspect
    from .model import find_vision_tokenizer
    from .vision_codes import pixels_from_pil

    tokenizer = find_vision_tokenizer(full_model)
    device = full_model.device
    results = {}
    for size in sizes:
        square = [resize_native_aspect(image.resize((512, 512)), size) for image in images]
        batch = torch.stack([pixels_from_pil(image) for image in square]).to(device)

        def encode(pixels, tf32=False, bf16=False):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                return tokenizer.encode(pixels)

        encode(batch[:2])
        torch.cuda.synchronize()
        started = time.time()
        single = torch.cat([encode(batch[i : i + 1]) for i in range(len(batch))])
        torch.cuda.synchronize()
        single_ips = len(batch) / (time.time() - started)
        started = time.time()
        batched = encode(batch)
        torch.cuda.synchronize()
        batched_ips = len(batch) / (time.time() - started)
        started = time.time()
        tf32 = encode(batch, tf32=True)
        torch.cuda.synchronize()
        tf32_ips = len(batch) / (time.time() - started)
        bf16 = encode(batch, bf16=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        results[size] = {
            "images": len(batch),
            "fp32_batch1_img_per_s": round(single_ips, 2),
            "fp32_batched_img_per_s": round(batched_ips, 2),
            "tf32_batched_img_per_s": round(tf32_ips, 2),
            "agreement_batched_vs_single": float((batched == single).float().mean()),
            "agreement_tf32_vs_fp32": float((tf32 == single).float().mean()),
            "agreement_bf16_vs_fp32": float((bf16 == single).float().mean()),
        }
        print(f"{size}px: {results[size]}")
    return results


def synthetic_batch(collator, codes_list, texts, batch_size, device):
    items = []
    for index in range(batch_size):
        items.append({"image_id": f"b{index}", "text": texts[index % len(texts)], "codes": codes_list[index % len(codes_list)], "targets": np.zeros(6, dtype=np.int64)})
    batch = collator(items)
    return {key: value.to(device) for key, value in batch.items() if isinstance(value, torch.Tensor)}


@section("6. training smoke test (10 LoRA steps)")
def training_smoke(jev, collator, codes_by_size, texts, steps, batch_size):
    from .losses import MultiHeadClassificationLoss

    device = jev.decision_embeddings.device
    criterion = MultiHeadClassificationLoss("ce").to(device)
    groups = jev.trainable_parameter_groups()
    optimizer = torch.optim.AdamW([{"params": groups["lora"], "lr": 2e-4}, {"params": groups["heads"], "lr": 1e-3}])
    results = {}
    backbone = jev.backbone.get_base_model() if hasattr(jev.backbone, "get_base_model") else jev.backbone
    for size, codes_list in codes_by_size.items():
        for checkpointing in (True, False):
            if checkpointing:
                backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                backbone.gradient_checkpointing_disable()
            name = f"{size}px_bs{batch_size}_gc{'on' if checkpointing else 'off'}"
            try:
                torch.cuda.reset_peak_memory_stats()
                jev.train()
                batch = synthetic_batch(collator, codes_list, texts, batch_size, device)
                generator = torch.Generator().manual_seed(0)
                targets = torch.stack([torch.randint(0, NUM_CLASSES[d], (batch_size,), generator=generator) for d in DIMENSIONS], 1).to(device)
                targets[:, -1] = -100  # one fully masked dimension must still work
                losses, times = [], []
                for _ in range(steps):
                    torch.cuda.synchronize()
                    started = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = jev(**{k: v for k, v in batch.items() if k != "targets"})
                    loss, _ = criterion(logits, targets)
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    times.append(time.time() - started)
                    losses.append(float(loss))
                step_s = float(np.median(times[2:] or times))
                tokens = int(batch["attention_mask"].sum())
                results[name] = {
                    "seq_len": int(batch["input_ids"].shape[1]),
                    "step_s": round(step_s, 3),
                    "tokens_per_s": round(tokens / step_s),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                    "loss_first": losses[0],
                    "loss_last": losses[-1],
                }
            except torch.cuda.OutOfMemoryError as error:
                results[name] = {"oom": str(error)[:200]}
                optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"{name}: {results[name]}")
    backbone.gradient_checkpointing_disable()
    return results


def inference_throughput(jev, collator, codes_by_size, texts, batch_sizes, tokenizer_ips, label):
    device = jev.decision_embeddings.device
    jev.eval()
    results = {}
    for size, codes_list in codes_by_size.items():
        for batch_size in batch_sizes:
            name = f"{label}_{size}px_bs{batch_size}"
            try:
                batch = synthetic_batch(collator, codes_list, texts, batch_size, device)
                batch.pop("targets", None)
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(2):
                        jev(**batch)
                    torch.cuda.synchronize()
                    repeats = max(3, 48 // batch_size)
                    started = time.time()
                    for _ in range(repeats):
                        jev(**batch)
                    torch.cuda.synchronize()
                elapsed = time.time() - started
                llm_ips = batch_size * repeats / elapsed
                tok_ips = (tokenizer_ips or {}).get(size, {}).get("fp32_batched_img_per_s")
                end_to_end = 1 / (1 / llm_ips + 1 / tok_ips) if tok_ips else None
                results[name] = {
                    "seq_len": int(batch["input_ids"].shape[1]),
                    "decoder_img_per_s": round(llm_ips, 2),
                    "with_tokenizer_img_per_s": round(end_to_end, 2) if end_to_end else None,
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                    "usd_per_100k_l40s": usd_per_100k(end_to_end or llm_ips),
                }
            except torch.cuda.OutOfMemoryError as error:
                results[name] = {"oom": str(error)[:200]}
            torch.cuda.empty_cache()
            print(f"{name}: {results[name]}")
    return results


# Section 7 runs twice. Each pass has its own check and its own top-level key, so the merged pass can no longer
# overwrite the unmerged one (Stage 1 kept only the merged numbers). "7. inference throughput" keeps holding the
# merged pass, which is what that key contained before.
THROUGHPUT_UNMERGED_SECTION = "7a. inference throughput (LoRA unmerged)"
THROUGHPUT_MERGED_SECTION = "7. inference throughput"


def throughput_passes(jev, collator, codes_by_size, texts, batch_sizes, tokenizer_ips) -> None:
    """Section 7: LoRA unmerged, then merged in place (``jev.backbone`` is replaced), each under its own keys."""
    RESULTS["throughput_unmerged"] = run_section(
        THROUGHPUT_UNMERGED_SECTION, inference_throughput, jev, collator, codes_by_size, texts, batch_sizes, tokenizer_ips, "lora_unmerged"
    )
    jev.backbone = jev.backbone.merge_and_unload()
    RESULTS["throughput_merged"] = run_section(
        THROUGHPUT_MERGED_SECTION, inference_throughput, jev, collator, codes_by_size, texts, batch_sizes, tokenizer_ips, "lora_merged"
    )


def main() -> None:
    from .dataset import SYSTEM_PROMPT_SHORT, ApertusJevCollator, PromptTemplate
    from .features import format_user_prompt
    from .image_prep import load_rgb, resize_native_aspect
    from .model import build_jev_model, find_vision_tokenizer, load_apertus
    from .paths import read_part, work_dir
    from .vision_codes import VisionCodeEncoder

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 384, 512])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--n-images", type=int, default=16)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    import transformers

    RESULTS["env"] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1),
    }
    print(json.dumps(RESULTS["env"], indent=1))
    rows = read_part("train").sample(n=args.n_images, random_state=0)
    images = [load_rgb(path)[0] for path in rows["image_file"]]
    texts = [format_user_prompt(row) for row in rows.to_dict("records")]

    started = time.time()
    full_model, processor = load_apertus(args.model_id, revision=args.revision)
    RESULTS["load_seconds"] = round(time.time() - started, 1)
    RESULTS["vram_after_load_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
    print(f"loaded in {RESULTS['load_seconds']}s, {RESULTS['vram_after_load_gb']} GB allocated")

    inspect_modules(full_model)
    inspect_config(full_model, processor)
    if not args.skip_generate:
        zero_shot(full_model, processor, images[0])
    layout_check(full_model, processor, images[:4], args.sizes, texts[:4])
    tokenizer_results = tokenizer_check(full_model, images, args.sizes)

    encoder = VisionCodeEncoder(find_vision_tokenizer(full_model), full_model.device)
    codes_by_size = {size: encoder.encode([resize_native_aspect(image, size) for image in images]) for size in args.sizes}
    template = PromptTemplate.from_processor(processor, SYSTEM_PROMPT_SHORT)
    collator = ApertusJevCollator(processor.tokenizer, template, full_model.config.image_token_offset)

    jev = build_jev_model(full_model, tokenizer=processor.tokenizer, gradient_checkpointing=True, keep_vision_tokenizer=True)
    RESULTS["trainable_params_m"] = round(sum(p.numel() for g in jev.trainable_parameter_groups().values() for p in g) / 1e6, 2)
    training_smoke(jev, collator, codes_by_size, texts, args.steps, args.train_batch_size)
    throughput_passes(jev, collator, codes_by_size, texts, args.batch_sizes, tokenizer_results)
    RESULTS["lm_head_calls"] = full_model.lm_head.calls
    print(f"\nlm_head calls during all Jev passes: {full_model.lm_head.calls} (must be 0)")

    out = Path(args.out) if args.out else work_dir() / "benchmark_apertus.json"
    out.write_text(json.dumps(RESULTS, indent=1, default=str))
    failed = [name for name, check in RESULTS["checks"].items() if not check["ok"]]
    print(f"\nresults: {out}\nfailed sections: {failed or 'none'}")


if __name__ == "__main__":
    main()
