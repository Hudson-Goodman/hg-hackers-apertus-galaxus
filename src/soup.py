"""Weight soup: several compatible checkpoints merged into one, so inference costs exactly one model.

LoRA (``--method concat``, default, exact): the adapters are stacked into one adapter of rank ``sum(r_i)`` whose
weight update is exactly the weighted mean ``sum_i w_i * delta_W_i`` (``A = [A_1; ...; A_k]``,
``B = [w_1 s_1 B_1, ..., w_k s_k B_k]``, scale 1). ``predict.py`` merges it into the bf16 weights as usual, so the
larger rank costs nothing at inference. ``--method average`` averages A and B factor-wise at the original rank; that
only makes sense for checkpoints sharing an initialisation (e.g. epochs of one run).

Heads, decision embeddings and the aux projection are averaged with the same weights. Unlike LoRA this is not
exact: a soup is a different model from a logit ensemble and helps when the members sit in one basin (same seed and
recipe). Always compare it on Fold 0 against ``src.ensemble``.

    python -m src.soup --checkpoints <work>/runs/a/best <work>/runs/b/best --out <work>/runs/soup_ab/best
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import ADAPTER_DIR, CONFIG_FILE, HEADS_FILE

MUST_MATCH = (
    "model_id", "model_revision", "hidden_size", "classes", "head_type", "head_kwargs", "aux_dim", "aux_encoder", "aux_tokens",
    "image_size", "include_cv", "include_ocr", "system_prompt", "prompt_order", "image_token_offset",
)
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


def check_compatible(configs: Sequence[dict]) -> None:
    first = configs[0]
    for index, config in enumerate(configs[1:], start=1):
        for key in MUST_MATCH:
            if (first.get(key) or None) != (config.get(key) or None):
                raise ValueError(f"checkpoint {index} differs in {key}: {config.get(key)!r} vs {first.get(key)!r}")


def lora_scale(adapter_config: dict) -> float:
    r, alpha = adapter_config["r"], adapter_config["lora_alpha"]
    return alpha / math.sqrt(r) if adapter_config.get("use_rslora") else alpha / r


def soup_adapters(directories: Sequence[Path], weights: Sequence[float], method: str = "concat") -> tuple[dict, dict]:
    """``(state_dict, adapter_config)`` of the souped LoRA adapter."""
    configs = [json.loads((d / ADAPTER_DIR / ADAPTER_CONFIG).read_text()) for d in directories]
    states = [load_file(str(d / ADAPTER_DIR / ADAPTER_WEIGHTS)) for d in directories]
    for config in configs:
        if config.get("rank_pattern") or config.get("alpha_pattern"):
            raise NotImplementedError("rank_pattern / alpha_pattern adapters are not supported")
    if any(set(state) != set(states[0]) for state in states):
        raise ValueError("the adapters target different modules")
    if any(sorted(c.get("target_modules") or []) != sorted(configs[0].get("target_modules") or []) for c in configs):
        raise ValueError("the adapters have different target_modules")
    out_config = dict(configs[0])
    state = {}
    if method == "average":
        if len({(c["r"], c["lora_alpha"], bool(c.get("use_rslora"))) for c in configs}) != 1:
            raise ValueError("--method average needs equal r / lora_alpha; use --method concat")
        for key in states[0]:
            state[key] = sum(w * s[key].float() for w, s in zip(weights, states)).to(states[0][key].dtype)
        return state, out_config
    if method != "concat":
        raise ValueError(f"unknown method {method!r}")
    scales = [lora_scale(config) for config in configs]
    for key in states[0]:
        if "lora_A" in key:
            state[key] = torch.cat([s[key] for s in states], dim=0)
        elif "lora_B" in key:
            state[key] = torch.cat([(w * scale * s[key].float()).to(s[key].dtype) for w, scale, s in zip(weights, scales, states)], dim=1)
        else:
            state[key] = sum(w * s[key].float() for w, s in zip(weights, states)).to(states[0][key].dtype)
    rank = sum(config["r"] for config in configs)
    out_config.update(r=rank, lora_alpha=rank, use_rslora=False)  # scale 1: the member scales live in B
    return state, out_config


def soup_checkpoints(checkpoints: Sequence[str | Path], out: str | Path, weights: Sequence[float] | None = None, method: str = "concat") -> Path:
    directories = [Path(path) for path in checkpoints]
    weights = [1.0 / len(directories)] * len(directories) if not weights else [float(w) / sum(weights) for w in weights]
    if len(weights) != len(directories):
        raise ValueError(f"{len(weights)} weights for {len(directories)} checkpoints")
    configs = [json.loads((d / CONFIG_FILE).read_text()) for d in directories]
    check_compatible(configs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    heads = [load_file(str(d / HEADS_FILE)) for d in directories]
    if any(set(h) != set(heads[0]) or any(h[k].shape != heads[0][k].shape for k in h) for h in heads):
        raise ValueError("the heads files differ in keys or shapes")
    save_file({key: sum(w * h[key].float() for w, h in zip(weights, heads)).contiguous() for key in heads[0]}, str(out / HEADS_FILE))

    has_adapter = [(d / ADAPTER_DIR / ADAPTER_WEIGHTS).exists() for d in directories]
    config = dict(configs[0])
    if all(has_adapter):
        state, adapter_config = soup_adapters(directories, weights, method)
        (out / ADAPTER_DIR).mkdir(exist_ok=True)
        save_file(state, str(out / ADAPTER_DIR / ADAPTER_WEIGHTS))
        (out / ADAPTER_DIR / ADAPTER_CONFIG).write_text(json.dumps(adapter_config, indent=2))
        for extra in (directories[0] / ADAPTER_DIR).iterdir():  # README etc.
            if extra.name not in (ADAPTER_WEIGHTS, ADAPTER_CONFIG) and extra.is_file():
                shutil.copy(extra, out / ADAPTER_DIR / extra.name)
        config["lora_r"] = adapter_config["r"]
        config["lora_alpha"] = adapter_config["lora_alpha"]
    elif any(has_adapter):
        raise ValueError("some checkpoints have a LoRA adapter and some do not")
    config["soup"] = {"members": [str(d) for d in directories], "weights": weights, "method": method}
    (out / CONFIG_FILE).write_text(json.dumps(config, indent=1, default=str))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", type=float, nargs="*", default=None)
    parser.add_argument("--method", choices=["concat", "average"], default="concat")
    args = parser.parse_args()
    out = soup_checkpoints(args.checkpoints, args.out, args.weights, args.method)
    print(f"soup of {len(args.checkpoints)} checkpoints ({args.method}) -> {out}; score it: python -m src.predict --checkpoint {out} --part val --use-caches")


if __name__ == "__main__":
    main()
