"""Pluggable classification heads: ``(B, 6, H)`` decision states -> ``{dimension: (B, C_dimension)}`` logits.

This is the code-level seam between the Apertus backbone and any head design (see ``docs/HEAD_INTERFACE.md``). A
head only ever sees the six final hidden states at the decision slots (float32, in ``DIMENSIONS`` order); everything
else (code cache, DINOv2 soft tokens, CV/OCR prompt lines, losses, distillation, mirroring, flip-TTA, calibration,
submission) is inherited unchanged.

Built-in heads (``--head-type``):

- ``linear``: per dimension ``LayerNorm -> Dropout -> Linear`` (the Run 1 baseline).
- ``mlp``: per dimension ``LayerNorm -> Dropout -> Linear -> GELU -> Dropout -> Linear``.
- ``cross_dim``: one bidirectional self-attention block over the six slots, then the ``linear`` heads. In the
  causal decoder ``[D1]`` (subject) cannot see ``[D2..D6]``; this block lets the six decisions reconcile in one pass.
  It runs in a bottleneck (``mixer_dim``, default 512) and adds its output back through a zero-initialised
  projection, so at step 0 it is exactly the ``linear`` head (about 5M parameters at H=4,096).
- ``cosine``: per dimension ``LayerNorm -> Dropout`` then cosine similarity to L2-normalised class prototypes, times a
  learnable per-dimension temperature (often better separation of rare classes under heavy imbalance).

A new head: subclass ``MultiDimensionHead``, decorate it with ``@register_head("name")`` and pass
``--head-type name``. A head defined outside this file is addressed as ``--head-type package.module:ClassName``.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .constants import CLASSES, DIMENSIONS, NUM_CLASSES

HEAD_REGISTRY: dict[str, type["MultiDimensionHead"]] = {}

# Natural-language phrases of the class names, for the semantic initialisation from the LM head.
CLASS_PHRASES: dict[str, dict[str, str]] = {
    "subject": {
        "detail_closeup": "detail close-up",
        "multiview": "multiple views",
        "multipack_trade_unit": "multipack trade unit",
        "package_and_product": "package and product",
    },
    "background": {"color": "colored", "scene_lifestyle": "scene lifestyle"},
    "perspective": {"front_head_on": "front head-on", "back_head_on": "back head-on", "top_down": "top down", "bottom_up": "bottom up"},
    "individuals": {"individual_present": "person present"},
    "text_classification": {"technical_specs": "technical specifications", "nutritional_info": "nutritional information"},
    "text_language": {},
}


def class_phrase(dimension: str, name: str) -> str:
    return CLASS_PHRASES.get(dimension, {}).get(name, name.replace("_", " "))


def register_head(name: str):
    def decorator(cls):
        if name in HEAD_REGISTRY and HEAD_REGISTRY[name] is not cls:
            raise ValueError(f"head type {name!r} is already registered")
        HEAD_REGISTRY[name] = cls
        cls.head_type = name
        return cls

    return decorator


def get_head_class(head_type: str) -> type["MultiDimensionHead"]:
    """A registered name, or ``package.module:ClassName`` for a head defined elsewhere."""
    if head_type in HEAD_REGISTRY:
        return HEAD_REGISTRY[head_type]
    if ":" in head_type:
        module_name, class_name = head_type.split(":", 1)
        cls = getattr(importlib.import_module(module_name), class_name)
        if not (isinstance(cls, type) and issubclass(cls, MultiDimensionHead)):
            raise TypeError(f"{head_type} is not a MultiDimensionHead subclass")
        return cls
    raise ValueError(f"unknown head_type {head_type!r}; registered: {sorted(HEAD_REGISTRY)} (or package.module:ClassName)")


def build_head(head_type: str, hidden_size: int, dropout: float = 0.1, **head_kwargs) -> "MultiDimensionHead":
    return get_head_class(head_type)(hidden_size, dropout=dropout, **head_kwargs)


# ----------------------------------------------------------------------------------------------------------------
# Semantic initialisation from the (pruned) LM head
# ----------------------------------------------------------------------------------------------------------------


def phrase_token_ids(tokenizer, phrase: str, vocab_rows: int) -> list[int]:
    """Token ids of the phrase with and without a leading space, restricted to rows the LM head has."""
    ids: list[int] = []
    for variant in (phrase, " " + phrase):
        ids += [int(index) for index in tokenizer(variant, add_special_tokens=False)["input_ids"]]
    return [index for index in dict.fromkeys(ids) if 0 <= index < vocab_rows]


@torch.no_grad()
def semantic_class_vectors(lm_head_weight: torch.Tensor, tokenizer) -> dict[str, torch.Tensor]:
    """Per dimension a ``(C, H)`` float32 matrix of unit vectors: the mean LM-head row of each class phrase.

    Only the selected rows are upcast (the 8B head is 131,072 x 4,096 bf16). Ids beyond the pruned head (>= its row
    count) are dropped; a class whose phrase has no valid id gets a zero row (the caller keeps its default init).
    """
    rows = lm_head_weight.shape[0]
    vectors = {}
    for dimension in DIMENSIONS:
        matrix = torch.zeros(NUM_CLASSES[dimension], lm_head_weight.shape[1])
        for index, name in enumerate(CLASSES[dimension]):
            ids = phrase_token_ids(tokenizer, class_phrase(dimension, name), rows)
            if ids:
                mean = lm_head_weight[torch.tensor(ids, device=lm_head_weight.device)].float().mean(0).cpu()
                matrix[index] = F.normalize(mean, dim=0)
        vectors[dimension] = matrix
    return vectors


# ----------------------------------------------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------------------------------------------


class MultiDimensionHead(nn.Module):
    """All six heads as one module.

    ``forward(states, extras=None)``: ``states`` is ``(B, 6, H)`` float32 (slot ``i`` is ``DIMENSIONS[i]``); returns
    ``{dimension: (B, NUM_CLASSES[dimension])}`` float32 logits (raw: losses and calibration add their own offsets).

    ``extras`` holds optional pooled states, computed only if the class lists them in ``wants_extras``:

    - ``"image_mean"``: ``(B, H)`` mean final hidden state over the visual tokens of the image.
    - ``"aux_states"``: ``(B, n_aux, H)`` final hidden states at the auxiliary (DINOv2) soft-token slots.

    Persistence is automatic: the state dict goes to ``jev_heads.safetensors`` (prefix ``heads.``) and the
    constructor kwargs to ``jev_config.json`` (``head_type``, ``head_dropout``, ``head_kwargs``).
    """

    head_type = "base"
    wants_extras: tuple[str, ...] = ()

    def __init__(self, hidden_size: int, dropout: float = 0.1, **_: object):
        super().__init__()
        self.hidden_size = hidden_size
        self.dropout = dropout

    def forward(self, states: torch.Tensor, extras: Mapping[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def output_layers(self) -> dict[str, nn.Module]:
        """Per dimension the last layer (``weight`` of shape ``(C, H)``) for the semantic init; empty = unsupported."""
        return {}

    @torch.no_grad()
    def init_from_class_vectors(self, vectors: Mapping[str, torch.Tensor], scale: float = 1.0) -> int:
        """Set each class row of the output layers to its unit vector, rescaled to the layer's mean default row norm.

        Returns the number of rows initialised (0 when the head has no ``H``-wide output layer, like ``mlp``).
        """
        done = 0
        for dimension, layer in self.output_layers().items():
            weight = layer.weight
            if weight.shape[1] != vectors[dimension].shape[1]:
                continue
            target = vectors[dimension].to(weight.device, weight.dtype)
            valid = target.norm(dim=1) > 0
            norm = weight.norm(dim=1).mean() * scale
            weight[valid] = target[valid] * norm
            if getattr(layer, "bias", None) is not None:
                layer.bias.zero_()
            done += int(valid.sum())
        return done

    def init_from_lm_head(self, lm_head_weight: torch.Tensor, tokenizer, scale: float = 1.0) -> int:
        """Semantic init: call it *before* the LM head is replaced by the guard (``build_jev_model`` does)."""
        return self.init_from_class_vectors(semantic_class_vectors(lm_head_weight, tokenizer), scale)


class PerDimensionHead(MultiDimensionHead):
    """Base for heads with one independent module per dimension, registered under the dimension's name.

    Keeps the state-dict keys of the original ``nn.ModuleDict`` heads (``subject.0.weight`` ...), so earlier
    ``jev_heads.safetensors`` files load unchanged, and ``head["subject"]`` still indexes a dimension.
    """

    def make(self, hidden_size: int, num_classes: int) -> nn.Module:
        raise NotImplementedError

    def __init__(self, hidden_size: int, dropout: float = 0.1, **kwargs):
        super().__init__(hidden_size, dropout, **kwargs)
        for dimension in DIMENSIONS:
            self.add_module(dimension, self.make(hidden_size, NUM_CLASSES[dimension]))

    def __getitem__(self, dimension: str) -> nn.Module:
        return self._modules[dimension]

    def project(self, states: torch.Tensor) -> dict[str, torch.Tensor]:
        return {dimension: self[dimension](states[:, index]) for index, dimension in enumerate(DIMENSIONS)}

    def forward(self, states, extras=None):
        return self.project(states)

    def output_layers(self):
        return {dimension: self[dimension][-1] for dimension in DIMENSIONS}


# ----------------------------------------------------------------------------------------------------------------
# Built-in heads
# ----------------------------------------------------------------------------------------------------------------


@register_head("linear")
class LinearHead(PerDimensionHead):
    def make(self, hidden_size, num_classes):
        return nn.Sequential(nn.LayerNorm(hidden_size), nn.Dropout(self.dropout), nn.Linear(hidden_size, num_classes))


@register_head("mlp")
class MLPHead(PerDimensionHead):
    def __init__(self, hidden_size: int, dropout: float = 0.1, mlp_size: int = 1024, **kwargs):
        self.mlp_size = mlp_size
        super().__init__(hidden_size, dropout, **kwargs)

    def make(self, hidden_size, num_classes):
        return nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(self.dropout),
            nn.Linear(hidden_size, self.mlp_size),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.mlp_size, num_classes),
        )

    def output_layers(self):
        return {}  # the last layer reads the MLP's hidden units, not the LM's hidden space


class CrossDimensionMixer(nn.Module):
    """Pre-norm transformer block over the six slots (no mask: bidirectional), in a ``mixer_dim`` bottleneck."""

    def __init__(self, hidden_size: int, mixer_dim: int = 512, num_heads: int = 8, ffn_mult: float = 2.0, dropout: float = 0.1):
        super().__init__()
        width = mixer_dim or hidden_size
        self.norm_in = nn.LayerNorm(hidden_size)
        self.down = nn.Linear(hidden_size, width) if mixer_dim else nn.Identity()
        self.slot_embedding = nn.Parameter(torch.zeros(len(DIMENSIONS), width))  # which slot is which dimension
        self.norm_attn = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(width)
        inner = int(round(ffn_mult * width))
        self.ffn = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Dropout(dropout), nn.Linear(inner, width))
        self.up = nn.Linear(width, hidden_size)
        nn.init.zeros_(self.up.weight)  # identity at init: the head starts as the plain linear head
        nn.init.zeros_(self.up.bias)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        mixed = self.down(self.norm_in(states)) + self.slot_embedding
        query = self.norm_attn(mixed)
        mixed = mixed + self.attn(query, query, query, need_weights=False)[0]
        mixed = mixed + self.ffn(self.norm_ffn(mixed))
        return states + self.up(mixed)


@register_head("cross_dim")
class CrossDimHead(LinearHead):
    def __init__(self, hidden_size: int, dropout: float = 0.1, mixer_dim: int = 512, num_heads: int = 8, ffn_mult: float = 2.0, **kwargs):
        super().__init__(hidden_size, dropout, **kwargs)
        self.mixer = CrossDimensionMixer(hidden_size, mixer_dim, num_heads, ffn_mult, dropout)

    def forward(self, states, extras=None):
        return self.project(self.mixer(states))


class CosineClassifier(nn.Module):
    """``exp(logit_scale) * cos(x, prototype_c)``; ``weight`` holds the (unnormalised) prototypes."""

    def __init__(self, hidden_size: int, num_classes: int, scale_init: float = 16.0, max_scale: float = 100.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, hidden_size))
        nn.init.normal_(self.weight, std=hidden_size**-0.5)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(scale_init)))
        self.max_log_scale = math.log(max_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.logit_scale.clamp(max=self.max_log_scale).exp()
        return scale * F.normalize(x, dim=-1) @ F.normalize(self.weight, dim=-1).t()


@register_head("cosine")
class CosineHead(PerDimensionHead):
    def __init__(self, hidden_size: int, dropout: float = 0.1, scale_init: float = 16.0, max_scale: float = 100.0, **kwargs):
        self.scale_init, self.max_scale = scale_init, max_scale
        super().__init__(hidden_size, dropout, **kwargs)

    def make(self, hidden_size, num_classes):
        return nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Dropout(self.dropout), CosineClassifier(hidden_size, num_classes, self.scale_init, self.max_scale)
        )


def make_head(hidden_size: int, num_classes: int, head_type: str = "linear", dropout: float = 0.1, mlp_size: int = 1024) -> nn.Module:
    """Legacy single-dimension factory (kept for callers of the Phase 0 API)."""
    head = build_head(head_type, hidden_size, dropout, **({"mlp_size": mlp_size} if head_type == "mlp" else {}))
    return head.make(hidden_size, num_classes) if isinstance(head, PerDimensionHead) else head
