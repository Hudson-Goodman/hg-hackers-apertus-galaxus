"""Jevified Apertus-v1.5-8B: one forward pass, six decision slots, six classification heads, no token generation.

- The backbone is the Apertus 1.5 text decoder (``model.model.language_model``) in bf16 with LoRA adapters.
- Image tokens arrive as ordinary visual token ids (cached Emu3.5 codes); the fp32 vision tokenizer is only needed
  to produce codes and is never cast to half precision.
- Six learned query embeddings replace the input embeddings of six slot positions at the end of the prompt (no
  vocabulary resize: Apertus 1.5 has a pruned LM head and forbids ``resize_token_embeddings``). Their final hidden
  states feed six heads with 13/3/10/2/6/7 logits.
- The language-model head (131,072 x 4,096, logits padded to 266,752) is never called: it is replaced by a guard
  that raises, which also frees about 1 GB of VRAM.
- Optional auxiliary soft tokens (for example frozen DINOv2 features) are projected into the embedding space at
  reserved slots, so Apertus itself reads them.

Heads are pluggable (``src/heads.py``, ``--head-type``): any ``MultiDimensionHead`` maps the ``(B, 6, H)`` decision
states to the six logit vectors. With ``semantic_head_init`` their class rows start at the LM-head rows of the class
names, read before the LM head is dropped.

Saved artefacts (``save_pretrained``): ``adapter/`` (PEFT LoRA), ``jev_heads.safetensors`` (decision embeddings,
heads, aux projection) and ``jev_config.json`` (``head_type``, ``head_kwargs``, prompt and aux settings).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .constants import CLASSES, DECISION_TOKENS, DEFAULT_MODEL_ID, DIMENSIONS
from .heads import MultiDimensionHead, build_head, make_head, semantic_class_vectors  # noqa: F401 - make_head: legacy re-export

DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj")
HEADS_FILE = "jev_heads.safetensors"
CONFIG_FILE = "jev_config.json"
ADAPTER_DIR = "adapter"


class LMHeadGuard(nn.Module):
    """Stands in for the LM head: calling it is a bug in the single-pass classifier."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError("lm_head was called: the Jevified classifier must read hidden states only")


class JevifiedApertusModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int | None = None,
        head_type: str = "linear",
        head_dropout: float = 0.1,
        decision_init: torch.Tensor | None = None,
        aux_dim: int = 0,
        config: Mapping | None = None,
        head_kwargs: Mapping | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        hidden_size = hidden_size or backbone.config.hidden_size
        self.hidden_size = hidden_size
        if decision_init is None:
            weight = self.input_embeddings.weight.detach()
            sample = weight[torch.randint(0, weight.shape[0], (4096,), device=weight.device)].float()  # no full fp32 copy
            decision_init = torch.randn(len(DIMENSIONS), hidden_size) * float(sample.std())
        self.decision_embeddings = nn.Parameter(decision_init.detach().float().clone())
        head_kwargs = dict(head_kwargs or {})
        self.heads: MultiDimensionHead = build_head(head_type, hidden_size, dropout=head_dropout, **head_kwargs)
        self.aux_proj = (
            nn.Sequential(nn.LayerNorm(aux_dim), nn.Linear(aux_dim, hidden_size)) if aux_dim else None
        )
        self.config = dict(config or {})
        self.config.update(
            {
                "hidden_size": hidden_size,
                "head_type": head_type,
                "head_dropout": head_dropout,
                "head_kwargs": head_kwargs,
                "aux_dim": aux_dim,
                "dimensions": list(DIMENSIONS),
                "classes": CLASSES,
                "decision_tokens": list(DECISION_TOKENS),
            }
        )

    @property
    def input_embeddings(self) -> nn.Embedding:
        return self.backbone.get_input_embeddings()

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        lora = [parameter for name, parameter in self.backbone.named_parameters() if parameter.requires_grad]
        heads = [self.decision_embeddings, *self.heads.parameters()]
        if self.aux_proj is not None:
            heads += list(self.aux_proj.parameters())
        return {"lora": lora, "heads": heads}

    def build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        decision_positions: torch.Tensor,
        aux_positions: torch.Tensor | None = None,
        aux: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embeddings = self.input_embeddings(input_ids)
        batch = torch.arange(input_ids.shape[0], device=input_ids.device)
        rows = batch[:, None].expand_as(decision_positions).reshape(-1)
        values = self.decision_embeddings.to(embeddings.dtype).repeat(input_ids.shape[0], 1)
        embeddings = embeddings.index_put((rows, decision_positions.reshape(-1)), values)
        if self.aux_proj is not None and aux is not None and aux_positions is not None and aux_positions.numel():
            projected = self.aux_proj(aux.float()).to(embeddings.dtype)  # (B, n_aux, H)
            aux_rows = batch[:, None].expand_as(aux_positions).reshape(-1)
            embeddings = embeddings.index_put((aux_rows, aux_positions.reshape(-1)), projected.reshape(-1, self.hidden_size))
        return embeddings

    def final_hidden(self, input_ids, attention_mask, decision_positions, aux_positions=None, aux=None) -> torch.Tensor:
        """(B, L, H) final hidden states of one forward pass of the decoder (no LM head)."""
        embeddings = self.build_inputs_embeds(input_ids, decision_positions, aux_positions, aux)
        outputs = self.backbone(inputs_embeds=embeddings, attention_mask=attention_mask, use_cache=False)
        return outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

    def decision_states(self, input_ids, attention_mask, decision_positions, aux_positions=None, aux=None) -> torch.Tensor:
        """(B, 6, H) final hidden states at the decision slots, from one forward pass of the decoder."""
        hidden = self.final_hidden(input_ids, attention_mask, decision_positions, aux_positions, aux)
        batch = torch.arange(input_ids.shape[0], device=input_ids.device)[:, None]
        return hidden[batch, decision_positions]

    def head_extras(self, hidden, input_ids, attention_mask, aux_positions=None) -> dict[str, torch.Tensor]:
        """Optional pooled states for heads that ask for them (``MultiDimensionHead.wants_extras``)."""
        wanted = set(getattr(self.heads, "wants_extras", ()))
        extras = {}
        if "image_mean" in wanted:
            offset = self.config.get("image_token_offset")
            if offset is None:
                raise ValueError("image_mean needs image_token_offset in the model config")
            visual = ((input_ids >= int(offset)) & attention_mask.bool()).unsqueeze(-1).to(hidden.dtype)
            extras["image_mean"] = (hidden * visual).sum(1) / visual.sum(1).clamp_min(1.0)
        if "aux_states" in wanted and aux_positions is not None and aux_positions.numel():
            batch = torch.arange(input_ids.shape[0], device=input_ids.device)[:, None]
            extras["aux_states"] = hidden[batch, aux_positions]
        return extras

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decision_positions: torch.Tensor,
        aux_positions: torch.Tensor | None = None,
        aux: torch.Tensor | None = None,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        hidden = self.final_hidden(input_ids, attention_mask, decision_positions, aux_positions, aux)
        batch = torch.arange(input_ids.shape[0], device=input_ids.device)[:, None]
        states = hidden[batch, decision_positions]
        extras = self.head_extras(hidden, input_ids, attention_mask, aux_positions) if self.heads.wants_extras else None
        with torch.autocast(device_type=states.device.type, enabled=False):
            states = states.float()
            extras = {name: value.float() for name, value in extras.items()} if extras else None
            return self.heads(states, extras)

    # ------------------------------------------------------------------------------------------------------------
    # Persistence: only the adapter, the decision embeddings, the heads and a JSON config (~150 MB at r=32)
    # ------------------------------------------------------------------------------------------------------------

    def head_state_dict(self) -> dict[str, torch.Tensor]:
        state = {"decision_embeddings": self.decision_embeddings.detach().float().cpu().contiguous()}
        for name, tensor in self.heads.state_dict().items():
            state[f"heads.{name}"] = tensor.detach().float().cpu().contiguous()
        if self.aux_proj is not None:
            for name, tensor in self.aux_proj.state_dict().items():
                state[f"aux_proj.{name}"] = tensor.detach().float().cpu().contiguous()
        return state

    def save_pretrained(self, directory: str | Path, extra_config: Mapping | None = None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if hasattr(self.backbone, "peft_config"):
            self.backbone.save_pretrained(str(directory / ADAPTER_DIR))
        save_file(self.head_state_dict(), str(directory / HEADS_FILE))
        config = {**self.config, **(extra_config or {})}
        (directory / CONFIG_FILE).write_text(json.dumps(config, indent=1, default=str))

    @classmethod
    def from_pretrained(cls, directory: str | Path, backbone: nn.Module, is_trainable: bool = False) -> "JevifiedApertusModel":
        """Attach a saved adapter + heads to a freshly loaded (un-wrapped) backbone."""
        directory = Path(directory)
        config = json.loads((directory / CONFIG_FILE).read_text())
        if config.get("classes") and config["classes"] != CLASSES:
            raise ValueError("the saved heads were trained with a different class list")
        if (directory / ADAPTER_DIR).exists():
            from peft import PeftModel

            backbone = PeftModel.from_pretrained(backbone, str(directory / ADAPTER_DIR), is_trainable=is_trainable)
        model = cls(
            backbone,
            hidden_size=config["hidden_size"],
            head_type=config["head_type"],
            head_dropout=config["head_dropout"],
            decision_init=torch.zeros(len(DIMENSIONS), config["hidden_size"]),
            aux_dim=config.get("aux_dim", 0),
            config=config,
            head_kwargs=config.get("head_kwargs") or {},  # absent in Phase 0 checkpoints: defaults
        )
        state = load_file(str(directory / HEADS_FILE))
        with torch.no_grad():
            model.decision_embeddings.copy_(state["decision_embeddings"])
        model.heads.load_state_dict({name[len("heads.") :]: tensor for name, tensor in state.items() if name.startswith("heads.")})
        if model.aux_proj is not None:
            model.aux_proj.load_state_dict({name[len("aux_proj.") :]: tensor for name, tensor in state.items() if name.startswith("aux_proj.")})
        return model


# ----------------------------------------------------------------------------------------------------------------
# Loading Apertus 1.5
# ----------------------------------------------------------------------------------------------------------------


def find_text_backbone(full_model: nn.Module) -> nn.Module:
    """The decoder stack that returns ``last_hidden_state`` (no LM head)."""
    for path in ("model.language_model", "language_model", "model.text_model", "model"):
        module = full_model
        for attribute in path.split("."):
            module = getattr(module, attribute, None)
            if module is None:
                break
        if module is not None and hasattr(module, "layers") and hasattr(module, "get_input_embeddings"):
            return module
    if hasattr(full_model, "layers") and hasattr(full_model, "get_input_embeddings"):
        return full_model
    raise RuntimeError("could not locate the text decoder of the model; inspect it with benchmark_apertus.py")


def find_vision_tokenizer(full_model: nn.Module) -> nn.Module | None:
    for path in ("model.vision_tokenizer", "vision_tokenizer", "model.vqmodel", "vqmodel"):
        module = full_model
        for attribute in path.split("."):
            module = getattr(module, attribute, None)
            if module is None:
                break
        if module is not None:
            return module
    return None


def ensure_vision_tokenizer_fp32(full_model: nn.Module) -> nn.Module | None:
    """Keep the Emu3.5 tokenizer in float32 (bf16 flips ~8% of codes) and assert it."""
    tokenizer = find_vision_tokenizer(full_model)
    if tokenizer is not None:
        tokenizer.float()
        dtypes = {parameter.dtype for parameter in tokenizer.parameters()} | {buffer.dtype for buffer in tokenizer.buffers() if buffer.is_floating_point()}
        if dtypes - {torch.float32}:
            raise RuntimeError(f"vision tokenizer is not float32: {dtypes}")
    return tokenizer


def strip_for_classification(full_model: nn.Module, keep_vision_tokenizer: bool = True) -> None:
    """Replace the LM head by a guard and drop modules the classifier never runs (audio, optionally vision)."""
    if hasattr(full_model, "lm_head"):
        full_model.lm_head = LMHeadGuard()
    inner = getattr(full_model, "model", None)
    if inner is not None and hasattr(inner, "audio_tokenizer"):
        inner.audio_tokenizer = None
    if not keep_vision_tokenizer and inner is not None and hasattr(inner, "vision_tokenizer"):
        inner.vision_tokenizer = None


def load_full_model(
    model_id: str,
    revision: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    attn_implementation: str | dict | None = None,
) -> nn.Module:
    """The full Apertus 1.5 model via the first auto class that accepts it, in eval mode, tokenizer verified fp32.

    ``attn_implementation=None`` is transformers' per-sub-model default: SDPA for the decoder, eager for the Emu3.5
    vision tokenizer. Do not pass ``"sdpa"``: a string applies to every sub-model, and the vision tokenizer (whose
    convolutional attention block has no SDPA dispatch) makes ``from_pretrained`` raise (first GPU job, 27 Nov).
    """
    import transformers

    errors = []
    for loader_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        try:
            loader = getattr(transformers, loader_name)
            full_model = loader.from_pretrained(
                model_id, revision=revision, dtype=dtype, device_map={"": device}, attn_implementation=attn_implementation
            )
            break
        except Exception as error:  # noqa: BLE001 - try the next auto class, report all failures at the end
            errors.append(f"{loader_name}: {type(error).__name__}: {error}")
    else:
        raise RuntimeError("could not load the model:\n" + "\n".join(errors))
    full_model.eval()
    ensure_vision_tokenizer_fp32(full_model)
    return full_model


def load_apertus(
    model_id: str = DEFAULT_MODEL_ID,
    revision: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    attn_implementation: str | dict | None = None,
):
    """``(full_model, processor)`` with the vision tokenizer verified in float32 and everything else in ``dtype``."""
    from transformers import AutoProcessor

    from .testing import TINY_MODEL_ID

    if model_id == TINY_MODEL_ID:  # CPU smoke runs without a weights download (see src/testing.py)
        from .testing import FakeProcessor, tiny_model

        return tiny_model().to(device), FakeProcessor()

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    full_model = load_full_model(model_id, revision, dtype, device, attn_implementation)
    return full_model, processor


def load_vision_tokenizer(model_id: str = DEFAULT_MODEL_ID, revision: str | None = None, device: str = "cuda") -> nn.Module:
    """Only the fp32 Emu3.5 tokenizer (about 1 GB), from its own safetensors file, for code caching."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig

    from .testing import TINY_MODEL_ID

    if model_id == TINY_MODEL_ID:
        from .testing import tiny_model

        return find_vision_tokenizer(tiny_model()).to(device)

    config = AutoConfig.from_pretrained(model_id, revision=revision)
    try:
        from transformers.models.apertus1p5.modeling_apertus1p5 import Apertus1p5VisionTokenizerModel

        tokenizer = Apertus1p5VisionTokenizerModel(config.vision_tokenizer_config)
        path = hf_hub_download(model_id, "model-vision_tokenizer-model.safetensors", revision=revision)
        state = load_file(path)
        marker = "vision_tokenizer."
        state = {name.split(marker, 1)[1] if marker in name else name: tensor for name, tensor in state.items()}
        missing, unexpected = tokenizer.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"missing keys {missing[:5]}")
        if unexpected:
            print(f"vision tokenizer: ignoring {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
        return tokenizer.float().eval().to(device)
    except Exception as error:  # noqa: BLE001 - fall back to the full model, slower but certain
        print(f"standalone vision tokenizer load failed ({error}); loading the full model instead")
        full_model, _ = load_apertus(model_id, revision=revision, device=device)
        return find_vision_tokenizer(full_model)


def decision_init_from_text(tokenizer, embeddings: nn.Embedding) -> torch.Tensor:
    """Initialise each decision query at the mean embedding of its dimension's name ("text classification", ...)."""
    rows = []
    weight = embeddings.weight.detach()  # stays bf16: only the selected rows are upcast (the table is 266,752 x 4,096)
    for dimension in DIMENSIONS:
        ids = tokenizer(dimension.replace("_", " "), add_special_tokens=False)["input_ids"]
        ids = [index for index in ids if index < weight.shape[0]] or [0]
        rows.append(weight[torch.tensor(ids, device=weight.device)].float().mean(0))
    return torch.stack(rows).cpu()


def add_lora(
    backbone: nn.Module,
    r: int = 32,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules=DEFAULT_LORA_TARGETS,
    seed: int = 42,
) -> nn.Module:
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    targets = target_modules if target_modules == "all-linear" else list(target_modules)
    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets, bias="none")
    return get_peft_model(backbone, config)


def build_jev_model(
    full_model: nn.Module,
    tokenizer=None,
    lora_r: int = 32,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_targets=DEFAULT_LORA_TARGETS,
    head_type: str = "linear",
    head_dropout: float = 0.1,
    gradient_checkpointing: bool = True,
    aux_dim: int = 0,
    keep_vision_tokenizer: bool = True,
    config: Mapping | None = None,
    seed: int = 42,
    head_kwargs: Mapping | None = None,
    semantic_head_init: bool = False,
    semantic_init_scale: float = 1.0,
) -> JevifiedApertusModel:
    """Freeze Apertus, add LoRA to the text decoder, attach decision slots and heads (heads in float32).

    ``semantic_head_init``: the class rows of the heads' output layers start at the (normalised, rescaled) mean
    LM-head row of each class phrase. The rows are read *here, before* ``strip_for_classification`` installs the
    ``LMHeadGuard`` (which frees the LM head), so the LM head is never called.
    """
    backbone = find_text_backbone(full_model)
    class_vectors = None
    if semantic_head_init:
        lm_head = getattr(full_model, "lm_head", None)
        if tokenizer is None or not hasattr(lm_head, "weight"):
            raise ValueError("semantic_head_init needs the tokenizer and a model whose lm_head still has its weight")
        class_vectors = semantic_class_vectors(lm_head.weight.detach(), tokenizer)
    strip_for_classification(full_model, keep_vision_tokenizer=keep_vision_tokenizer)
    for parameter in full_model.parameters():
        parameter.requires_grad_(False)
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decision_init = decision_init_from_text(tokenizer, backbone.get_input_embeddings()) if tokenizer is not None else None
    if lora_r > 0:
        backbone = add_lora(backbone, lora_r, lora_alpha, lora_dropout, lora_targets, seed)
    device = next(backbone.parameters()).device
    torch.manual_seed(seed)
    model = JevifiedApertusModel(
        backbone,
        head_type=head_type,
        head_dropout=head_dropout,
        decision_init=decision_init,
        aux_dim=aux_dim,
        head_kwargs=head_kwargs,
        config={
            **(config or {}),
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "lora_targets": lora_targets if isinstance(lora_targets, str) else list(lora_targets),
            "semantic_head_init": semantic_head_init,
        },
    )
    if class_vectors is not None:
        initialised = model.heads.init_from_class_vectors(class_vectors, semantic_init_scale)
        print(f"semantic head init: {initialised} class rows from the LM head" + ("" if initialised else f" (unsupported by head_type={head_type!r})"))
    model.decision_embeddings.data = model.decision_embeddings.data.to(device)
    model.heads.to(device=device, dtype=torch.float32)
    if model.aux_proj is not None:
        model.aux_proj.to(device=device, dtype=torch.float32)
    return model


def load_for_inference(
    checkpoint_dir: str | Path, device: str = "cuda", keep_vision_tokenizer: bool = True, merge_lora: bool = True
):
    """``(jev_model, full_model, processor, config)`` ready for ``predict.py``; LoRA merged into bf16 weights."""
    config = json.loads((Path(checkpoint_dir) / CONFIG_FILE).read_text())
    full_model, processor = load_apertus(config.get("model_id", DEFAULT_MODEL_ID), revision=config.get("model_revision"), device=device)
    backbone = find_text_backbone(full_model)
    strip_for_classification(full_model, keep_vision_tokenizer=keep_vision_tokenizer)
    model = JevifiedApertusModel.from_pretrained(checkpoint_dir, backbone)
    if merge_lora and hasattr(model.backbone, "merge_and_unload"):
        model.backbone = model.backbone.merge_and_unload()
    model.decision_embeddings.data = model.decision_embeddings.data.to(device)
    model.heads.to(device)
    if model.aux_proj is not None:
        model.aux_proj.to(device)
    model.eval()
    return model, full_model, processor, config


# ----------------------------------------------------------------------------------------------------------------
# Optional auxiliary image encoder (DINOv2 soft tokens), off by default
# ----------------------------------------------------------------------------------------------------------------


DEFAULT_AUX_ENCODER = "facebook/dinov2-with-registers-base"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def valid_aux_tokens(n_tokens: int) -> bool:
    """1 (global token only) or 1 + k*k (global + a k x k grid): 1, 2, 5, 10, 17, ..."""
    cells = round(max(0, n_tokens - 1) ** 0.5)
    return n_tokens >= 1 and (n_tokens == 1 or cells * cells == n_tokens - 1)


class AuxImageEncoder:
    """Frozen open-weights image encoder whose features become ``n_tokens`` soft tokens read by Apertus.

    Tokens: one global token (the CLS embedding; for encoders without CLS, e.g. SigLIP, the pooled output or the
    patch mean), plus for ``n_tokens = 1 + k*k`` the patch grid average-pooled to ``k x k`` cells in row-major order
    (``n_tokens=5``: 2x2, ``17``: 4x4, which keeps left/right/top/bottom layout for ``perspective``).

    Register tokens (``facebook/dinov2-with-registers-*``: 4) sit between CLS and the patches and are skipped. The
    layout is derived from the pixel grid (``patch_size``) and checked, so a wrong guess raises instead of silently
    pooling registers into the grid.

    Input images are letterboxed onto a white ``image_size`` square (``image_prep.aux_image``), never cropped.
    Outputs are float32 values rounded to float16, so on-the-fly features equal the float16 disk cache exactly.
    ``model_id="dummy-aux"`` (or ``model=``) gives a tiny random DINOv2 for CPU tests and smoke runs.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_AUX_ENCODER,
        n_tokens: int = 1,
        device: str = "cuda",
        dtype: torch.dtype | None = None,
        image_size: int = 224,
        model: nn.Module | None = None,
        image_mean=IMAGENET_MEAN,
        image_std=IMAGENET_STD,
    ):
        from .testing import DUMMY_AUX_ID

        if not valid_aux_tokens(n_tokens):
            raise ValueError(f"aux n_tokens must be 1 or 1 + k*k (1, 5, 17, ...), got {n_tokens}")
        device = str(device)
        dtype = dtype or (torch.float16 if device.startswith("cuda") else torch.float32)
        if model is None and model_id == DUMMY_AUX_ID:
            from .testing import tiny_aux_model

            model = tiny_aux_model()
        if model is None:
            from transformers import AutoImageProcessor, AutoModel

            processor = AutoImageProcessor.from_pretrained(model_id)
            image_mean, image_std = processor.image_mean, processor.image_std
            model = AutoModel.from_pretrained(model_id, dtype=dtype)
            model = getattr(model, "vision_model", model)  # SigLIP / CLIP checkpoints: the vision tower only
        if model_id == DUMMY_AUX_ID:
            image_size = int(model.config.image_size)
        self.model = model.to(device=device, dtype=dtype).eval()
        self.model_id = model_id
        self.n_tokens = n_tokens
        self.device = device
        self.dtype = dtype
        self.image_size = image_size
        self.dim = int(self.model.config.hidden_size)
        self.n_register = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.patch_size = int(getattr(self.model.config, "patch_size", 0) or 0)
        self.mean = torch.tensor(image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(image_std, dtype=torch.float32).view(1, 3, 1, 1)

    def pixels(self, images) -> torch.Tensor:
        """Prepared ``image_size`` squares (PIL images or HxWx3 uint8 arrays/tensors) -> normalised (B, 3, S, S)."""
        import numpy as np

        from .image_prep import letterbox_square

        arrays = []
        for image in images:
            if not isinstance(image, (np.ndarray, torch.Tensor)):
                if image.size != (self.image_size, self.image_size):
                    image = letterbox_square(image.convert("RGB"), self.image_size)
                image = np.asarray(image, dtype=np.uint8)
            arrays.append(torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()))
        batch = torch.stack(arrays).permute(0, 3, 1, 2).float() / 255.0
        return (batch - self.mean) / self.std

    def split_tokens(self, hidden: torch.Tensor, grid_hw: tuple[int, int] | None = None, pooled: torch.Tensor | None = None):
        """``(global (B, D), patches (B, gh, gw, D))`` from the encoder's last hidden state."""
        count = hidden.shape[1]
        if grid_hw is None:  # unknown patch size: infer a square grid after CLS + registers, or registers only
            for prefix in (1 + self.n_register, self.n_register):
                side = math.isqrt(max(0, count - prefix))
                if side * side == count - prefix and side > 0:
                    grid_hw = (side, side)
                    break
            else:
                raise RuntimeError(f"cannot infer the patch grid of {count} tokens ({self.n_register} registers)")
        grid_h, grid_w = grid_hw
        prefix = count - grid_h * grid_w
        if prefix == 1 + self.n_register:
            global_token = hidden[:, 0]
        elif prefix == self.n_register:  # no CLS token (SigLIP-style)
            global_token = pooled if pooled is not None and pooled.dim() == 2 else hidden[:, prefix:].mean(1)
        else:
            raise RuntimeError(
                f"{count} tokens do not match a {grid_h}x{grid_w} patch grid with {self.n_register} registers (+ optional CLS)"
            )
        patches = hidden[:, prefix:]
        assert patches.shape[1] == grid_h * grid_w
        return global_token, patches.reshape(hidden.shape[0], grid_h, grid_w, hidden.shape[-1])

    def tokens(self, hidden: torch.Tensor, grid_hw=None, pooled=None) -> torch.Tensor:
        global_token, patches = self.split_tokens(hidden, grid_hw, pooled)
        tokens = [global_token.float()[:, None]]
        if self.n_tokens > 1:
            cells = math.isqrt(self.n_tokens - 1)
            grid = torch.nn.functional.adaptive_avg_pool2d(patches.permute(0, 3, 1, 2).float(), cells)
            tokens.append(grid.flatten(2).transpose(1, 2))
        return torch.cat(tokens, dim=1).to(torch.float16).float()

    @torch.inference_mode()
    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, 3, S, S) normalised pixels -> (B, n_tokens, dim) float32 (float16-exact)."""
        outputs = self.model(pixel_values=pixels.to(self.device, self.dtype))
        grid_hw = (pixels.shape[-2] // self.patch_size, pixels.shape[-1] // self.patch_size) if self.patch_size else None
        return self.tokens(outputs.last_hidden_state, grid_hw, getattr(outputs, "pooler_output", None)).cpu()

    def __call__(self, images) -> torch.Tensor:
        return self.encode_pixels(self.pixels(images))
