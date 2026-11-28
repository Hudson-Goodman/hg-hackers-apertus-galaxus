"""FP8 (e4m3) inference for the decoder's linear layers, dependency-free (torch._scaled_mm, Ada/Hopper GPUs: L40S, RTX 40xx).

Weights: per-output-channel scale, quantized once after the LoRA merge. Activations: per-token scale, computed on the fly
(dynamic). Matmul in FP8 tensor cores, output and bias in bf16. Only the decoder's attention/MLP projections are
converted; embeddings, norms, the fp32 Emu3.5 vision tokenizer, lm_head and the pointer head stay as they are.
"""
import torch

E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448


class FP8Linear(torch.nn.Module):
    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.detach().float()
        s = (w.abs().amax(dim=1, keepdim=True) / E4M3_MAX).clamp(min=1e-12)          # (out, 1)
        self.register_buffer("w8", (w / s).to(torch.float8_e4m3fn))                    # (out, in) row-major
        self.register_buffer("sw", s.t().contiguous())                                  # (1, out) for scale_b
        self.bias = None if lin.bias is None else torch.nn.Parameter(lin.bias.detach().to(torch.bfloat16), requires_grad=False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        shp = x.shape; x2 = x.reshape(-1, shp[-1]); M = x2.shape[0]
        pad = (-M) % 16  # _scaled_mm wants every dim a multiple of 16
        if pad: x2 = torch.nn.functional.pad(x2, (0, 0, 0, pad))
        sx = (x2.abs().amax(dim=1, keepdim=True).float() / E4M3_MAX).clamp(min=1e-12)   # (M, 1)
        x8 = (x2.float() / sx).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(x8, self.w8.t(), scale_a=sx, scale_b=self.sw, bias=self.bias, out_dtype=torch.bfloat16)
        return y[:M].reshape(*shp[:-1], self.out_features)


def convert(model, pattern=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj", "mlp.gate_proj")):
    """Replace the decoder projections of `model` (any module tree containing language_model.layers.*) in place.
    Returns the number of converted layers; frees the bf16 weights."""
    names = [n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear) and ".layers." in n
             and "language_model" in n and n.endswith(pattern)]
    for n in names:
        parent, child = n.rsplit(".", 1); p = model.get_submodule(parent)
        setattr(p, child, FP8Linear(getattr(p, child)))
    torch.cuda.empty_cache()
    return len(names)
