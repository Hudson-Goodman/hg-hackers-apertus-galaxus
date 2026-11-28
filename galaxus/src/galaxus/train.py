"""Visual-Jev port on Apertus 1.5 8B: LoRA, one sequence per image with six question blocks. Readout (--head):
  letters: option-letter LM-head logits at the six `Answer:` positions (default);
  pointer: bilinear score between the decision state (hidden at ':') and each option's own state (hidden at the end of its
           option line), optionally with gated late fusion of image-statistics features (--feat).
Same layout for train and inference. Product-grouped holdout, repeat-factor
sampling, context dropout, per-epoch holdout eval (macro F1 per dimension, metric.py semantics).
  python train.py --ntrain 1200 --epochs 2 --px 256 --nhold 300
"""
import argparse, csv, glob, json, math, random, shutil, time, collections, torch, torch.nn.functional as F
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
import prompts as P
import preproc_hook as PH  # opt-in: --splits, --features_parquet, --mirror_aug; plus the logits .npz export

ap = argparse.ArgumentParser()
ap.add_argument("--ntrain", type=int, default=1200); ap.add_argument("--nhold", type=int, default=300)
ap.add_argument("--fp8", action="store_true", help="with --bf16 and --eval_only/--predict: FP8 (e4m3) decoder projections after the LoRA merge (fp8.py; Ada/Hopper)")
ap.add_argument("--temps", default="", help="--predict: json {dim: temperature} for the probabilities in <pred_out>.jev.jsonl (labels unchanged)")
ap.add_argument("--sort_len",action="store_true", help="--predict with --bs > 1: batch images of similar aspect ratio / prompt length (less padding); output keeps input order")
ap.add_argument("--orient_batch", action="store_true",help="--bs > 1: compute the live Orient cues of a batch in one forward (default: one image at a time)")
ap.add_argument("--seed", type=int, default=0, help="training draw/shuffle/augmentation seed (use a new one when warm-starting another epoch with --load)")
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--px", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--r", type=int, default=16)
ap.add_argument("--ga", type=int, default=8); ap.add_argument("--ctx_drop", type=float, default=0.15)
ap.add_argument("--head", choices=["letters", "pointer"], default="letters")
ap.add_argument("--shuffle", action="store_true", help="shuffle option order per image in training (pointer arm default recommendation)")
ap.add_argument("--feat", action="store_true", help="gated late fusion of image-statistics features into the pointer decision embedding")
ap.add_argument("--mask", action="store_true", help="bev-style layout: options mutually blind and position-identical, blocks blind to each other, no letters (needs --head pointer)")
ap.add_argument("--selftest", action="store_true", help="numerical invariance checks of the --mask layout, then exit")
ap.add_argument("--head_lr", type=float, default=1e-3); ap.add_argument("--hproj", type=int, default=512)
ap.add_argument("--save_every", type=int, default=0, help="also save lora_s<step> + pointer_s<step>.pt every N images (restart points; warm-start later with --load <out> --tag s<step>)")
ap.add_argument("--bs", type=int, default=1, help="images per forward pass (train, eval, predict); right-padded batch with the per-image layout masks. Must divide --ga (and --save_every)")
ap.add_argument("--batchtest", action="store_true", help="check that --bs batched scores match one-image scores on a few holdout images, then exit")
ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--out", default="/home/codegott/galaxus/runs/r1")
ap.add_argument("--root", default="/home/codegott/galaxus/data/raw/")
ap.add_argument("--load", default="", help="run dir to load lora_<tag> + pointer_<tag>.pt from"); ap.add_argument("--tag", default="ep0")
ap.add_argument("--eval_only", action="store_true", help="with --load: evaluate on the holdout (saves logits), then exit")
ap.add_argument("--predict", default="", help="CSV to predict (image_id, image_path, product_title, ...); needs --load, --images, --pred_out")
ap.add_argument("--images", default="", help="directory holding the images of --predict (matched by file name)")
ap.add_argument("--pred_out", default=""); ap.add_argument("--bias", default="", help="json {dim: {class: additive logit bias}} applied before argmax")
ap.add_argument("--base_eval", action="store_true", help="evaluate before training (zero-shot anchor)")
ap.add_argument("--sample_replace", action="store_true", help="draw each epoch with replacement (repeat-factor oversampling); automatic when --ntrain >= the train pool")
ap.add_argument("--area_resize", action="store_true", help="resize to about px*px pixels, aspect kept, sides multiples of 16 (default: thumbnail, longest side = px); pass it at predict too")
ap.add_argument("--loss_norm", choices=["fixed", "scored"], default="fixed", help="fixed: summed CE / 6, every scored cell weighs the same; scored: / the image's scored dims (old)")
ap.add_argument("--logit_adj", type=float, default=0.0, help="tau of logit-adjusted CE: training logits + tau*log(epoch class prior), aims at macro F1 (0 = off)")
ap.add_argument("--model", default="", help="HF id or local snapshot (default: the codegott hf-cache snapshot if present, else swiss-ai/Apertus-v1.5-8B)")
ap.add_argument("--bf16", action="store_true", help="bf16 weights instead of 4-bit NF4 (L40S/H100); LoRA is merged for --eval_only/--predict")
ap.add_argument("--no_gc", action="store_true", help="no gradient checkpointing (faster when memory allows, e.g. 80 GB)")
ap.add_argument("--orient_mlp", action="store_true", help="orient: 2-layer MLP (no -> 256 -> GELU -> D) for the cue instead of a linear map")
ap.add_argument("--orient_cues", default="", help="orient: comma-separated cue .npz from orient_cue.py, TRAIN FIRST (its mean/std scale all); "
                "adds a gated Orient Anything cue to the perspective decision (needs --head pointer)")  # orient
ap.add_argument("--orient_live", default="", choices=["", "v2", "v1_large", "v1_small"], help="orient: compute the cue at runtime for images missing from --orient_cues "
                "(the final run); must be the model the train cues were made with")
ap.add_argument("--orient_v2_repo", default="", help="orient: Orient-Anything-V2 checkout (for --orient_live v2)")
ap.add_argument("--splits", default="", help="splits.json of jev-pipeline-preproc (src.splits): validate on all of fold 0, train on folds 1-4 (instead of --nhold)")
ap.add_argument("--features_parquet", default="", help="comma-separated features_<part>.parquet (jev-pipeline-preproc Phase D): image facts, OCR and language lines in the prompt")
ap.add_argument("--mirror_aug", action="store_true", help="mirror left/right-perspective training images half the time (label, text targets, features and orient cue follow)")
ap.add_argument("--serve", type=int, default=0, help="with --load: keep the model loaded and serve live scoring on this port (serve.py; no train.csv needed)")
ap.add_argument("--weight_decay", type=float, default=0.0, help="AdamW weight decay (e.g. 0.01 for multi-epoch runs)")
ap.add_argument("--label_smoothing", type=float, default=0.0, help="CE label smoothing (e.g. 0.03 against overconfidence)")
ap.add_argument("--sched", choices=["linear", "cosine"], default="linear", help="LR decay after the warmup (both end at 0.05x)")
ap.add_argument("--orient_gate_init", type=float, default=0.0, help="orient: initial Pointer.gate_o (0 = no gradient into g_o at step 0; e.g. 0.2 with --orient_mlp)")
ap.add_argument("--eval_every", type=int, default=0, help="also evaluate the holdout every N training images (0 = end of epoch only); the best eval is kept as lora_best + pointer_best.pt")
ap.add_argument("--prompt_mode", choices=["short", "full"], default="short", help="prompts.MODE: short hints or full guideline definitions (pass it again at eval/predict)")
ap.add_argument("--full_train", action="store_true", help="train on every scored train.csv row (no holdout, no holdout eval)")
ap.add_argument("--label_overrides", default="", help="CSV image_id,dimension,suggested_label of human-verified train.csv fixes; train pool only, never the holdout")
ap.add_argument("--flip_tta_persp", action="store_true", help="holdout eval/--predict: perspective-only mirror TTA (for --mirror_aug models); the orient cue is mirrored, never recomputed")
ap.add_argument("--tta_entropy", type=float, default=0.25, help="--flip_tta_persp: only images with normalised perspective entropy >= this (0 = every perspective-relevant image)")
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)
assert not a.mask or a.head == "pointer", "--mask needs --head pointer"
assert not a.orient_cues or a.head == "pointer", "--orient_cues needs --head pointer"  # orient
assert not a.orient_live or a.orient_cues, "--orient_live needs --orient_cues (the train file gives the standardisation)"  # orient
assert not a.orient_mlp or a.orient_cues, "--orient_mlp needs --orient_cues"
assert not a.orient_gate_init or a.orient_cues, "--orient_gate_init needs --orient_cues"
assert not (a.full_train and (a.eval_only or a.batchtest or a.selftest)), "--full_train has no holdout to evaluate"
if a.orient_cues:  # orient
    import orient_cue; OC = orient_cue.CueTable(a.orient_cues.split(","))
    print(f"orient cues: {len(OC.table)} images, {OC.dim} numbers", flush=True)
    if a.orient_live: OC.enable_live(a.orient_live, "cuda", a.orient_v2_repo or None)
else: OC = None
P.LETTERED = not a.mask; P.MODE = a.prompt_mode
TRAINING = not (a.eval_only or a.predict or a.selftest or a.batchtest or a.serve)
if TRAINING:  # --bs only constrains training (an --eval_only/--predict at --bs 16 must not trip over a training --ga)
    assert a.ga % a.bs == 0 and (not a.save_every or a.save_every % a.bs == 0), "--bs must divide --ga and --save_every"
    assert not a.eval_every or a.eval_every % a.bs == 0, "--bs must divide --eval_every"
import os; os.makedirs(a.out, exist_ok=True)
if a.root: a.root = os.path.join(a.root, "")
def log(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); open(a.out + "/log.txt", "a").write(s + "\n")
if a.load and not (a.features_parquet or a.serve) and os.path.exists(f"{a.load}/features_formatter.txt"):  # --serve: features per frame
    raise SystemExit(f"{a.load} was trained with --features_parquet: pass it again (with the parquet of the images to score)")
if a.load and not TRAINING and os.path.exists(f"{a.load}/args.json"):  # runs without args.json predate --prompt_mode (short)
    saved = json.load(open(f"{a.load}/args.json"))
    if saved.get("prompt_mode", "short") != a.prompt_mode: raise SystemExit(f"{a.load} was trained with --prompt_mode {saved.get('prompt_mode', 'short')}: pass it again")
    diff = {k: saved[k] for k in ("px", "area_resize", "mask", "head", "orient_mlp", "feat") if k in saved and saved[k] != getattr(a, k)}
    if diff: log(f"WARNING {a.load}/args.json differs from this command: trained with {diff}")
if a.features_parquet or a.serve:  # train and predict must use the same formatter: it is saved in the run dir and reused on --load
    P.CONTEXT_FN = PH.Features([p for p in a.features_parquet.split(",") if p], a.load, a.out)  # --serve: features added per frame
    log(f"features: {len(P.CONTEXT_FN.table)} images, formatter {P.CONTEXT_FN.formatter}")

path = a.model or next(iter(glob.glob("/home/codegott/galaxus/hf-cache/hub/models--swiss-ai--Apertus-v1.5-8B/snapshots/*")), "swiss-ai/Apertus-v1.5-8B")
proc = AutoProcessor.from_pretrained(path); tok = proc.tokenizer
m = AutoModelForMultimodalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=None if a.bf16 else
    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"))
vt = getattr(getattr(m, "model", m), "vision_tokenizer", None)  # Emu3.5 image tokenizer: in bf16 it flips ~8% of the image codes
if a.bf16 and vt is not None: vt.float()
log("vision tokenizer dtypes", sorted({str(p.dtype) for p in vt.parameters()}) if vt is not None else "not found")
assert not a.bf16 or (vt is not None and all(p.dtype == torch.float32 for p in vt.parameters())), "--bf16: vision tokenizer must be float32"
# no prepare_model_for_kbit_training: it upcasts embeddings and lm_head to fp32 (+4 GB), which spilled the 12 GB card
m.config.use_cache = False
if not a.no_gc: m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
m.enable_input_require_grads()
m = get_peft_model(m, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05,
    target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(up|down)_proj)", task_type="CAUSAL_LM"))
m.print_trainable_parameters()
backbone, head = m.base_model.model.model, m.base_model.model.lm_head
LET_ids = [tok(" " + c, add_special_tokens=False).input_ids for c in P.LETTERS]
assert all(len(x) == 1 for x in LET_ids), "letter tokens are not single tokens"
LET = torch.tensor([x[0] for x in LET_ids]).cuda()
MARK = tok("Answer:", add_special_tokens=False).input_ids

def img_feats(im):
    """20 cheap image statistics (background-ish cues) for late fusion; no learned parts."""
    a = np.asarray(im.resize((64, 64)), dtype=np.float32) / 255
    ring = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[6:-6, :6].reshape(-1, 3), a[6:-6, -6:].reshape(-1, 3)])
    cen = a[16:48, 16:48].reshape(-1, 3); g = a.mean(2)
    edge = float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean())
    hist = np.histogram(g, bins=4, range=(0, 1))[0] / g.size
    f = np.concatenate([ring.mean(0), ring.std(0), cen.mean(0), cen.std(0), [(ring > .95).all(1).mean(), (a > .95).all(2).mean(), edge * 5,
                        min(im.size) / max(im.size)], hist])
    return torch.tensor(f, dtype=torch.float32)

def load(pth):
    im = Image.open(a.root + pth)
    if im.mode in ("RGBA", "LA", "P", "PA") or "transparency" in im.info:
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB")
    if a.area_resize:  # thumbnail caps the LONG side, so wide/tall images lose 30-50% of their image tokens; this keeps the area
        s = a.px / math.sqrt(im.width * im.height); s *= min(1.0, 8 * a.px / (max(im.size) * s))  # long side <= 8*px
        return im.resize(tuple(max(16, round(v * s / 16) * 16) for v in im.size), Image.Resampling.BICUBIC)
    im.thumbnail((a.px, a.px)); return im

def locate(ids, text, ends, starts, qends):
    """Token indices, found by aligning the text's own tokenization inside the full (image + chat-template) id sequence
    (raises if not exact): cpos[d] = last token of every option line incl. its trailing newline, st[d] = first token of the block's question line,
    qe[d] = last token of the question line."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True); T, off = enc["input_ids"], enc["offset_mapping"]
    K = 8; first = next(i for i in range(len(ids)) if ids[i:i + 12] == T[K:K + 12])
    if ids[first:first + len(T) - K] != T[K:]: raise ValueError("text tokens not contiguous in the chat sequence")
    tix = lambda c: first - K + next(i for i, (s0, e0) in enumerate(off) if s0 <= c < e0)
    for d in P.DIMS:  # a block must start exactly on a token boundary or the mask would cut a token in half
        i = tix(starts[d]); assert off[i - first + K][0] == starts[d], f"block {d} does not start on a token boundary"
    cpos, qe = {}, {}
    for d in P.DIMS:  # option k = its '-' token .. the token before the next option's '-' (the newline merge, ')\n' or '\n', stays with the option it follows)
        cs = [(qends[d] if k == 0 else ends[d][k - 1]) + 1 for k in range(len(ends[d]))] + [ends[d][-1] + 1]  # char of each option's '-' and of 'Answer'
        ix = [tix(c) for c in cs]
        for c, i in zip(cs, ix): assert off[i - first + K][0] == c, f"{d}: option/tail boundary is not a token boundary"
        qe[d], cpos[d] = ix[0] - 1, [i - 1 for i in ix[1:]]
    return cpos, {d: tix(starts[d]) for d in P.DIMS}, qe

def layout(T, cpos, st, qe, dpos, dev="cuda"):
    """Additive attention mask [1,1,T,T] (bf16) and position ids [1,T] for the bev-style layout. Prefix (image, context) is
    ordinary causal. Per block: question line sees prefix + itself; each option sees prefix + question + itself only (not its
    siblings), all options restart at the same position; the tail ('Answer:' ... ':') sees its whole block and sits after the
    longest option. Blocks never see each other and each starts at the prefix end, so a block computes exactly what it would
    in a sequence of its own."""
    blk = torch.full((T,), -1); kind = torch.zeros(T, dtype=torch.long); opt = torch.full((T,), -1); pos = torch.arange(T)
    P0 = st[P.DIMS[0]]
    for j, d in enumerate(P.DIMS):
        s0, e = st[d], (st[P.DIMS[j + 1]] - 1 if j + 1 < len(P.DIMS) else T - 1)
        blk[s0:e + 1] = j; kind[s0:qe[d] + 1] = 1; pos[s0:qe[d] + 1] = P0 + torch.arange(qe[d] + 1 - s0)
        base, prev, mx = P0 + qe[d] + 1 - s0, qe[d], 0
        for k, c in enumerate(cpos[d]):
            kind[prev + 1:c + 1] = 2; opt[prev + 1:c + 1] = k; pos[prev + 1:c + 1] = base + torch.arange(c - prev); mx = max(mx, c - prev); prev = c
        kind[prev + 1:e + 1] = 3; pos[prev + 1:e + 1] = base + mx + torch.arange(e - prev)
        assert prev < dpos[j] <= e, "readout ':' is not in the block tail"
    blk, kind, opt, pos = (x.to(dev) for x in (blk, kind, opt, pos))
    i = lambda x: x[:, None]; jx = lambda x: x[None, :]
    idx = torch.arange(T, device=dev)
    rule = torch.where(i(kind) == 1, jx(kind) == 1, torch.where(i(kind) == 2, (jx(kind) == 1) | ((jx(kind) == 2) & (jx(opt) == i(opt))), i(kind) == 3))
    allowed = (jx(idx) <= i(idx)) & ((jx(blk) == -1) | ((jx(blk) == i(blk)) & (i(blk) >= 0) & rule))
    for j, d in enumerate(P.DIMS):  # the readout ':' must see the prefix and its whole block
        assert allowed[dpos[j], :P0].all() and allowed[dpos[j], st[d]:dpos[j] + 1].all(), f"readout of {d} cannot see its block"
    mask = torch.zeros(T, T, dtype=torch.bfloat16, device=dev).masked_fill(~allowed, torch.finfo(torch.bfloat16).min)
    return mask[None, None], pos[None]

def build(r, drop=False, orders=None):
    im = load(r["image_path"]); text, ends, (starts, qends) = P.full_text_ends(r, drop, orders=orders)
    if r["image_id"].endswith(PH.SUFFIX): im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)  # --mirror_aug row
    msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    ids = inp["input_ids"][0].tolist(); dpos = P.readout_positions(ids, MARK)
    inp = {k: v.cuda() for k, v in inp.items()}
    cpos = None
    if a.head == "pointer":
        cpos, st, qe = locate(ids, text, ends, starts, qends)
        if a.mask: inp["attention_mask"], inp["position_ids"] = layout(len(ids), cpos, st, qe, dpos)
    return inp, dpos, cpos, img_feats(im).cuda()

class Pointer(torch.nn.Module):
    """s_k = (Wq LN(d + e_dim + gate*g(f) [+ gate_o*g_o(o) for perspective])) . (Wk LN(c_k)) / sqrt(H) + b_k, fp32.
    Gates start at 0 (= the model without features / without the orient cue); gate_o at --orient_gate_init."""
    def __init__(s, D, H, nf, no=0):
        super().__init__(); s.ln_d, s.ln_c = torch.nn.LayerNorm(D), torch.nn.LayerNorm(D)
        s.Wq, s.Wk = torch.nn.Linear(D, H, bias=False), torch.nn.Linear(D, H, bias=False)
        s.dim_emb = torch.nn.Parameter(torch.zeros(len(P.DIMS), D)); s.bias = torch.nn.Parameter(torch.zeros(len(P.DIMS), 13))
        s.g = torch.nn.ModuleList(torch.nn.Linear(nf, D) for _ in P.DIMS) if a.feat else None
        s.gate = torch.nn.Parameter(torch.zeros(len(P.DIMS))) if a.feat else None; s.H = H
        s.g_o = (torch.nn.Sequential(torch.nn.Linear(no, 256), torch.nn.GELU(), torch.nn.Linear(256, D)) if a.orient_mlp
                 else torch.nn.Linear(no, D)) if no else None  # orient: the perspective lane only (one lane per dimension)
        s.gate_o = torch.nn.Parameter(torch.full((1,), a.orient_gate_init)) if no else None  # orient: 0 by default (--orient_gate_init)
        if no:  # orient: the train mean/std of the cue are saved in pointer_<tag>.pt, so predict cannot mis-scale it
            s.register_buffer("o_mean", torch.tensor(OC.mean, dtype=torch.float32)); s.register_buffer("o_std", torch.tensor(OC.std, dtype=torch.float32))
    def forward(s, hs, dpos, cpos, f, o=None, orders=None):
        out = []
        for j, d in enumerate(P.DIMS):
            x = hs[dpos[j]].float() + s.dim_emb[j]
            if s.g is not None: x = x + s.gate[j] * s.g[j](f)
            if s.g_o is not None and d == "perspective": x = x + s.gate_o[0] * s.g_o(o)  # orient
            q = s.Wq(s.ln_d(x)); C = s.Wk(s.ln_c(hs[cpos[d]].float()))
            b = s.bias[j, :len(cpos[d])] if orders is None else s.bias[j, orders[d]]  # --shuffle: the bias belongs to the class, not the slot
            out.append(C @ q / math.sqrt(s.H) + b)
        return out
ptr = Pointer(m.config.get_text_config().hidden_size, a.hproj, 20, OC.dim if OC else 0).cuda() if a.head == "pointer" else None  # orient: no

def option_scores(r, drop=False, orders=None):
    """List over dims of score vectors in DISPLAY order."""
    inp, dpos, cpos, f = build(r, drop, orders)
    hs = backbone(**inp).last_hidden_state[0]
    o = OC.get(r["image_id"], a.root + r["image_path"]).cuda() if OC is not None else None  # orient: precomputed, looked up by image_id
    if ptr is not None: return ptr(hs, dpos, cpos, f, o, orders)
    lg = head(hs[dpos])[:, LET].float()
    return [lg[j, :len(P.classes(d))] for j, d in enumerate(P.DIMS)]

def collate(items):
    """Right-pad several build() inputs into one batch: token ids, images (padded to a common size; image_sizes crops the
    padding away inside the model), the per-image 4D layout masks (pad rows see only themselves, real rows never see pad
    columns) and position ids. Right padding keeps every readout/option index of build() valid."""
    inps = [it[0] for it in items]; B = len(inps); Ts = [x["input_ids"].shape[1] for x in inps]; T = max(Ts)
    dev = inps[0]["input_ids"].device; pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    extra = set(inps[0]) - {"input_ids", "attention_mask", "position_ids", "pixel_values", "image_sizes"}
    assert not extra, f"--bs: unhandled processor outputs {extra}"
    out = {"input_ids": torch.full((B, T), pad, dtype=inps[0]["input_ids"].dtype, device=dev)}
    for b, x in enumerate(inps): out["input_ids"][b, :Ts[b]] = x["input_ids"][0]
    if "pixel_values" in inps[0]:
        pv = [x["pixel_values"] for x in inps]; H, Wd = max(p.shape[-2] for p in pv), max(p.shape[-1] for p in pv)
        out["pixel_values"] = torch.cat([F.pad(p, (0, Wd - p.shape[-1], 0, H - p.shape[-2])) for p in pv])
        out["image_sizes"] = torch.cat([x["image_sizes"] for x in inps])
    am = inps[0]["attention_mask"]
    if am.dim() == 4:  # --mask layout
        M = torch.full((B, 1, T, T), torch.finfo(am.dtype).min, dtype=am.dtype, device=dev)
        M[:, 0].diagonal(dim1=-2, dim2=-1).fill_(0)
        pos = torch.zeros(B, T, dtype=inps[0]["position_ids"].dtype, device=dev)
        for b, x in enumerate(inps): M[b, 0, :Ts[b], :Ts[b]] = x["attention_mask"][0, 0]; pos[b, :Ts[b]] = x["position_ids"][0]
        out["attention_mask"], out["position_ids"] = M, pos
    else:
        out["attention_mask"] = torch.zeros(B, T, dtype=am.dtype, device=dev)
        for b, t in enumerate(Ts): out["attention_mask"][b, :t] = 1
    return out

def option_scores_batch(rs, drops=None, orders_list=None):
    """option_scores for several images in one forward pass (--bs); same scores up to kernel numerics (--batchtest)."""
    dr = lambda b: bool(drops[b]) if drops else False; od = lambda b: orders_list[b] if orders_list else None
    if len(rs) == 1: return [option_scores(rs[0], dr(0), od(0))]
    items = [build(r, dr(b), od(b)) for b, r in enumerate(rs)]
    hs = backbone(**collate(items)).last_hidden_state
    out = []
    os_ = OC.get_many([r["image_id"] for r in rs], [a.root + r["image_path"] for r in rs]) if OC is not None and a.orient_batch else None
    for b, (r, (_, dpos, cpos, f)) in enumerate(zip(rs, items)):
        o = (os_[b] if os_ is not None else OC.get(r["image_id"], a.root + r["image_path"])).cuda() if OC is not None else None
        if ptr is not None: out.append(ptr(hs[b], dpos, cpos, f, o, od(b))); continue
        lg = head(hs[b, dpos])[:, LET].float(); out.append([lg[j, :len(P.classes(d))] for j, d in enumerate(P.DIMS)])
    return out

def scored(r, d): return r[d + "_source"] == "human" and r[d + "_relevant"].lower() == "true"

if a.serve:  # live demo: same load + merge as --predict, then hand the scoring functions to serve.py (never returns)
    assert a.load, "--serve needs --load"
    from safetensors.torch import load_file; from peft import set_peft_model_state_dict
    set_peft_model_state_dict(m, load_file(f"{a.load}/lora_{a.tag}/adapter_model.safetensors"))
    if ptr is not None:
        miss, extra = ptr.load_state_dict(torch.load(f"{a.load}/pointer_{a.tag}.pt"), strict=False)
        assert not extra and set(miss) <= {"o_mean", "o_std"}, f"pointer checkpoint mismatch: missing {miss}, unexpected {extra}"
        if OC is not None and not miss: OC.set_scale(ptr.o_mean.cpu().numpy(), ptr.o_std.cpu().numpy())
    if a.bf16: m = m.merge_and_unload(); log("LoRA merged into the bf16 weights")
    m.eval(); a.root = ""; log("serve: loaded", a.load, a.tag)
    import serve; serve.run(globals()); raise SystemExit


hold, train = [], []
if not a.predict or a.selftest or a.eval_only or a.batchtest:  # a pure --predict never reads train.csv (no --root needed)
    rows = list(csv.DictReader(open(a.root + "train.csv")))
    rows = [r for r in rows if any(scored(r, d) for d in P.DIMS)]
    prods = sorted({r["product_id"] for r in rows}); random.Random(0).shuffle(prods)
    hold_p = set()  # --full_train: stays empty, every scored row trains (no holdout eval)
    if a.splits and not a.full_train:  # the shared product-grouped fold 0 of jev-pipeline-preproc, whole: comparable and blendable across tracks
        fold = json.load(open(a.splits))["product_fold"]; hold_p = {p for p in prods if fold[p] == 0}
        hold = [r for r in rows if r["product_id"] in hold_p]
    for p in [] if a.splits or a.full_train else prods:  # product-grouped holdout
        if len(hold) < a.nhold:
            hold_p.add(p); hold += [r for r in rows if r["product_id"] == p]
    train = [r for r in rows if r["product_id"] not in hold_p]
    hold = hold if a.splits else hold[:a.nhold]
    if a.label_overrides:  # human-verified train.csv fixes (as src.dataset.apply_label_overrides): train pool only, the holdout keeps its gold
        ov = {}
        for o in csv.DictReader(open(a.label_overrides, encoding="utf-8")):
            d, c = o["dimension"].strip(), o["suggested_label"].strip()
            assert d in P.DIMS and c in P.classes(d), f"bad label override: {o}"
            ov[(o["image_id"].strip(), d)] = c
        n_ov = 0
        for r in train:
            for d in P.DIMS:
                if (r["image_id"], d) in ov: r[d] = ov[(r["image_id"], d)]; r[d + "_source"] = "human"; n_ov += 1
        log(f"label_overrides: {n_ov} train cells changed ({len(ov)} in {a.label_overrides}; holdout untouched)")
    log(f"train pool {len(train)} holdout {len(hold)}")

if a.selftest:  # masked six-block sequence vs each block alone vs reversed option order vs unmasked control (hidden states, last layer)
    import sys; m.eval(); ALL = list(P.DIMS)
    def states(r, dims, rev=False, masked=True):
        P.DIMS[:] = dims; a.mask = masked
        try:
            with torch.no_grad():
                inp, dpos, cpos, _ = build(r, orders={d: list(range(len(P.classes(d))))[::-1] for d in dims} if rev else None)
                hs = backbone(**inp).last_hidden_state[0].float()
            return {d: (hs[dpos[j]], hs[cpos[d]]) for j, d in enumerate(dims)}
        finally: P.DIMS[:] = ALL; a.mask = True
    rel = lambda x, y: float((x - y).norm() / x.norm())
    for r in hold[:4]:
        full = states(r, ALL); ctrl = states(r, ALL, masked=False); rev = states(r, ALL, rev=True)
        e_alone, e_rev, e_ctrl = [], [], []
        for d in ALL:
            solo = states(r, [d])[d]
            e_alone += [rel(full[d][0], solo[0]), rel(full[d][1], solo[1])]
            e_rev += [rel(full[d][0], rev[d][0]), rel(full[d][1], rev[d][1].flip(0))]
            e_ctrl += [rel(full[d][0], ctrl[d][0]), rel(full[d][1], ctrl[d][1])]
        log(f"SELFTEST rel.err max/mean  block-alone {max(e_alone):.4f}/{np.mean(e_alone):.4f}  reversed-order {max(e_rev):.4f}/{np.mean(e_rev):.4f}  unmasked-control {max(e_ctrl):.4f}/{np.mean(e_ctrl):.4f}")
    sys.exit(0)

if train:  # (empty on a pure --predict)
    # repeat-factor style sampling weights: images carrying rare classes are drawn more often
    freq = {d: collections.Counter(r[d] for r in train if scored(r, d)) for d in P.DIMS}
    def w(r): return max(1 / math.sqrt(freq[d][r[d]] / len(train)) for d in P.DIMS if scored(r, d))
    W = np.array([w(r) for r in train]); W /= W.sum()
    if a.logit_adj:  # log class prior of what an epoch shows (weighted by W), canonical class order
        pri = {d: np.array([sum(W[i] for i, r in enumerate(train) if scored(r, d) and r[d] == c) for c in P.classes(d)]) for d in P.DIMS}
        LP = {d: torch.tensor(np.log(np.maximum(p / p.sum(), 1e-6)), dtype=torch.float32).cuda() for d, p in pri.items()}

# --flip_tta_persp: perspective of the uncertain, perspective-relevant images = mean log-prob of the image and its mirror
PERSP, SUBJ, BG = (P.DIMS.index(d) for d in ("perspective", "subject", "background"))
PERSP_SWAP = [P.classes("perspective").index(PH.MIRROR.get(c, c)) for c in P.classes("perspective")]  # left <-> right, an involution
NO_PERSP = [P.classes("subject").index(c) for c in ("logo", "placeholder", "energy_label", "infographic", "delivery_scope", "detail_closeup", "product_grouping")]
SCENE = P.classes("background").index("scene_lifestyle")  # relevance rules (src/constants.py): these make perspective unscored
TTA = collections.Counter()

def tta_cache(rs):
    """--flip_tta_persp with --orient_live: compute the missing live cues of a chunk ONCE, into OC.table, before the
    first pass; the mirrored pass then mirrors them (never an Orient forward on a mirrored image)."""
    if not (a.flip_tta_persp and OC is not None and OC.live_model is not None): return
    miss = [r for r in rs if r["image_id"] not in OC.table]
    if not miss: return
    cs = (OC.get_many([r["image_id"] for r in miss], [a.root + r["image_path"] for r in miss]) if a.orient_batch
          else [OC.get(r["image_id"], a.root + r["image_path"]) for r in miss])
    for r, c in zip(miss, cs): OC.table[r["image_id"]] = c.numpy()

def tta_persp(rs, lgs):
    """Mirror TTA for perspective only: images whose subject/background confidently make perspective unscored (p >= 0.9,
    as src/predict.py) or whose normalised perspective entropy is < --tta_entropy keep their scores. The others get
    0.5 * (log_softmax(original) + log_softmax(mirrored, classes swapped back)); the five other dims stay bit-identical.
    The mirrored row is image_id + PH.SUFFIX: build() flips the pixels, Features mirrors the features (as --mirror_aug),
    and its orient cue is the original's mirrored by PH.cue_mirror (zero cue if the original has none)."""
    sel = []
    for b, lg in enumerate(lgs):
        if lg is None: continue
        TTA["seen"] += 1
        if float(F.softmax(lg[SUBJ].float(), -1)[NO_PERSP].sum()) >= 0.9 or float(F.softmax(lg[BG].float(), -1)[SCENE]) >= 0.9:
            TTA["irrelevant"] += 1; continue
        p = F.softmax(lg[PERSP].float(), -1)
        if float(-(p * p.clamp_min(1e-12).log()).sum()) / math.log(len(p)) < a.tta_entropy: TTA["confident"] += 1; continue
        sel.append(b)
    if not sel: return lgs
    mrs, added = [dict(rs[b], image_id=rs[b]["image_id"] + PH.SUFFIX) for b in sel], []
    if OC is not None:
        tta_cache([rs[b] for b in sel])  # no-op unless the first pass ran without tta_cache (single-image retry)
        perm, sign = PH.cue_mirror(OC.names)
        for r in mrs:
            if r["image_id"] in OC.table: continue
            o = OC.table.get(r["image_id"].removesuffix(PH.SUFFIX)); added.append(r["image_id"])
            OC.table[r["image_id"]] = (((o.astype(np.float64) * OC.std + OC.mean)[perm] * sign - OC.mean) / OC.std).astype(np.float32) if o is not None else np.zeros(OC.dim, np.float32)
    try: flips = option_scores_batch(mrs)
    finally:
        for k in added: OC.table.pop(k, None)
    lgs = list(lgs)
    for b, fl in zip(sel, flips):
        lg = list(lgs[b]); lg[PERSP] = 0.5 * (F.log_softmax(lg[PERSP].float(), -1) + F.log_softmax(fl[PERSP].float()[PERSP_SWAP], -1)); lgs[b] = lg
    TTA["flipped"] += len(sel); return lgs

def tta_log(where):
    if a.flip_tta_persp: log(f"TTA persp {where}: flipped {TTA['flipped']}/{TTA['seen']} images (skipped {TTA['irrelevant']} irrelevant, {TTA['confident']} confident; --tta_entropy {a.tta_entropy})")

def evaluate(tag):
    m.eval(); preds = {d: [] for d in P.DIMS}; gold = {d: [] for d in P.DIMS}; logits = {d: [] for d in P.DIMS}; t0 = time.time()
    vals = {}  # all six dims of every holdout image, for val_logits_<tag>.npz
    TTA.clear()
    with torch.no_grad():
        for i0 in range(0, len(hold), a.bs):
          ch = hold[i0:i0 + a.bs]; tta_cache(ch); lgs = option_scores_batch(ch)
          for r, lg in zip(ch, tta_persp(ch, lgs) if a.flip_tta_persp else lgs):
            vals[r["image_id"]] = [x.float().cpu().numpy() for x in lg]
            for j, d in enumerate(P.DIMS):
                if scored(r, d):
                    cl = P.classes(d); preds[d].append(cl[int(lg[j].argmax())]); gold[d].append(r[d]); logits[d].append([round(float(x), 4) for x in lg[j]])
    res = {}
    for d in P.DIMS:
        labs = sorted(set(gold[d]) | set(preds[d]))
        res[d] = f1_score(gold[d], preds[d], labels=labs, average="macro", zero_division=0)
    res["mean"] = float(np.mean([res[d] for d in P.DIMS]))
    res["acc"] = {d: float(np.mean([p == g for p, g in zip(preds[d], gold[d])])) for d in P.DIMS}
    log(f"EVAL {tag} " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "acc"}) +
        f" img/s {len(hold)/(time.time()-t0):.2f}")
    if OC is not None: log(f"ORIENT {tag} gate {float(ptr.gate_o[0]):.4f} missing cues so far {OC.misses}")  # orient: how much the head uses it
    tta_log(tag)
    json.dump({"res": res, "preds": preds, "gold": gold, "logits": logits}, open(f"{a.out}/eval_{tag}.json", "w"))
    PH.save_logits(f"{a.out}/val_logits_{tag}.npz", [r["image_id"] for r in hold], vals, P, log)
    if a.features_parquet: log(f"features missing for {P.CONTEXT_FN.misses} prompts so far")
    m.train(); return res

if a.load:
    from safetensors.torch import load_file; from peft import set_peft_model_state_dict
    set_peft_model_state_dict(m, load_file(f"{a.load}/lora_{a.tag}/adapter_model.safetensors"))
    if ptr is not None:
        miss, extra = ptr.load_state_dict(torch.load(f"{a.load}/pointer_{a.tag}.pt"), strict=False)
        assert not extra and set(miss) <= {"o_mean", "o_std"}, f"pointer checkpoint mismatch: missing {miss}, unexpected {extra}"
        if OC is not None and not miss: OC.set_scale(ptr.o_mean.cpu().numpy(), ptr.o_std.cpu().numpy())  # orient: train scale from the checkpoint
        if OC is not None and miss: log("orient: checkpoint has no cue mean/std (older run); using the first --orient_cues file")
    log("loaded", a.load, a.tag)
if a.bf16 and (a.eval_only or a.predict): m = m.merge_and_unload(); log("LoRA merged into the bf16 weights")
if a.fp8:
    assert a.bf16 and (a.eval_only or a.predict), "--fp8 needs --bf16 and --eval_only or --predict"
    import fp8; log(f"FP8: converted {fp8.convert(m)} decoder projections to e4m3 (per-channel weights, per-token activations)")
if a.batchtest:  # --bs batched vs one image at a time, same images, eval mode (mixed lengths and image sizes in each batch)
    m.eval(); rs = hold[:4 * max(2, a.bs)]; errs, agree = [], 0
    with torch.no_grad():
        one = [option_scores(r) for r in rs]
        bat = [x for i0 in range(0, len(rs), max(2, a.bs)) for x in option_scores_batch(rs[i0:i0 + max(2, a.bs)])]
    for x1, xb in zip(one, bat):
        for v1, vb in zip(x1, xb):
            errs.append(float((v1.float() - vb.float()).abs().max())); agree += int(v1.argmax() == vb.argmax())
    log(f"BATCHTEST bs {max(2, a.bs)} on {len(rs)} images: max |score diff| {max(errs):.4f} mean {np.mean(errs):.4f}, "
        f"argmax agreement {agree}/{len(errs)} (score scale: one-image std {float(torch.cat([v for x in one for v in x]).std()):.3f})")
    raise SystemExit
if a.eval_only: evaluate(f"loaded_{a.tag}"); raise SystemExit
if a.predict:
    m.eval(); bias = json.load(open(a.bias)) if a.bias else {}
    FALL = {"subject": "full_product", "background": "white", "perspective": "front_head_on", "individuals": "none", "text_classification": "none", "text_language": "none"}
    prow = list(csv.DictReader(open(a.predict, encoding="utf-8"))); out, allg, vals, t0, nfail = [], {}, {}, time.time(), 0
    a.root = ""
    for r in prow: r["image_path"] = os.path.join(a.images, os.path.basename(r["image_path"]))
    def one_or_fail(r):
        try:
            with torch.no_grad(): return option_scores(r)
        except Exception as e:  # never lose the run to one bad image: fall back to the majority class
            log("FAIL", r["image_id"], repr(e)[:200]); return None
    run_rows = prow
    if a.sort_len and a.bs > 1:  # batch images of similar shape and prompt length: collate pads pixels and tokens to the batch max
        def shape_key(r):
            try: w, h = Image.open(r["image_path"]).size  # header only, no decode
            except Exception: w = h = 1
            return (round(math.log(max(w, 1) / max(h, 1)), 1), len(P.full_text_ends(r)[0]) // 40)
        run_rows = sorted(prow, key=shape_key); log(f"--sort_len: {len(run_rows)} rows ordered by aspect ratio and prompt length")
    TTA.clear()
    for i0 in range(0, len(run_rows), a.bs):
        chunk = run_rows[i0:i0 + a.bs]
        try:
            with torch.no_grad(): tta_cache(chunk); lgs = option_scores_batch(chunk)
        except Exception as e:  # a bad image in a batch: score that batch one image at a time
            if len(chunk) > 1: log("batch failed, retrying one by one:", repr(e)[:200])
            lgs = [one_or_fail(r) for r in chunk]
        if a.flip_tta_persp:
            try:
                with torch.no_grad(): lgs = tta_persp(chunk, lgs)
            except Exception as e: log("flip-TTA failed, this batch keeps its unflipped scores:", repr(e)[:200])
        for r, lg in zip(chunk, lgs):
            if lg is None: nfail += 1; pred = dict(FALL)
            else:
                pred, lgl = {}, {}
                for j, d in enumerate(P.DIMS):
                    cl = P.classes(d); v = lg[j].float().cpu().numpy(); lgl[d] = [round(float(x), 4) for x in v]
                    v = v + np.array([bias.get(d, {}).get(c, 0.0) for c in cl]); pred[d] = cl[int(v.argmax())]
                allg[r["image_id"]] = lgl; vals[r["image_id"]] = [x.float().cpu().numpy() for x in lg]
            out.append([r["image_id"]] + [pred[d] for d in P.DIMS])
            if len(out) % 100 == 0: log(f"predict {len(out)}/{len(prow)} {len(out)/(time.time()-t0):.2f} img/s fails {nfail}")
    pos = {r["image_id"]: i for i, r in enumerate(prow)}; out.sort(key=lambda x: pos[x[0]])  # input order (stable no-op unless --sort_len)
    with open(a.pred_out, "w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["image_id"] + P.DIMS); w_.writerows(out)
    try:  # Jev-style answers: label, probability, distribution, entropy per question (never costs the predictions)
        import explain as EX; temps = EX.load_temps(a.temps)
        with open(a.pred_out + ".jev.jsonl", "w") as f:
            for r in prow:
                if r["image_id"] not in allg: continue
                ans = EX.answer(r["image_id"], P.DIMS, P.classes, allg[r["image_id"]], temps); f.write(json.dumps(ans) + "\n")
                if len(prow) <= 10: print(EX.text(ans), flush=True)
    except Exception as e: log("jev.jsonl FAILED (predictions unaffected):", repr(e)[:200])
    json.dump(allg, open(a.pred_out + ".logits.json", "w"))  # dev.csv -> dev_logits.npz, final.csv -> final_logits.npz, next to --pred_out:
    PH.save_logits(os.path.join(os.path.dirname(a.pred_out), os.path.splitext(os.path.basename(a.predict))[0] + "_logits.npz"), [r["image_id"] for r in prow], vals, P, log)
    if a.features_parquet: log(f"features missing for {P.CONTEXT_FN.misses} of {len(prow)} images")
    if OC is not None: log(f"ORIENT predict: live {OC.live_n}, table-less zero fallbacks {OC.misses}")
    tta_log("predict")
    log(f"PREDICT done {len(prow)} rows, {nfail} fallbacks, {len(prow)/(time.time()-t0):.2f} img/s -> {a.pred_out}"); raise SystemExit

json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)  # the exact flags (px, area_resize, prompt_mode, ...) next to the checkpoints
params = [p for p in m.parameters() if p.requires_grad] + (list(ptr.parameters()) if ptr is not None else [])
groups = [{"params": [p for p in m.parameters() if p.requires_grad], "lr": a.lr}]
if ptr is not None: groups.append({"params": list(ptr.parameters()), "lr": a.head_lr})
opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
ntrain = a.ntrain or len(train)  # --ntrain 0 = the whole train pool per epoch
total = a.epochs * ntrain // a.ga; warm = max(5, total // 25)
def lr_mult(s):
    if a.sched == "linear": return min(1, (s + 1) / warm) * max(0.05, 1 - s / max(total, 1))  # unchanged default
    if s < warm: return (s + 1) / warm
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
best = {"mean": -1.0, "tag": ""}
def save_ckpt(tag):
    m.save_pretrained(f"{a.out}/lora_{tag}")
    if ptr is not None: torch.save(ptr.state_dict(), f"{a.out}/pointer_{tag}.pt")
def keep_best(res, tag):  # lora_best + pointer_best.pt (+ val_logits_best.npz) = the best holdout mean so far
    if res["mean"] <= best["mean"] or not (a.eval_every or a.epochs > 1): return  # one eval per run: lora_ep0 is the best
    best.update(mean=res["mean"], tag=tag); save_ckpt("best")
    if os.path.exists(f"{a.out}/val_logits_{tag}.npz"): shutil.copyfile(f"{a.out}/val_logits_{tag}.npz", f"{a.out}/val_logits_best.npz")
    json.dump(best, open(f"{a.out}/best.json", "w")); log(f"NEW BEST {tag} mean={res['mean']:.4f}")
rng = np.random.default_rng(a.seed); m.train(); t0 = time.time(); step = 0; run = []
if a.base_eval and hold: evaluate("base")
for ep in range(a.epochs):
    idx = rng.choice(len(train), size=ntrain, replace=a.sample_replace or ntrain >= len(train), p=W); ep_end = step + len(idx)
    rng.shuffle(idx)  # a weighted draw without replacement comes out roughly by weight: rare classes would sit at the epoch start
    for i0 in range(0, len(idx), a.bs):  # step counts images; --bs images share one forward/backward pass
        rs, drops, ords = [], [], []
        for k in idx[i0:i0 + a.bs]:  # same rng call order per image as --bs 1
            rs.append(PH.mirrored(train[k], OC) if a.mirror_aug and PH.mirror_ok(train[k], scored, OC) and rng.random() < 0.5 else train[k])
            ords.append({d: [int(x) for x in rng.permutation(len(P.classes(d)))] for d in P.DIMS} if a.shuffle else None)
            drops.append(rng.random() < a.ctx_drop)
        tot = 0.0
        for r, orders, lg in zip(rs, ords, option_scores_batch(rs, drops, ords)):
            loss, n = 0.0, 0
            for j, d in enumerate(P.DIMS):
                if scored(r, d):
                    cl = P.classes(d); y = cl.index(r[d]); y = orders[d].index(y) if orders else y
                    z = lg[j] + a.logit_adj * LP[d][orders[d] if orders else slice(None)] if a.logit_adj else lg[j]  # display order
                    loss = loss + F.cross_entropy(z[None], torch.tensor([y]).cuda(), label_smoothing=a.label_smoothing); n += 1
            tot = tot + loss / (len(P.DIMS) if a.loss_norm == "fixed" else n) / a.ga; run.append(float(loss) / n)
        tot.backward(); prev = step; step += len(rs)
        cross = lambda N: step // N > prev // N  # equals step % N == 0 for --bs 1
        if cross(a.ga): torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad()
        if cross(20): log(f"ep {ep} step {step} loss {np.mean(run[-20:]):.3f} {(time.time()-t0)/step:.2f}s/it lr {opt.param_groups[0]['lr']:.1e} peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB")
        if a.save_every and cross(a.save_every) and (a.bs > 1 or step % a.ga == 0):
            m.save_pretrained(f"{a.out}/lora_s{step}"); log(f"checkpoint s{step}")
            if ptr is not None: torch.save(ptr.state_dict(), f"{a.out}/pointer_s{step}.pt")
        if a.eval_every and hold and cross(a.eval_every) and step < ep_end: keep_best(evaluate(f"s{step}"), f"s{step}")  # mid-epoch
        if a.max_steps and step >= a.max_steps: break
    if a.max_steps and step >= a.max_steps: break
    save_ckpt(f"ep{ep}")
    if hold: keep_best(evaluate(f"ep{ep}"), f"ep{ep}")
    else: log(f"full_train: saved lora_ep{ep} (no holdout eval)")
if best["tag"]: log(f"best holdout eval {best['tag']} mean {best['mean']:.4f} -> lora_best + pointer_best.pt")
log("done", time.time() - t0)
