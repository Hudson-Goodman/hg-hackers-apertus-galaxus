"""Visual-Jev port on Apertus 1.5 8B: LoRA, one sequence per image with six question blocks, readout = option-letter
logits at the six `Answer:` positions. Same layout for train and inference. Product-grouped holdout, repeat-factor
sampling, context dropout, per-epoch holdout eval (macro F1 per dimension, metric.py semantics).
  python train.py --ntrain 1200 --epochs 2 --px 256 --nhold 300
"""
import argparse, csv, glob, json, math, random, time, collections, torch, torch.nn.functional as F
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
import prompts as P

ap = argparse.ArgumentParser()
ap.add_argument("--ntrain", type=int, default=1200); ap.add_argument("--nhold", type=int, default=300)
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--px", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--r", type=int, default=16)
ap.add_argument("--ga", type=int, default=8); ap.add_argument("--ctx_drop", type=float, default=0.15)
ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--out", default="/home/codegott/galaxus/runs/r1")
ap.add_argument("--root", default="/home/codegott/galaxus/data/raw/")
a = ap.parse_args()
import os; os.makedirs(a.out, exist_ok=True)
def log(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); open(a.out + "/log.txt", "a").write(s + "\n")

path = glob.glob("/home/codegott/galaxus/hf-cache/hub/models--swiss-ai--Apertus-v1.5-8B/snapshots/*")[0]
proc = AutoProcessor.from_pretrained(path); tok = proc.tokenizer
m = AutoModelForMultimodalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"))
# no prepare_model_for_kbit_training: it upcasts embeddings and lm_head to fp32 (+4 GB), which spilled the 12 GB card
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.enable_input_require_grads()
m = get_peft_model(m, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05,
    target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(up|down)_proj)", task_type="CAUSAL_LM"))
m.print_trainable_parameters()
backbone, head = m.base_model.model.model, m.base_model.model.lm_head
LET = torch.tensor([tok(" " + c, add_special_tokens=False).input_ids[0] for c in P.LETTERS]).cuda()
MARK = tok("Answer:", add_special_tokens=False).input_ids

def load(pth):
    im = Image.open(a.root + pth)
    if im.mode in ("RGBA", "LA", "P") or "transparency" in im.info:
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB"); im.thumbnail((a.px, a.px)); return im

def build(r, drop=False):
    msgs = [{"role": "user", "content": [{"type": "image", "image": load(r["image_path"])}, {"type": "text", "text": P.full_text(r, drop)}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    return {k: v.cuda() for k, v in inp.items()}, P.readout_positions(inp["input_ids"][0].tolist(), MARK)

def letter_logits(r, drop=False):
    inp, pos = build(r, drop)
    hs = backbone(**inp).last_hidden_state[0, pos]
    return head(hs)[:, LET].float()

def scored(r, d): return r[d + "_source"] == "human" and r[d + "_relevant"].lower() == "true"

rows = list(csv.DictReader(open(a.root + "train.csv")))
rows = [r for r in rows if any(scored(r, d) for d in P.DIMS)]
prods = sorted({r["product_id"] for r in rows}); random.Random(0).shuffle(prods)
hold_p, hold, train = set(), [], []
for p in prods:                                  # product-grouped holdout
    if len(hold) < a.nhold:
        hold_p.add(p); hold += [r for r in rows if r["product_id"] == p]
train = [r for r in rows if r["product_id"] not in hold_p]
hold = hold[:a.nhold]
log(f"train pool {len(train)} holdout {len(hold)}")

# repeat-factor style sampling weights: images carrying rare classes are drawn more often
freq = {d: collections.Counter(r[d] for r in train if scored(r, d)) for d in P.DIMS}
def w(r): return max(1 / math.sqrt(freq[d][r[d]] / len(train)) for d in P.DIMS if scored(r, d))
W = np.array([w(r) for r in train]); W /= W.sum()

def evaluate(tag):
    m.eval(); preds = {d: [] for d in P.DIMS}; gold = {d: [] for d in P.DIMS}; t0 = time.time()
    with torch.no_grad():
        for r in hold:
            lg = letter_logits(r)
            for j, d in enumerate(P.DIMS):
                if scored(r, d):
                    cl = P.classes(d); preds[d].append(cl[int(lg[j, :len(cl)].argmax())]); gold[d].append(r[d])
    res = {}
    for d in P.DIMS:
        labs = sorted(set(gold[d]) | set(preds[d]))
        res[d] = f1_score(gold[d], preds[d], labels=labs, average="macro", zero_division=0)
    res["mean"] = float(np.mean([res[d] for d in P.DIMS]))
    res["acc"] = {d: float(np.mean([p == g for p, g in zip(preds[d], gold[d])])) for d in P.DIMS}
    log(f"EVAL {tag} " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "acc"}) +
        f" img/s {len(hold)/(time.time()-t0):.2f}")
    json.dump({"res": res, "preds": preds, "gold": gold}, open(f"{a.out}/eval_{tag}.json", "w"))
    m.train(); return res

params = [p for p in m.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
total = a.epochs * a.ntrain // a.ga
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 5) * max(0.05, 1 - s / max(total, 1)))
rng = np.random.default_rng(0); m.train(); t0 = time.time(); step = 0; run = []
evaluate("base") if False else None
for ep in range(a.epochs):
    idx = rng.choice(len(train), size=a.ntrain, replace=False, p=W)
    for i, k in enumerate(idx):
        r = train[k]; lg = letter_logits(r, drop=rng.random() < a.ctx_drop)
        loss, n = 0.0, 0
        for j, d in enumerate(P.DIMS):
            if scored(r, d):
                cl = P.classes(d); loss = loss + F.cross_entropy(lg[j, :len(cl)][None], torch.tensor([cl.index(r[d])]).cuda()); n += 1
        (loss / n / a.ga).backward(); run.append(float(loss) / n); step += 1
        if step % a.ga == 0: torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad()
        if step % 20 == 0: log(f"ep {ep} step {step} loss {np.mean(run[-20:]):.3f} {(time.time()-t0)/step:.2f}s/it peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB")
        if a.max_steps and step >= a.max_steps: break
    if a.max_steps and step >= a.max_steps: break
    m.save_pretrained(f"{a.out}/lora_ep{ep}"); evaluate(f"ep{ep}")
log("done", time.time() - t0)
