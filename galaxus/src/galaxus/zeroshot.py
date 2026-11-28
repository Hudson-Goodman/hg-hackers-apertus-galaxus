"""Zero-shot baseline: stock Apertus v1.5 8B (no LoRA, no head) answers the six questions by GENERATING text.
Same images, same product context and the same question/option wording as train.py (prompts.py), lettered options;
no OCR text, no orientation cue. Measures s/img and img/s (generation, batch 1 = one request per image) and macro F1
on the scored cells, so the pointer model's one-pass readout can be compared with ordinary generation.

    python zeroshot.py --root DATA/ --splits splits400.json --out OUT [--n 401] [--batch_probe 8]
"""
import argparse, csv, glob, json, re, time
import numpy as np, torch
from PIL import Image
from sklearn.metrics import f1_score
from transformers import AutoModelForMultimodalLM, AutoProcessor
import prompts as P

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--splits", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=401); ap.add_argument("--max_new", type=int, default=48)
ap.add_argument("--batch_probe", type=int, default=8, help="also time batched generation on this many images (0 = skip)")
ap.add_argument("--model", default="")
ap.add_argument("--px", type=int, default=256, help="thumbnail longest side, as train.py (pmb runs use the default 256); 0 = native size")
a = ap.parse_args()
import os; os.makedirs(a.out, exist_ok=True)
def log(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); open(a.out + "/log.txt", "a").write(s + "\n")

path = a.model or next(iter(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--swiss-ai--Apertus-v1.5-8B/snapshots/*"))), "swiss-ai/Apertus-v1.5-8B")
proc = AutoProcessor.from_pretrained(path); tok = proc.tokenizer
m = AutoModelForMultimodalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}).eval()
vt = getattr(getattr(m, "model", m), "vision_tokenizer", None)
if vt is not None: vt.float()  # same as train.py --bf16: the Emu3.5 image tokenizer must stay fp32
log("model", path, "vision tokenizer", sorted({str(p.dtype) for p in vt.parameters()}) if vt is not None else "not found")

def scored(r, d): return r[d + "_source"] == "human" and r[d + "_relevant"].lower() == "true"
rows = [r for r in csv.DictReader(open(a.root + "train.csv")) if any(scored(r, d) for d in P.DIMS)]
fold = json.load(open(a.splits))["product_fold"]
hold = [r for r in rows if fold.get(r["product_id"]) == 0][:a.n]
log(f"holdout images {len(hold)}")

def load(pth):  # identical to train.py load()
    im = Image.open(a.root + pth)
    if im.mode in ("RGBA", "LA", "P", "PA") or "transparency" in im.info:
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB")
    if a.px: im.thumbnail((a.px, a.px))  # train.py default path (no --area_resize)
    return im

P.LETTERED = True
def text_for(r):
    parts = ["Classify the image.", P.context_text(r)]
    for n, d in enumerate(P.DIMS, 1):
        q, opts = P.block_parts(d); parts.append(f"Question {n}: {q}\n" + "\n".join(opts))
    parts.append("Answer all six questions. Reply with exactly six lines, one per question, in the form "
                 "'<question number>: <option letter>' (for example '1: A'), and nothing else.")
    return "\n\n".join(parts)

def msgs(r): return [{"role": "user", "content": [{"type": "image", "image": load(r["image_path"])}, {"type": "text", "text": text_for(r)}]}]

def parse(s):
    """-> {dim: class or None}. Accepts '1: A', '1. A', 'Question 1: A', or the class name itself."""
    out = {d: None for d in P.DIMS}
    for line in s.splitlines():
        mm = re.match(r"\s*(?:question\s*)?([1-6])\s*[:.)\-]\s*\(?([A-M])\b\)?(?:[.:)]|\s|$)", line, re.I)
        if mm:
            d = P.DIMS[int(mm.group(1)) - 1]; k = P.LETTERS.index(mm.group(2).upper()); cl = P.classes(d)
            if k < len(cl) and out[d] is None: out[d] = cl[k]
            continue
        mm = re.match(r"\s*(?:question\s*)?([1-6])\s*[:.)\-]\s*(\w+)", line, re.I)
        if mm:
            d = P.DIMS[int(mm.group(1)) - 1]
            hit = [c for c in P.classes(d) if c.lower() == mm.group(2).lower()]
            if hit and out[d] is None: out[d] = hit[0]
    return out

@torch.inference_mode()
def gen(batch):
    conv = msgs(batch[0]) if len(batch) == 1 else [msgs(r) for r in batch]  # batch 1: exactly train.py's call
    inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors="pt", padding=len(batch) > 1).to("cuda")
    out = m.generate(**inp, max_new_tokens=a.max_new, do_sample=False)
    return [tok.decode(o[inp["input_ids"].shape[1]:], skip_special_tokens=True) for o in out], int(inp["input_ids"].shape[1])

# warm-up (CUDA kernels, first-call overheads) on 2 images, excluded from timing
gen(hold[:1]); gen(hold[1:2]); torch.cuda.synchronize()

preds, raw, times, ntok_in, ntok_out = [], [], [], [], []
for i, r in enumerate(hold):
    t = time.time(); (s,), L = gen([r]); torch.cuda.synchronize(); times.append(time.time() - t)
    preds.append(parse(s)); raw.append(s); ntok_in.append(L); ntok_out.append(len(tok(s, add_special_tokens=False).input_ids))
    if (i + 1) % 25 == 0: log(f"gen {i + 1}/{len(hold)} {np.mean(times):.2f} s/img")
res = {"n": len(hold), "s_per_img_mean": float(np.mean(times)), "s_per_img_median": float(np.median(times)),
       "img_per_s_bs1": float(1 / np.mean(times)), "prompt_tokens_mean": float(np.mean(ntok_in)), "gen_tokens_mean": float(np.mean(ntok_out)),
       "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
fallback = {d: max(P.classes(d), key=lambda c: sum(r[d] == c for r in rows if scored(r, d))) for d in P.DIMS}  # train-majority class
f1, unparsed = {}, {}
for d in P.DIMS:
    idx = [i for i, r in enumerate(hold) if scored(r, d)]
    unparsed[d] = sum(preds[i][d] is None for i in idx)
    f1[d] = float(f1_score([hold[i][d] for i in idx], [preds[i][d] or fallback[d] for i in idx], average="macro", zero_division=0))
f1["mean"] = float(np.mean([f1[d] for d in P.DIMS]))
res["macro_f1"] = f1; res["unparsed_cells"] = unparsed
log("ZEROSHOT bs1", json.dumps(res))

if a.batch_probe:
    try:
        tok.padding_side = "left"; B = a.batch_probe; sub = hold[:4 * B]; t = time.time()
        for j in range(0, len(sub), B): gen(sub[j:j + B])
        torch.cuda.synchronize(); w = time.time() - t
        res["batched"] = {"bs": B, "images": len(sub), "img_per_s": round(len(sub) / w, 2)}
        log("ZEROSHOT batched", json.dumps(res["batched"]))
    except Exception as e:  # noqa: BLE001 - batched multimodal generation may be unsupported by the fork; bs1 stands
        res["batched"] = {"error": f"{type(e).__name__}: {e}"}; log("batched probe failed:", res["batched"]["error"])

json.dump(res, open(a.out + "/zeroshot.json", "w"), indent=1)
with open(a.out + "/zeroshot_raw.csv", "w", newline="") as f:
    w_ = csv.writer(f); w_.writerow(["image_id", "raw"] + P.DIMS + ["gold_" + d for d in P.DIMS])
    for r, s, p in zip(hold, raw, preds): w_.writerow([r["image_id"], s] + [p[d] or "" for d in P.DIMS] + [r[d] if scored(r, d) else "" for d in P.DIMS])
log("done ->", a.out)
