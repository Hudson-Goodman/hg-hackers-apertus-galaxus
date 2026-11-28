"""Evidence for the pitch from saved artefacts only (CPU, no GPU, no final data):

1. Quality: our model (holdout logits of the shipped checkpoint) vs stock Apertus zero-shot on the SAME 401 holdout
   images, same scorer (macro F1 over gold U predicted labels on scored cells, as train.py evaluate), with a paired
   bootstrap CI; plus the full 2371-image holdout and the organisers' reference numbers.
2. Confidence: calibration (ECE) of softmax(logits/T) per question, T=1 and T fitted per question (2-fold CV on the
   holdout, then refit on all for the shipped temps json); accuracy by entropy band (does high entropy flag errors?).
3. Training-label audit on the UNSEEN holdout (the model never trained on these images):
   A) low confidence (normalised entropy >= --h_flag): hard / ambiguous cells worth confirming;
   B) confident disagreement (p(pred) >= --p_flag and pred != label): probable label errors.
usage: python evidence.py --root DATA/ --logits val_logits_ep0.npz --zeroshot zeroshot_raw.csv --out DIR
"""
import argparse, csv, json, math, os
import numpy as np
from sklearn.metrics import f1_score
import prompts as P
import explain as EX

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--logits", required=True); ap.add_argument("--zeroshot", default="")
ap.add_argument("--out", required=True); ap.add_argument("--h_flag", type=float, default=0.5); ap.add_argument("--p_flag", type=float, default=0.9)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rep = open(os.path.join(a.out, "evidence.txt"), "w")
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); rep.write(s + "\n")

def scored(r, d): return r[d + "_source"] == "human" and r[d + "_relevant"].lower() == "true"
rows = {r["image_id"]: r for r in csv.DictReader(open(a.root + "train.csv"))}
z = np.load(a.logits, allow_pickle=True); ids = [str(x) for x in z["image_ids"]]
CL = {d: sorted(P.classes(d)) for d in P.DIMS}                     # npz columns are in sorted class order
LG = {d: z[f"logits_{d}"].astype(np.float64) for d in P.DIMS}
pred = {d: [CL[d][k] for k in LG[d].argmax(1)] for d in P.DIMS}

def f1s(sel, preds):  # sel: list of row indices into ids; preds[d][i]
    out = {}
    for d in P.DIMS:
        idx = [i for i in sel if scored(rows[ids[i]], d)]
        g = [rows[ids[i]][d] for i in idx]; p = [preds[d][i] for i in idx]
        out[d] = f1_score(g, p, labels=sorted(set(g) | set(p)), average="macro", zero_division=0) if idx else float("nan")
    out["mean"] = float(np.nanmean([out[d] for d in P.DIMS])); return out
fmt = lambda f: " ".join(f"{d[:8]} {f[d]:.3f}" for d in P.DIMS) + f" | MEAN {f['mean']:.3f}"

# ---------------------------------------------------------------- 1. quality ------------------------------------------
say("=== 1. QUALITY (macro F1, scored cells only) ===")
allsel = list(range(len(ids))); say(f"ours, full holdout ({len(ids)} images): " + fmt(f1s(allsel, pred)))
if a.zeroshot:
    zr = {r["image_id"]: r for r in csv.DictReader(open(a.zeroshot))}; pos = {x: i for i, x in enumerate(ids)}
    sub = [pos[x] for x in zr if x in pos]; say(f"zero-shot images found in our holdout: {len(sub)} of {len(zr)}")
    fallback = {d: max(P.classes(d), key=lambda c: sum(rows[x][d] == c for x in rows if scored(rows[x], d))) for d in P.DIMS}
    zp = {d: [None] * len(ids) for d in P.DIMS}
    for x in zr:
        if x in pos:
            for d in P.DIMS: zp[d][pos[x]] = zr[x][d] or fallback[d]
    fo, fz = f1s(sub, pred), f1s(sub, zp)
    say(f"ours,      same {len(sub)} images: " + fmt(fo)); say(f"zero-shot, same {len(sub)} images: " + fmt(fz))
    rng = np.random.default_rng(0); diffs = []
    for _ in range(a.boot):
        s = list(rng.choice(sub, len(sub), replace=True)); diffs.append(f1s(s, pred)["mean"] - f1s(s, zp)["mean"])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    say(f"paired bootstrap ({a.boot}x over images): ours - zero-shot mean F1 = {fo['mean'] - fz['mean']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
say("organisers' reference (their own split, not ours): finetuned Qwen 3.5 9B dev 0.917 / notebook holdout 0.899 "
    "(subj .875 bg .911 persp .859 indiv .989 textcls .842 lang .916); Gemini 4 Argon 0.834; Gemini 3.8 Flash 0.806")

# ---------------------------------------------------------------- 2. confidence ---------------------------------------
def probs(d, t): x = LG[d] / t; x = x - x.max(1, keepdims=True); e = np.exp(x); return e / e.sum(1, keepdims=True)
def ece(p, y, bins=15):
    conf, hit = p.max(1), (p.argmax(1) == y); e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)
def nll(d, t, sel, y): p = probs(d, t)[sel]; return float(-np.log(p[np.arange(len(sel)), y] + 1e-12).mean())
GRID = np.exp(np.linspace(np.log(0.2), np.log(8), 120))
say("\n=== 2. CONFIDENCE: calibration per question (scored holdout cells) ===")
temps, band_rows = {}, []
for d in P.DIMS:
    sel = np.array([i for i in allsel if scored(rows[ids[i]], d) and rows[ids[i]][d] in CL[d]]); y = np.array([CL[d].index(rows[ids[i]][d]) for i in sel])
    rng = np.random.default_rng(1); fold = rng.integers(0, 2, len(sel)); cv_p = np.zeros((len(sel), len(CL[d])))
    for f in (0, 1):  # fit T on one half, apply on the other: an honest (out-of-sample) calibration estimate
        tr, te = fold != f, fold == f; t = min(GRID, key=lambda t: nll(d, t, sel[tr], y[tr])); cv_p[te] = probs(d, t)[sel[te]]
    temps[d] = float(min(GRID, key=lambda t: nll(d, t, sel, y)))
    p1 = probs(d, 1.0)[sel]
    say(f"{d:20s} n={len(sel):4d} acc {float((p1.argmax(1) == y).mean()):.3f} | ECE T=1: {ece(p1, y):.3f} -> per-question T (2-fold CV): "
        f"{ece(cv_p, y):.3f} | T(all)={temps[d]:.2f} | mean conf T=1 {float(p1.max(1).mean()):.3f}")
    hn = np.array([EX.entropy(p) for p in p1]) / math.log(len(CL[d])); hit = p1.argmax(1) == y
    for lo, hi in [(0, .1), (.1, .3), (.3, .5), (.5, 1.01)]:
        m = (hn >= lo) & (hn < hi); band_rows.append((d, lo, hi, int(m.sum()), float(hit[m].mean()) if m.any() else float("nan")))
json.dump(temps, open(os.path.join(a.out, "temps.json"), "w"), indent=1)
say(f"per-question temperatures (fitted on the whole holdout) -> {a.out}/temps.json")
say("accuracy by normalised entropy band (T=1): does the entropy flag the errors?")
for d in P.DIMS:
    say(f"  {d:20s} " + " | ".join(f"H[{lo:.1f},{min(hi,1):.1f}) n={n:4d} acc {acc:.2f}" for dd, lo, hi, n, acc in band_rows if dd == d))

# ---------------------------------------------------------------- 3. label audit --------------------------------------
say(f"\n=== 3. TRAINING-LABEL AUDIT on the unseen holdout (T=1; A: H_norm >= {a.h_flag}, B: p(pred) >= {a.p_flag} and pred != label) ===")
flags = []
for d in P.DIMS:
    p1 = probs(d, 1.0); nA = nB = n = 0
    for i in allsel:
        r = rows[ids[i]]
        if not scored(r, d) or r[d] not in CL[d]: continue
        n += 1; pv = p1[i]; k = int(pv.argmax()); hn = EX.entropy(pv) / math.log(len(CL[d])); lab = r[d]; pl = float(pv[CL[d].index(lab)])
        if hn >= a.h_flag: flags.append(("A_low_confidence", d, r, CL[d][k], float(pv[k]), lab, pl, hn)); nA += 1
        if pv[k] >= a.p_flag and CL[d][k] != lab: flags.append(("B_confident_disagreement", d, r, CL[d][k], float(pv[k]), lab, pl, hn)); nB += 1
    say(f"{d:20s} scored {n:4d} | A low-confidence {nA:4d} ({nA / max(n, 1):.1%}) | B confident disagreement {nB:4d} ({nB / max(n, 1):.1%})")
fl = os.path.join(a.out, "label_audit_holdout.csv")
with open(fl, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["flag", "dimension", "image_id", "product_id", "image_path", "model_label", "model_prob", "train_label", "prob_of_train_label", "entropy_norm", "product_title"])
    for fg, d, r, mk, pk, lab, pl, hn in sorted(flags, key=lambda x: (x[0], -x[4] if x[0].startswith("B") else -x[7])):
        w.writerow([fg, d, r["image_id"], r.get("product_id", ""), r.get("image_path", ""), mk, round(pk, 4), lab, round(pl, 4), round(hn, 4), r.get("product_title", "")[:120]])
say(f"{len(flags)} flagged cells -> {fl} (B sorted by model confidence, A by entropy)")
say("top B (probable label errors):")
for fg, d, r, mk, pk, lab, pl, hn in sorted([x for x in flags if x[0].startswith("B")], key=lambda x: -x[4])[:15]:
    say(f"  {r['image_id']:12s} {d:20s} label '{lab}' (p={pl:.3f}) vs model '{mk}' (p={pk:.3f}) | {r.get('product_title', '')[:60]}")
rep.close()
