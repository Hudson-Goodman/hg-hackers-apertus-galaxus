"""Post-hoc per-class logit bias (logit adjustment, one tau per dimension) fitted on holdout logits for macro F1.
  python posthoc.py --eval runs/pm2eval/eval_loaded_ep0.json --train data/raw/train.csv --out runs/pm2eval/bias.json
Reports in-sample gain and a 2-fold cross-check (fit on one half, score on the other); writes bias only for dims where the
cross-checked gain is positive. Temperature does not change argmax, so it is not fitted here."""
import argparse, csv, json, collections, math
import numpy as np
from sklearn.metrics import f1_score
import prompts as P

ap = argparse.ArgumentParser()
ap.add_argument("--eval", required=True); ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
ev = json.load(open(a.eval)); rows = list(csv.DictReader(open(a.train)))
GRID = [0, .1, .2, .3, .4, .5, .6, .8, 1.0, 1.25, 1.5]


def f1(gold, pred):
    return f1_score(gold, pred, labels=sorted(set(gold) | set(pred)), average="macro", zero_division=0)


def run(L, gold, cl, tau, lp):
    return [cl[i] for i in (L - tau * lp).argmax(1)]


bias, tot0, tot1, totcv = {}, [], [], []
for d in P.DIMS:
    cl = P.classes(d); L = np.array(ev["logits"][d]); gold = ev["gold"][d]
    cnt = collections.Counter(r[d] for r in rows if r[d + "_source"] == "human" and r[d + "_relevant"].lower() == "true")
    lp = np.log(np.array([cnt[c] + 1 for c in cl], float) / (sum(cnt.values()) + len(cl)))
    sc = {t: f1(gold, run(L, gold, cl, t, lp)) for t in GRID}
    best = max(GRID, key=lambda t: (sc[t], -t)); base = sc[0]
    # 2-fold cross-check: tau picked on one half, scored on the other
    idx = np.arange(len(gold)); cv = []
    for h in (idx % 2 == 0, idx % 2 == 1):
        g_tr, g_te = [g for g, k in zip(gold, h) if k], [g for g, k in zip(gold, h) if not k]
        tb = max(GRID, key=lambda t: (f1(g_tr, run(L[h], g_tr, cl, t, lp)), -t))
        cv.append(f1(g_te, run(L[~h], g_te, cl, tb, lp)) - f1(g_te, run(L[~h], g_te, cl, 0, lp)))
    gain_cv = float(np.mean(cv)); use = best > 0 and gain_cv > 0
    print(f"{d:20s} base {base:.3f}  best tau {best:.2f} -> {sc[best]:.3f} (in-sample +{sc[best]-base:.3f})  2-fold cv {gain_cv:+.3f}  {'USE' if use else 'skip'}")
    tau = best if use else 0.0
    bias[d] = {c: float(-tau * l) for c, l in zip(cl, lp)}
    tot0.append(base); tot1.append(sc[tau]); totcv.append(base + (gain_cv if use else 0))
print(f"mean macro-F1: base {np.mean(tot0):.3f}  with bias (in-sample) {np.mean(tot1):.3f}  cross-checked estimate {np.mean(totcv):.3f}")
json.dump(bias, open(a.out, "w"), indent=1)
