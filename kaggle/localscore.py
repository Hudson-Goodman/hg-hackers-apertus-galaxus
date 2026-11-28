"""Local scoring with the official metric.py on any labelled split of train.csv.

Solution = human label where `<dim>_source == human` and `<dim>_relevant`, empty otherwise (exactly the
leaderboard rule). Usage:
  python localscore.py --data data/raw --pred preds.csv [--ids split_ids.txt] [--per-class]
`preds.csv`: image_id + six dimension columns. `--ids`: one image_id per line (e.g. the product-grouped holdout).
"""
import argparse, importlib.util, sys
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/raw")
ap.add_argument("--pred", required=True)
ap.add_argument("--ids")
ap.add_argument("--per-class", action="store_true")
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("metric", f"{a.data}/metric.py")
metric = importlib.util.module_from_spec(spec); spec.loader.exec_module(metric)
D = metric.DIMENSIONS

tr = pd.read_csv(f"{a.data}/train.csv", keep_default_na=False, na_values=[""])
sol = tr[["image_id"]].copy()
for d in D:
    ok = (tr[f"{d}_source"] == "human") & (tr[f"{d}_relevant"].astype(str).str.lower() == "true")
    sol[d] = tr[d].where(ok)
pred = pd.read_csv(a.pred, keep_default_na=False)
if a.ids:
    keep = set(open(a.ids).read().split())
    sol = sol[sol.image_id.isin(keep)]
pred = pred[pred.image_id.isin(set(sol.image_id))]
res = metric.evaluate(sol, pred, "image_id")
for d in D:
    if d in res:
        print(f"{d:20s} macroF1={res[d]['f1_macro']:.4f} weightedF1={res[d]['f1_weighted']:.4f} n={res[d]['support']}")
        if a.per_class:
            for c, m in res[d].get("classes", {}).items():
                print(f"    {c:22s} f1={m.get('f1',0):.3f} n={m.get('support',0)}")
print(f"OVERALL macroF1={res['overall']['f1_macro']:.4f} weightedF1={res['overall']['f1_weighted']:.4f}")
