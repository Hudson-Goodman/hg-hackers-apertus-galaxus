"""Merge prediction files into one valid submission in template order.

  python make_submission.py --data data/raw --out submission.csv preds_dev.csv [preds_final.csv ...]

Rows come from the template (dev+final ids). Ids with no prediction, or with an invalid/empty cell, are filled with
the train-set majority class of that dimension (never leave a cell empty: empty counts as wrong) and counted loudly.
Before the Saturday 13:00 passphrase, final ids simply take the fallback.
"""
import argparse, importlib.util
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/raw"); ap.add_argument("--out", default="submission.csv")
ap.add_argument("preds", nargs="*")
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("metric", f"{a.data}/metric.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
D = m.DIMENSIONS
tmpl = pd.read_csv(f"{a.data}/sample_submission.csv", keep_default_na=False)[["image_id"]]
tr = pd.read_csv(f"{a.data}/train.csv", keep_default_na=False)
fallback = {}
for d in D:
    ok = (tr[f"{d}_source"] == "human") & (tr[f"{d}_relevant"].astype(str).str.lower() == "true")
    fallback[d] = tr.loc[ok, d].value_counts().idxmax()
parts = [pd.read_csv(p, keep_default_na=False)[["image_id", *D]] for p in a.preds]
pred = pd.concat(parts).drop_duplicates("image_id", keep="last") if parts else pd.DataFrame(columns=["image_id", *D])
out = tmpl.merge(pred, on="image_id", how="left")
for d in D:
    bad = ~out[d].isin(m.VALID_CLASSES[d])
    print(f"{d:20s} filled {int(bad.sum()):5d} cells with fallback '{fallback[d]}'")
    out.loc[bad, d] = fallback[d]
out.to_csv(a.out, index=False)
print(f"wrote {a.out}: {len(out)} rows")
