"""Validate a submission file the way Kaggle will: columns, exact class names, no empty cells, no duplicate or
missing ids vs sample_submission.csv. Exit code 1 on any problem.
  python validate_submission.py submission.csv data/raw
"""
import importlib.util, sys
import pandas as pd

sub_path, data = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "data/raw")
spec = importlib.util.spec_from_file_location("metric", f"{data}/metric.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
# keep_default_na=False: the class "none" must not be parsed as NaN
sub = pd.read_csv(sub_path, keep_default_na=False)
tmpl = pd.read_csv(f"{data}/sample_submission.csv", keep_default_na=False)
errs = []
miss_cols = [c for c in ("image_id", *m.DIMENSIONS) if c not in sub.columns]
if miss_cols: errs.append(f"missing columns {miss_cols}")
else:
    if sub.image_id.duplicated().any(): errs.append(f"{sub.image_id.duplicated().sum()} duplicated ids")
    miss = set(tmpl.image_id) - set(sub.image_id)
    if miss: errs.append(f"{len(miss)} template ids missing, e.g. {sorted(miss)[:3]}")
    extra = set(sub.image_id) - set(tmpl.image_id)
    if extra: errs.append(f"{len(extra)} ids not in template, e.g. {sorted(extra)[:3]}")
    for d in m.DIMENSIONS:
        bad = sub[~sub[d].isin(m.VALID_CLASSES[d])]
        if len(bad): errs.append(f"{d}: {len(bad)} invalid/empty cells, e.g. {bad[d].unique()[:5].tolist()}")
if errs:
    print("INVALID:\n  " + "\n  ".join(errs)); sys.exit(1)
print(f"OK: {len(sub)} rows")
for d in m.DIMENSIONS:
    vc = sub[d].value_counts()
    print(f"  {d:20s} {len(vc)} classes predicted; top: {dict(vc.head(3))}")
