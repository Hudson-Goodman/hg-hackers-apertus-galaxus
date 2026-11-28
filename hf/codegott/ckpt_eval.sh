#!/usr/bin/env bash
# Learning curve of an HF run: score each new restart checkpoint (lora_s<N> + pointer_s<N>.pt) from the bucket on the same
# 400 fold-0 images, on codegott (NF4 base: the run trains bf16, so absolute numbers can differ a little; the trend is the point).
# usage: ckpt_eval.sh <RUN>   -> ~/galaxus/curve/<RUN>/curve.txt
set -uo pipefail
RUN=$1; G=~/galaxus; C=$G/curve/$RUN; mkdir -p $C
export HF_TOKEN=$(tr -d "[:space:]" < $G/.hf_job_token) PYTHONPATH=. HF_HOME=$G/hf-cache GALAXUS_DATA_DIR=$G/data/raw GALAXUS_WORK_DIR=$G/work-integ
H=$G/.venv-fork/bin/hf; PY=$G/.venv-fork/bin/python; B=hf://buckets/Ogno/galaxus-work/work/runs/$RUN
[ -f $C/splits400.json ] || $PY - $G/work-integ/splits.json $G/data/raw/train.csv $C/splits400.json <<"PY"
import csv, json, random, sys
pf = json.load(open(sys.argv[1]))["product_fold"]
f0 = sorted({r["product_id"] for r in csv.DictReader(open(sys.argv[2])) if pf.get(r["product_id"]) == 0}); random.Random(1).shuffle(f0)
rows = list(csv.DictReader(open(sys.argv[2]))); keep, n = set(), 0
for p in f0:
    if n >= 400: break
    keep.add(p); n += sum(r["product_id"] == p for r in rows)
json.dump({"product_fold": {p: (0 if p in keep else (f if f != 0 else 1)) for p, f in pf.items()}}, open(sys.argv[3], "w")); print("curve set:", n, "images", len(keep), "products")
PY
cd $G/integ/galaxus/src/galaxus
while true; do
  $H buckets ls Ogno/galaxus-work/work/runs/$RUN 2>/dev/null > $C/ls.txt
  for s in $(grep -o -E "pointer_(s[0-9]+|ep[0-9]+)\.pt" $C/ls.txt | sed -E "s/pointer_(.*)\.pt/\1/" | sort -u -V); do
    [ -f $C/done_$s ] && continue
    D=$C/ck; rm -rf $D; mkdir -p $D/lora_$s
    $H buckets cp $B/pointer_$s.pt $D/ -q && $H buckets cp $B/features_formatter.txt $D/ -q || continue
    for f in adapter_config.json adapter_model.safetensors; do $H buckets cp $B/lora_$s/$f $D/lora_$s/ -q || continue 2; done
    timeout 1800 $PY train.py --head pointer --mask --load $D --tag $s --eval_only --splits $C/splits400.json \
      --features_parquet $G/work-integ/features_train.parquet --orient_cues $G/work/cues/train_v2.npz --bs 4 --out $C/ev_$s > $C/ev_$s.txt 2>&1
    L=$(grep "EVAL" $C/ev_$s.txt | tail -1); echo "$(date +%H:%M) $s ${L:-FAILED: $(grep -E "Error|error" $C/ev_$s.txt | tail -1)}" | tee -a $C/curve.txt; touch $C/done_$s
  done
  grep -q "pointer_ep0.pt" $C/ls.txt && [ -f $C/done_ep0 ] && break
  sleep 120
done
