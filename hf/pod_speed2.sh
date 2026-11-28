#!/usr/bin/env bash
# Speed audit 2 on a Hugging Face L40S (one job, one GPU, the checkpoint we ship): OCR on the GPU, Orient V2 batched,
# length-sorted batching, and OCR + model running at the same time on the same machine (single-machine throughput).
#   -e BUCKET=Ogno/galaxus-work -e RUN=<out name> [-e LOAD_RUN=pmb6]
# Output: work/runs/$RUN/{speed.txt, ours_*/, ocr_*.txt}, persisted to the (private) bucket. No final data involved.
set -euo pipefail
: "${BUCKET:?}" "${RUN:?}" "${HF_TOKEN:?}" "${KAGGLE_API_TOKEN:?}"
export PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
python3 --version; command -v python || ln -sf "$(command -v python3)" /usr/local/bin/python
command -v git > /dev/null || { apt-get update -qq && apt-get install -y -qq git tmux unzip libgl1 libglib2.0-0 > /dev/null; }
export POD_ROOT="${POD_ROOT:-$HOME/galaxus}"; mkdir -p "$POD_ROOT/code" && hf buckets sync "hf://buckets/$BUCKET/code" "$POD_ROOT/code"
sed -i -E 's/^(torch|torchvision)==/# image torch: \1==/' "$POD_ROOT/code/requirements.txt"   # see pod_train.sh
bash "$POD_ROOT/code/src/hf_pod_setup.sh"
pip uninstall -y -q torchaudio || true
source "$POD_ROOT/env.sh"
pip install -q "pandas==3.1.1" "pyarrow==26.0.1" "accelerate==1.16.0" einops 2>&1 | tail -2 || true
if [ ! -f "$GALAXUS_DATA_DIR/train.csv" ]; then
  (cd "$GALAXUS_DATA_DIR" && kaggle competitions download -c hackapertus-galaxus -q && unzip -q -o '*.zip' && rm -f ./*.zip)
fi
OUTD="$GALAXUS_WORK_DIR/runs/$RUN"; mkdir -p "$OUTD"; S="$OUTD/speed.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUTD/gpu.txt"
echo "pod CPUs: $(nproc)" | tee -a "$S"
mine() { hf buckets sync "$OUTD" "hf://buckets/$BUCKET/work/runs/$RUN" > /dev/null 2>&1 || true; }
( while sleep 240; do mine; done ) & SYNC=$!

# ---- GPU OCR: onnxruntime-gpu 1.26.0 is the last CUDA-12 build (1.27+ needs CUDA 13; the 1.32 attempt in zs1 silently
# ran on the CPU). Its CUDA/cuDNN libraries come from torch's cu128 wheels (or the image's toolkit).
(pip uninstall -y -q onnxruntime onnxruntime-gpu; pip install -q onnxruntime-gpu==1.26.0) 2>&1 | tail -1 || true
SP=$(python -c "import site; print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$(ls -d "$SP"/nvidia/*/lib 2> /dev/null | tr '\n' ':')$SP/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
cd "$POD_ROOT/code"
python hf/ocr_bench.py "$GALAXUS_DATA_DIR/dev_images" 300 --cuda 2>&1 | grep -E "^OCR|actually|listed" | tee -a "$S" || true
for K in 2 4 6; do
  GALAXUS_OCR_CUDA=1 python -m src.features --parts dev --limit 400 --workers $K 2>&1 | grep -E "img/s wall|error|WARNING" \
    | sed "s/^/OCR GPU features.py workers=$K: /" | tee -a "$S" || true
done

# ---- our model (pmb6), first 401 dev images (not in the orient table -> Orient V2 runs live, exactly as on final) ------
LOAD_RUN="${LOAD_RUN:-pmb6}"; LOADD="$GALAXUS_WORK_DIR/runs/$LOAD_RUN"; W="$GALAXUS_WORK_DIR"
V2="$POD_ROOT/Orient-Anything-V2"
if [ ! -d "$V2" ]; then
  git clone -q https://github.com/SpatialVision/Orient-Anything-V2 "$V2" && git -C "$V2" checkout -q 73b11c9dc83e84daeb563d0c766831f2c66b0a18
  touch "$V2/utils/__init__.py" "$V2/vggt/__init__.py"
fi
python -c "import pandas as p,sys; p.read_csv(sys.argv[1],dtype=str,keep_default_na=False).head(401).to_csv(sys.argv[2],index=False)" "$GALAXUS_DATA_DIR/dev.csv" "$OUTD/dev401.csv"
python -c "import pandas as p,sys; p.read_csv(sys.argv[1],dtype=str,keep_default_na=False).head(3).to_csv(sys.argv[2],index=False)" "$GALAXUS_DATA_DIR/dev.csv" "$OUTD/dev3.csv"
MODEL="--bf16 --head pointer --mask --features_parquet $W/features_dev.parquet --orient_cues $W/train_v2.npz --orient_live v2 --orient_v2_repo $V2"
cd "$POD_ROOT/code/galaxus/src/galaxus"
ours() {   # ours <tag> <csv> <args...>
  local tag=$1 csv=$2; shift 2; local O="$OUTD/ours_$tag"; mkdir -p "$O"
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -l 1 > "$O/gpu.csv" & local SMI=$!
  local T0=$(date +%s)
  python train.py --root "$GALAXUS_DATA_DIR/" --load "$LOADD" --tag ep0 --epochs 1 --out "$O" $MODEL "$@" \
    --predict "$csv" --images "$GALAXUS_DATA_DIR/dev_images" --pred_out "$O/pred.csv" > "$O/stdout.txt" 2>&1 || echo "ours_$tag FAILED" >> "$S"
  local E=$(( $(date +%s) - T0 )); kill $SMI 2> /dev/null || true
  python - "$O/gpu.csv" "$tag" "$E" "$O/stdout.txt" << 'PY' | tee -a "$S" || true
import sys, re
rows = [l.split(",") for l in open(sys.argv[1]) if re.match(r"\s*\d+\s*,\s*\d+\s*$", l)]; mem = [int(r[0]) for r in rows]; ut = [int(r[1]) for r in rows]
busy = [u for u, m in zip(ut, mem) if m > 12000]
done = [l for l in open(sys.argv[4]) if "PREDICT done" in l or "FAIL" in l or "Traceback" in l]
print(f"OURS {sys.argv[2]}: wall {sys.argv[3]} s incl. load | peak GPU mem {max(mem, default=0)/1024:.1f} GiB | "
      f"GPU util while loaded: mean {sum(busy)/max(1,len(busy)):.0f}% | " + " | ".join(d.strip() for d in done))
PY
  mine
}
ours bs1        "$OUTD/dev401.csv" --bs 1
ours bs4_ob     "$OUTD/dev401.csv" --bs 4  --orient_batch
ours bs4_ob_s   "$OUTD/dev401.csv" --bs 4  --orient_batch --sort_len
ours bs8_ob_s   "$OUTD/dev401.csv" --bs 8  --orient_batch --sort_len
ours bs16_ob_s  "$OUTD/dev401.csv" --bs 16 --orient_batch --sort_len
python - "$OUTD" << 'PY' | tee -a "$S" || true
import sys, json, numpy as np, pandas as pd
O = sys.argv[1]; ref = pd.read_csv(f"{O}/ours_bs4_ob/pred.csv", dtype=str).set_index("image_id")
lr = json.load(open(f"{O}/ours_bs4_ob/pred.csv.logits.json"))
for tag in ["bs1", "bs4_ob_s", "bs8_ob_s", "bs16_ob_s"]:
    try:
        p = pd.read_csv(f"{O}/ours_{tag}/pred.csv", dtype=str).set_index("image_id")
        assert list(p.index) == list(ref.index), "row order differs"
        lg = json.load(open(f"{O}/ours_{tag}/pred.csv.logits.json"))
        diff = max(float(np.abs(np.array(lg[i][d]) - np.array(lr[i][d])).max()) for i in lr for d in lr[i])
        agree = {d: round(float((p[d] == ref[d]).mean()), 4) for d in ref.columns}
        print(f"AGREE {tag} vs bs4_ob: label agreement {agree} | max |logit diff| {diff:.3f}")
    except Exception as e:
        print(f"AGREE {tag}: n/a ({type(e).__name__}: {e})")
PY

# ---- single machine, everything at once: GPU OCR (4 workers) on dev images while the model predicts -------------------
# A deployed pipeline OCRs batch k+1 while the model scores batch k; the throughput is the slower of the two rates
# measured here under contention (same GPU, same 8 CPUs).
cd "$POD_ROOT/code"
( GALAXUS_OCR_CUDA=1 python -m src.features --parts dev --limit 1200 --workers 4 2>&1 | grep -E "img/s wall|error" \
    | sed 's/^/CONCURRENT OCR GPU workers=4 (model running): /' >> "$S" ) & OCRP=$!
sleep 20   # OCR warm-up, so the model's whole run overlaps OCR
cd "$POD_ROOT/code/galaxus/src/galaxus"
ours concurrent_bs8_ob_s "$OUTD/dev401.csv" --bs 8 --orient_batch --sort_len
wait $OCRP || true

# ---- what a single query returns (Jev-style answer: label, probability, entropy per question) -----------------------
ours jev_demo "$OUTD/dev3.csv" --bs 1
grep -A7 "^Image " "$OUTD/ours_jev_demo/stdout.txt" | tee -a "$S" || true
head -c 1500 "$OUTD/ours_jev_demo/pred.csv.jev.jsonl" >> "$S" || true
cat "$S"
kill $SYNC 2> /dev/null || true; mine
echo "job done -> hf://buckets/$BUCKET/work/runs/$RUN"
