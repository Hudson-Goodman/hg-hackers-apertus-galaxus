#!/usr/bin/env bash
# Zero-shot generation baseline on a Hugging Face L40S: stock Apertus v1.5 8B (bf16, no LoRA/head) writes the six
# answers as text for the 401 fold-0 images of the learning-curve harness (inputs/splits400.json). Records s/img,
# img/s and macro F1 (galaxus/src/galaxus/zeroshot.py). Same setup as hf/pod_predict.sh; launch with
#   -e BUCKET=Ogno/galaxus-work -e RUN=<out name> [-e ZS_N=401] [-e ZS_ARGS=...]
# Then a speed audit of our model (bs 1/4/8, with/without live Orient V2) and of the OCR feature step.
# Output: work/runs/$RUN/{zeroshot.json,zeroshot_raw.csv,log.txt,speed.txt,ours_*/}, persisted to the (private) bucket.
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
pip install -q "pandas==3.1.1" "pyarrow==26.0.1" "accelerate==1.16.0" 2>&1 | tail -2 || true
if [ ! -f "$GALAXUS_DATA_DIR/train.csv" ]; then
  (cd "$GALAXUS_DATA_DIR" && kaggle competitions download -c hackapertus-galaxus -q && unzip -q -o '*.zip' && rm -f ./*.zip)
fi
SPL="$GALAXUS_WORK_DIR/splits400.json"
[ -f "$SPL" ] || hf buckets cp "hf://buckets/$BUCKET/inputs/splits400.json" "$SPL"
OUTD="$GALAXUS_WORK_DIR/runs/$RUN"; mkdir -p "$OUTD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$OUTD/gpu.txt"
mine() { hf buckets sync "$OUTD" "hf://buckets/$BUCKET/work/runs/$RUN" > /dev/null 2>&1 || true; }   # only this run dir
( while sleep 300; do mine; done ) & SYNC=$!
cd galaxus/src/galaxus
python zeroshot.py --root "$GALAXUS_DATA_DIR/" --splits "$SPL" --out "$OUTD" --n "${ZS_N:-401}" ${ZS_ARGS:-} 2>&1 \
  | grep --line-buffered -v "it/s\]" | tee "$OUTD/stdout.txt" || echo "ZEROSHOT FAILED" | tee -a "$OUTD/stdout.txt"

# ---- speed audit (same L40S, same job): our model, then the OCR feature step -----------------------------------------
# Our model on the first 401 DEV images: they are not in the orient table, so Orient V2 runs live exactly as on final.
# Accuracy is not measured here (dev has no labels); it comes from the full fold-0 holdout eval of $LOAD_RUN.
LOAD_RUN="${LOAD_RUN:-pmb5}"; LOADD="$GALAXUS_WORK_DIR/runs/$LOAD_RUN"; W="$GALAXUS_WORK_DIR"
pip install -q einops 2>&1 | tail -1 || true
V2="$POD_ROOT/Orient-Anything-V2"
if [ ! -d "$V2" ]; then
  git clone -q https://github.com/SpatialVision/Orient-Anything-V2 "$V2" && git -C "$V2" checkout -q 73b11c9dc83e84daeb563d0c766831f2c66b0a18
  touch "$V2/utils/__init__.py" "$V2/vggt/__init__.py"
fi
python -c "import pandas as p,sys; p.read_csv(sys.argv[1],dtype=str,keep_default_na=False).head(401).to_csv(sys.argv[2],index=False)" "$GALAXUS_DATA_DIR/dev.csv" "$OUTD/dev401.csv"
MODEL="--bf16 --head pointer --mask --features_parquet $W/features_dev.parquet --orient_cues $W/train_v2.npz"
ours() {   # ours <tag> <args...>: wall incl. model load, steady img/s from train.py, GPU memory/utilisation sampled every 1 s
  local tag=$1; shift; local O="$OUTD/ours_$tag"; mkdir -p "$O"
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -l 1 > "$O/gpu.csv" & local SMI=$!
  local S=$(date +%s)
  python train.py --root "$GALAXUS_DATA_DIR/" --load "$LOADD" --tag ep0 --epochs 1 --out "$O" $MODEL "$@" \
    --predict "$OUTD/dev401.csv" --images "$GALAXUS_DATA_DIR/dev_images" --pred_out "$O/pred.csv" > "$O/stdout.txt" 2>&1 || echo "ours_$tag FAILED" >> "$OUTD/speed.txt"
  local E=$(( $(date +%s) - S )); kill $SMI 2> /dev/null || true
  python - "$O/gpu.csv" "$tag" "$E" "$O/stdout.txt" << 'PY' | tee -a "$OUTD/speed.txt" || true
import sys, re
rows = [l.split(",") for l in open(sys.argv[1]) if re.match(r"\s*\d+\s*,\s*\d+\s*$", l)]; mem = [int(r[0]) for r in rows]; ut = [int(r[1]) for r in rows]
busy = [u for u, m in zip(ut, mem) if m > 12000]  # samples after the model is on the GPU (bf16 8B = ~16 GiB)
done = [l for l in open(sys.argv[4]) if "PREDICT done" in l or "ORIENT" in l or "FAIL" in l]
print(f"OURS {sys.argv[2]}: wall {sys.argv[3]} s incl. load | peak GPU mem {max(mem, default=0)/1024:.1f} GiB | "
      f"GPU util while loaded: mean {sum(busy)/max(1,len(busy)):.0f}% | " + " | ".join(d.strip() for d in done))
PY
  mine
}
ours bs1_orient   --bs 1 --orient_live v2 --orient_v2_repo "$V2"
ours bs4_orient   --bs 4 --orient_live v2 --orient_v2_repo "$V2"
ours bs8_orient   --bs 8 --orient_live v2 --orient_v2_repo "$V2"
ours bs4_noorient --bs 4   # cue = zero fallback (wrong perspective input): TIMING ONLY, isolates the Orient V2 cost
ours bs4_orientbatch --bs 4 --orient_live v2 --orient_v2_repo "$V2" --orient_batch   # Orient cues of a batch in one forward
ours bs8_orientbatch --bs 8 --orient_live v2 --orient_v2_repo "$V2" --orient_batch
ours bs4_fp8         --bs 4 --orient_live v2 --orient_v2_repo "$V2" --orient_batch --fp8
python - "$OUTD" << 'PY' | tee -a "$OUTD/speed.txt" || true
import sys, json, numpy as np, pandas as pd
O = sys.argv[1]; ref = pd.read_csv(f"{O}/ours_bs4_orient/pred.csv", dtype=str).set_index("image_id")
lr = json.load(open(f"{O}/ours_bs4_orient/pred.csv.logits.json"))
for tag in ["bs1_orient", "bs8_orient", "bs4_orientbatch", "bs8_orientbatch", "bs4_fp8"]:
    try:
        p = pd.read_csv(f"{O}/ours_{tag}/pred.csv", dtype=str).set_index("image_id").loc[ref.index]
        lg = json.load(open(f"{O}/ours_{tag}/pred.csv.logits.json"))
        diff = max(float(np.abs(np.array(lg[i][d]) - np.array(lr[i][d])).max()) for i in lr for d in lr[i])
        agree = {d: round(float((p[d] == ref[d]).mean()), 4) for d in ref.columns}
        print(f"AGREE {tag} vs bs4_orient: label agreement {agree} | max |logit diff| {diff:.3f}")
    except Exception as e:
        print(f"AGREE {tag}: n/a ({type(e).__name__}: {e})")
PY
# FP8 accuracy: the full fold-0 holdout (2371 images), same eval path and inputs as the training job's EVAL ep0
# (bf16 reference: pmb5 0.852 with LoRA unmerged; per-image agreement with its saved logits printed below)
FE="$OUTD/fp8_eval"; mkdir -p "$FE"
python train.py --root "$GALAXUS_DATA_DIR/" --splits "$W/splits.json" --load "$LOADD" --tag ep0 --eval_only --epochs 1 --out "$FE" \
  --bf16 --head pointer --mask --features_parquet "$W/features_train.parquet" --orient_cues "$W/train_v2.npz" --bs 4 --fp8 > "$FE/stdout.txt" 2>&1 \
  || echo "FP8 EVAL FAILED" >> "$OUTD/speed.txt"
grep -E "EVAL|FP8:" "$FE/stdout.txt" | sed 's/^/FP8 holdout: /' | tee -a "$OUTD/speed.txt" || true
python - "$FE" "$LOADD" << 'PY' | tee -a "$OUTD/speed.txt" || true
import sys, glob, numpy as np
f = glob.glob(f"{sys.argv[1]}/**/val_logits*.npz", recursive=True); r = sorted(glob.glob(f"{sys.argv[2]}/val_logits_ep0.npz") + glob.glob(f"{sys.argv[2]}/**/val_logits*ep0*.npz", recursive=True))
if not f or not r: print("FP8 vs bf16 per-image: logits files not found", f, r); raise SystemExit
a, b = np.load(f[0], allow_pickle=True), np.load(r[0], allow_pickle=True)
print("FP8 vs bf16 logits files:", f[0].split("/")[-1], "vs", r[0].split("/")[-1], "| keys", sorted(a.files)[:8])
ia, ib = list(a["image_ids"]), {x: j for j, x in enumerate(b["image_ids"])}; common = [i for i, x in enumerate(ia) if x in ib]
jb = [ib[ia[i]] for i in common]; print(f"  aligned images: {len(common)} of {len(ia)} (bf16 file {len(ib)})")
for k in [k for k in a.files if k.startswith("logits_")]:
    x, y = a[k][common], b[k][jb]
    print(f"  {k}: argmax agreement {float((x.argmax(1) == y.argmax(1)).mean()):.4f}, max |diff| {float(np.abs(x - y).max()):.3f}")
PY
# OCR feature step (features.py: CV stats + RapidOCR + language hint), CPU with all pod cores, then the GPU engine
cd "$POD_ROOT/code"
echo "pod CPUs: $(nproc)" | tee -a "$OUTD/speed.txt"
python -m src.features --parts dev --limit 400 --workers "$(nproc)" 2>&1 | grep -E "img/s|error" | sed 's/^/OCR CPU features.py: /' | tee -a "$OUTD/speed.txt" || true
python hf/ocr_bench.py "$GALAXUS_DATA_DIR/dev_images" 300 2>&1 | tail -1 | tee -a "$OUTD/speed.txt" || true
(pip uninstall -y -q onnxruntime && pip install -q onnxruntime-gpu==1.32.0) 2>&1 | tail -1 || true
python hf/ocr_bench.py "$GALAXUS_DATA_DIR/dev_images" 300 --cuda 2>&1 | tail -2 | tee -a "$OUTD/speed.txt" || true
cat "$OUTD/speed.txt"
kill $SYNC 2> /dev/null || true; mine
echo "job done -> hf://buckets/$BUCKET/work/runs/$RUN"
