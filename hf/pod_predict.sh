#!/usr/bin/env bash
# Non-interactive prediction job on a Hugging Face L40S: same setup as hf/pod_train.sh, then train.py --predict on the
# dev split with a trained run from the bucket (work/runs/$LOAD_RUN, synced by hf_pod_setup.sh), Orient Anything V2 cues
# computed live (--orient_live v2), and a wall-clock img/s measurement (the 2 img/s rule). Launch like pod_train.sh with
#   -e BUCKET=Ogno/galaxus-work -e RUN=<out name> -e LOAD_RUN=pmb4 -e TAG=ep0 -e PREDICT_ARGS='--bf16 --head pointer ...'
# Output: work/runs/$RUN/<PART>_pred.csv (+ logits, log.txt, wall.txt), persisted to the bucket (private).
# PART=final (Sat 13:00): pass the passphrase as a job SECRET (--secrets PASSPHRASE, never -e / never in logs); the job
# decrypts final_encrypted.bin outside work/ (never persisted), then waits until codegott has put
# inputs/features_final.parquet in the bucket (WAIT_FEATS=1; PREDICT_ARGS must point --features_parquet there).
# WAIT_FEATS=1 with PART=dev tests that waiting path.
set -euo pipefail
: "${BUCKET:?}" "${RUN:?}" "${LOAD_RUN:?}" "${HF_TOKEN:?}" "${KAGGLE_API_TOKEN:?}"
TAG="${TAG:-ep0}"; PART="${PART:-dev}"; [ "$PART" = final ] && : "${PASSPHRASE:?PART=final needs --secrets PASSPHRASE}"
export PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
python3 --version; command -v python || ln -sf "$(command -v python3)" /usr/local/bin/python
command -v git > /dev/null || { apt-get update -qq && apt-get install -y -qq git tmux unzip libgl1 libglib2.0-0 > /dev/null; }
export POD_ROOT="${POD_ROOT:-$HOME/galaxus}"; mkdir -p "$POD_ROOT/code" && hf buckets sync "hf://buckets/$BUCKET/code" "$POD_ROOT/code"
sed -i -E 's/^(torch|torchvision)==/# image torch: \1==/' "$POD_ROOT/code/requirements.txt"   # see pod_train.sh
bash "$POD_ROOT/code/src/hf_pod_setup.sh"
pip uninstall -y -q torchaudio || true
python -c "import torch, transformers, peft, bitsandbytes; from transformers import AutoProcessor, AutoModelForMultimodalLM; print('imports ok: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
source "$POD_ROOT/env.sh"
pip install -q "pandas==3.1.1" "pyarrow==26.0.1" "accelerate==1.16.0" einops 2>&1 | tail -2 || true
if [ ! -f "$GALAXUS_DATA_DIR/dev.csv" ]; then
  (cd "$GALAXUS_DATA_DIR" && kaggle competitions download -c hackapertus-galaxus -q && unzip -q -o '*.zip' && rm -f ./*.zip)
fi
if [ "$PART" = final ]; then   # decrypt outside work/ (persist never uploads it); same code as kaggle/final_run.sh
  FIN="$POD_ROOT/final"; mkdir -p "$FIN"
  [ -n "$(find "$FIN" -name final.csv | head -1)" ] || python -c "import os, py7zr, sys; py7zr.SevenZipFile(sys.argv[1], password=os.environ['PASSPHRASE']).extractall(sys.argv[2])" "$GALAXUS_DATA_DIR/final_encrypted.bin" "$FIN"
  PCSV=$(find "$FIN" -name final.csv | head -1); PIMG=$(dirname "$PCSV")/final_images
else
  PCSV="$GALAXUS_DATA_DIR/dev.csv"; PIMG="$GALAXUS_DATA_DIR/dev_images"
fi
echo "predict part $PART: $PCSV ($(ls "$PIMG" | wc -l) images)"
V2="$POD_ROOT/Orient-Anything-V2"   # the authors' code at the tested commit (orient_cue.py docstring)
if [ ! -d "$V2" ]; then
  git clone -q https://github.com/SpatialVision/Orient-Anything-V2 "$V2"
  git -C "$V2" checkout -q 73b11c9dc83e84daeb563d0c766831f2c66b0a18
  touch "$V2/utils/__init__.py" "$V2/vggt/__init__.py"
fi
LOADD="$GALAXUS_WORK_DIR/runs/$LOAD_RUN"; ls "$LOADD" | grep -E "^(lora_|pointer_|features_formatter)" | tail -5
OUTD="$GALAXUS_WORK_DIR/runs/$RUN"; mkdir -p "$OUTD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$OUTD/gpu.txt"
mine() { hf buckets sync "$OUTD" "hf://buckets/$BUCKET/work/runs/$RUN" > /dev/null 2>&1 || true; }   # only this run dir: never overwrite a training job's files
( while sleep 300; do mine; done ) & SYNC=$!
cd galaxus/src/galaxus
DEVCSV="$PCSV"
if [ -n "${DEV_N:-}" ]; then   # pipeline/throughput test on the first DEV_N rows (csv-aware: titles may hold newlines)
  python -c "import pandas as p,sys; p.read_csv(sys.argv[1],dtype=str,keep_default_na=False).head(int(sys.argv[2])).to_csv(sys.argv[3],index=False)" "$DEVCSV" "$DEV_N" "$OUTD/dev_head.csv"
  DEVCSV="$OUTD/dev_head.csv"
fi
if [ "${WAIT_FEATS:-0}" = 1 ]; then   # features are built on codegott (OCR, 14 CPU workers) while this job sets up
  F="$GALAXUS_WORK_DIR/features_$PART.parquet"; rm -f "$F"; T0=$(date +%s)
  until hf buckets cp "hf://buckets/$BUCKET/inputs/features_$PART.parquet" "$F" > /dev/null 2>&1; do
    [ $(( $(date +%s) - T0 )) -lt 5400 ] || { echo "features_$PART.parquet never arrived"; exit 1; }; sleep 20; done
  echo "features_$PART.parquet arrived after $(( $(date +%s) - T0 )) s"
fi
if [ "${LOCAL_FEATS:-0}" = 1 ]; then   # no codegott: build features_$PART.parquet HERE, OCR on the GPU (sp2-tested setup)
  # onnxruntime-gpu 1.26.0 = last CUDA-12 build; libraries from torch's cu128 wheels. Never persisted (not in $OUTD).
  (pip uninstall -y -q onnxruntime onnxruntime-gpu; pip install -q onnxruntime-gpu==1.26.0) 2>&1 | tail -1 || true
  SP=$(python -c "import site; print(site.getsitepackages()[0])")
  export LD_LIBRARY_PATH="$(ls -d "$SP"/nvidia/*/lib 2> /dev/null | tr '\n' ':')$SP/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
  [ "$PART" = final ] && { [ -e "$GALAXUS_DATA_DIR/final" ] || ln -s "$(dirname "$PCSV")" "$GALAXUS_DATA_DIR/final"; }
  F="$GALAXUS_WORK_DIR/features_$PART.parquet"; rm -f "$F"; T0=$(date +%s)
  (cd "$POD_ROOT/code" && GALAXUS_OCR_CUDA=1 python -m src.features --parts "$PART" --workers "${OCR_WORKERS:-4}") 2>&1 | grep -E "img/s|WARNING|rror" | tee -a "$OUTD/features_log.txt"
  [ -f "$F" ] || { echo "features_$PART.parquet was not built"; exit 1; }
  echo "features_$PART.parquet built on this pod in $(( $(date +%s) - T0 )) s" | tee -a "$OUTD/wall.txt"
fi
N=$(python -c "import pandas as p,sys; print(len(p.read_csv(sys.argv[1],dtype=str)))" "$DEVCSV")
S=$(date +%s)
python train.py --root "$GALAXUS_DATA_DIR/" --load "$LOADD" --tag "$TAG" --epochs 1 --out "$OUTD" ${PREDICT_ARGS:-} \
  --orient_live v2 --orient_v2_repo "$V2" --predict "$DEVCSV" --images "$PIMG" --pred_out "$OUTD/${PART}_pred.csv" 2>&1 \
  | grep --line-buffered -v "it/s\]" | tee "$OUTD/stdout.txt" || echo "PREDICT FAILED" | tee -a "$OUTD/stdout.txt"
W=$(( $(date +%s) - S ))
echo "$PART predict wall $W s for $N images = $(python -c "print(round($N/max(1,$W),2))") img/s (includes model load)" | tee "$OUTD/wall.txt"
kill $SYNC 2> /dev/null || true; mine
echo "job done -> hf://buckets/$BUCKET/work/runs/$RUN"
