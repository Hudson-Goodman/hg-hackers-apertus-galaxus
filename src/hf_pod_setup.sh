#!/usr/bin/env bash
# Bootstrap a Hugging Face Job (started with `hf jobs run --ssh ...`) into a GPU "pod" for run_ablations.sh.
# Idempotent; the launch sheet is work/execution_summary_phase_b.md. It needs:
#   env     BUCKET=<hf-user>/galaxus-work   (private bucket holding code/, inputs/ and, later, work/)
#   secrets HF_TOKEN (Apertus is gated; also used for the bucket), KAGGLE_USERNAME + KAGGLE_KEY (competition data)
# It installs the GPU requirements, pulls inputs (features_*.parquet, splits.json) and any earlier work from the
# bucket, checks CUDA, and writes ~/galaxus/env.sh. After `source ~/galaxus/env.sh`, `persist` pushes
# $GALAXUS_WORK_DIR (runs, caches, ablations.md) back to the bucket: run it after every stage, the job disk is
# ephemeral. OCR_GPU=1 also swaps onnxruntime for onnxruntime-gpu (predict.py --ocr-gpu).
set -euo pipefail
: "${BUCKET:?set BUCKET=<hf-user>/galaxus-work (hf jobs run -e BUCKET=...)}"
ROOT="${POD_ROOT:-$HOME/galaxus}"
CODE="$ROOT/code"
mkdir -p "$ROOT/work" "$ROOT/data"

# tmux/unzip for the runbook; libgl1 + libglib2.0-0 for opencv (RapidOCR imports cv2, which needs libGL.so.1)
if ! command -v tmux > /dev/null || ! command -v unzip > /dev/null || ! ldconfig -p | grep -q libGL.so.1; then
  apt-get update -qq && apt-get install -y -qq tmux unzip libgl1 libglib2.0-0 > /dev/null
fi
command -v hf > /dev/null || pip install -q "huggingface-hub==1.33.0"
[ -f "$CODE/src/run_ablations.sh" ] || hf buckets sync "hf://buckets/$BUCKET/code" "$CODE"
# Order matters: work/ first (earlier runs/caches; `persist` also uploaded the features parquets an older job used),
# then inputs/ LAST so the canonical features_*.parquet and splits.json always win. The work/ pull also skips those
# files: `hf buckets sync` re-downloads only on a size difference or a newer remote mtime, and a fresh download is
# stamped "now", so a same-size stale copy from work/ would otherwise survive the inputs/ sync.
hf buckets sync "hf://buckets/$BUCKET/work" "$ROOT/work" \
  --exclude "features_*.parquet" --exclude "splits.json" 2> /dev/null || true     # earlier runs/caches, if any
hf buckets sync "hf://buckets/$BUCKET/inputs" "$ROOT/work"                         # canonical features_*.parquet, splits.json

pip install -q -r "$CODE/requirements-gpu.txt"
if [ "${OCR_GPU:-0}" = "1" ]; then
  pip uninstall -y -q onnxruntime && pip install -q onnxruntime-gpu==1.32.0
fi

cat > "$ROOT/env.sh" << EOF
export BUCKET="$BUCKET"
export GALAXUS_DATA_DIR="$ROOT/data" GALAXUS_WORK_DIR="$ROOT/work" HF_HUB_ENABLE_HF_TRANSFER=1 PY=python
export RUNS="$ROOT/work/runs" WORKERS="\${WORKERS:-6}"   # l40sx1 has 8 vCPUs
export SIZE="\${SIZE:-256}" BEST_LOSS="\${BEST_LOSS:-logit_adjusted}"   # the run_ablations.sh knobs, visible in this shell too
export SKIP_PIP=1   # requirements are installed (and torch possibly swapped for the driver): run_ablations.sh setup skips pip
persist() { hf buckets sync "\$GALAXUS_WORK_DIR" "hf://buckets/\$BUCKET/work" && echo "persisted to hf://buckets/\$BUCKET/work"; }
cd "$CODE"
EOF

# torch 2.15.0 exists only as a CUDA 13.2 build (needs a very recent driver). If a GPU is present but torch cannot use
# it, fall back to torch 2.14.1 + CUDA 12.6 (any 12.x-capable driver); the code needs nothing 2.15-specific.
if nvidia-smi > /dev/null 2>&1 && ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
  echo "torch $(python -c 'import torch; print(torch.__version__)') cannot use this driver: installing torch 2.14.1+cu126"
  CU126=https://download.pytorch.org/whl/cu126
  pip install -q --force-reinstall --no-deps torch==2.14.1 torchvision==0.29.1 --index-url "$CU126"   # keeps the other pins
  pip install -q torch==2.14.1 torchvision==0.29.1 --index-url "$CU126" --extra-index-url https://pypi.org/simple  # its CUDA 12 libs
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

python - << 'EOF'
import torch
assert torch.cuda.is_available(), "torch sees no GPU: check the torch wheel against the driver (nvidia-smi)"
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}")
EOF
python -c "from huggingface_hub import whoami; print('HF user:', whoami()['name'])"
echo "pod ready: tmux new -s g; source $ROOT/env.sh; bash src/run_ablations.sh setup"
