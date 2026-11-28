#!/usr/bin/env bash
# RunPod bootstrap (PyTorch/CUDA templates; 1-4x H100 80GB SXM / H200 / L40S) for src/run_ablations.sh. Idempotent:
# rerun it after a pod restart. The RunPod twin of src/hf_pod_setup.sh. Needs:
#   env  BUCKET=<hf-user>/galaxus-work   private bucket holding code/, inputs/ and work/
#        HF_TOKEN                       Apertus 1.5 is gated; also reads/writes the bucket
#        KAGGLE_API_TOKEN               competition data (downloaded by `run_ablations.sh setup`)
# Usage:
#   bash src/runpod_setup.sh          # setup: apt basics, Python deps, bucket sync, model prefetch, env.sh, GPU report
#   bash src/runpod_setup.sh sync     # only the bucket pulls: code/ -> work/ -> inputs/ (inputs LAST, canonical wins)
#   bash src/runpod_setup.sh probe    # first ~5-8 min on the pod: GPU OCR, 10-step timing at 256/384 px without
#                                     # gradient checkpointing (exact epoch time T), fused xIELU build + A/B
# Layout under $POD_ROOT (default /workspace/galaxus, RunPod's persistent volume; else ~/galaxus): code/, work/,
# data/, hf_home/ (the 18 GB model survives pod restarts), venv/ (only if the image's Python is < 3.12) and env.sh.
# Python: our pins (numpy 2.5.5, scipy 1.18.1, lingua 2.2.0) need Python >= 3.12. On a >= 3.12 image whose torch
# already sees the GPU (torch >= 2.5), that torch build is kept and everything else is installed around it.
# Otherwise a Python 3.12 venv (uv) gets the full requirements-gpu.txt, with the CUDA 12.6 torch fallback for older
# drivers, exactly as hf_pod_setup.sh.
set -euo pipefail
: "${BUCKET:?set BUCKET=<hf-user>/galaxus-work}"
if [ -z "${POD_ROOT:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ]; then POD_ROOT=/workspace/galaxus; else POD_ROOT="$HOME/galaxus"; fi
fi
CODE="$POD_ROOT/code"
WORK="$POD_ROOT/work"
DATA="$POD_ROOT/data"
VENV="$POD_ROOT/venv"
export HF_HOME="${HF_HOME:-$POD_ROOT/hf_home}" HF_HUB_ENABLE_HF_TRANSFER=1 PIP_ROOT_USER_ACTION=ignore
mkdir -p "$CODE" "$WORK" "$DATA" "$HF_HOME"
say() { printf '\n=== %s\n' "$*"; }

pull() {  # the three bucket pulls, in this order (tests/test_pipeline.py checks it)
  say "sync code/ -> $CODE"
  if [ "${SKIP_CODE_SYNC:-0}" != "1" ]; then hf buckets sync "hf://buckets/$BUCKET/code" "$CODE"; fi
  say "sync work/ -> $WORK (earlier runs + 256 px codes/ + DINOv2 aux/; never features_*.parquet or splits.json)"
  # A fresh download is stamped "now" and sync only re-downloads on a size change or a newer remote mtime, so a
  # same-size stale features parquet from work/ would survive the inputs/ pull below: hence the excludes.
  hf buckets sync "hf://buckets/$BUCKET/work" "$WORK" --exclude "features_*.parquet" --exclude "splits.json" \
    --exclude "*.tmp.npz" --exclude ".ablations.lock" || echo "(no work/ in the bucket yet)"
  say "sync inputs/ -> $WORK (LAST: canonical features_*.parquet and splits.json always win)"
  hf buckets sync "hf://buckets/$BUCKET/inputs" "$WORK"
}

stage="${1:-setup}"

if [ "$stage" = "sync" ]; then
  command -v hf > /dev/null || { echo "hf CLI missing: run 'bash src/runpod_setup.sh' (setup) first"; exit 1; }
  pull
  exit 0
fi

if [ "$stage" = "probe" ]; then
  # shellcheck disable=SC1091
  source "$POD_ROOT/env.sh"
  [ -f "$GALAXUS_DATA_DIR/train.csv" ] || bash src/run_ablations.sh setup
  # Scratch work dir OUTSIDE $GALAXUS_WORK_DIR: probe runs never touch ablations.md or runs/, caches are read through
  # links (never written), and `persist` cannot upload the linked caches a second time. Results are copied back below.
  PROBE="$POD_ROOT/probe"
  RESULTS="$GALAXUS_WORK_DIR/probe"
  mkdir -p "$PROBE/work" "$RESULTS"
  for name in features_train.parquet features_dev.parquet splits.json codes aux; do
    if [ -e "$GALAXUS_WORK_DIR/$name" ]; then ln -sfn "$GALAXUS_WORK_DIR/$name" "$PROBE/work/$name"; fi
  done
  timing() {  # timing <size> <label>: 10 optimizer steps (bs PROBE_BATCH_SIZE, accum 1), no GC, CV + OCR prompts
    GALAXUS_WORK_DIR="$PROBE/work" CUDA_VISIBLE_DEVICES="${PROBE_GPU:-0}" python -m src.train --fold 0 --image-size "$1" \
      --limit-train 64 --limit-val 32 --max-steps 10 --eval-every 10 --log-every 5 --no-eval-tta \
      --batch-size "${PROBE_BATCH_SIZE:-4}" --grad-accum 1 --workers 4 --no-gradient-checkpointing \
      --run-name "probe_$2_s$1" > "$PROBE/train_$2_s$1.log" 2>&1 || echo "WARN timing at $1 px failed (OOM?): $PROBE/train_$2_s$1.log"
    grep -E "^step|out of memory|Error" "$PROBE/train_$2_s$1.log" | tail -3 || true
  }

  say "probe 1/4: RapidOCR on the GPU (resolves D1: is CPU OCR still the bottleneck?)"
  if ! python -c "import onnxruntime as o, sys; sys.exit(0 if 'CUDAExecutionProvider' in o.get_available_providers() else 1)" 2> /dev/null; then
    pip uninstall -y -q onnxruntime && pip install -q onnxruntime-gpu==1.32.0 || echo "WARN onnxruntime-gpu install failed"
  fi
  python -c "import onnxruntime as o; print('onnxruntime providers:', o.get_available_providers())" || true
  # own output file: the default <work>/ocr_bench_raw.parquet holds the laptop CPU benchmark (work/ocr_speed_bench.md)
  python -m src.ocr_bench run --cuda --limit "${OCR_PROBE_LIMIT:-100}" --out "$PROBE/ocr_bench_raw_cuda.parquet" 2>&1 | tail -12 \
    || echo "WARN GPU OCR benchmark failed"
  echo "CPU reference (laptop, 1 thread): s1280 median 463 ms / mean 860 ms on the same stratified sample"

  say "probe 2/4: timing without gradient checkpointing (Python xIELU)"
  for size in ${PROBE_SIZES:-256 384}; do timing "$size" base; done

  say "probe 3/4: fused CUDA xIELU (experimental, non-fatal)"
  pip install -q --no-build-isolation "git+https://github.com/nickjbrowning/XIELU" > "$PROBE/xielu_build.log" 2>&1 \
    || echo "WARN xIELU build failed (non-fatal): $PROBE/xielu_build.log"
  if python -c "import xielu" 2> /dev/null; then
    echo "xielu imports: transformers will use the fused kernel"
    say "probe 4/4: timing with fused xIELU (256 px)"
    timing 256 xielu
  else
    echo "xielu not importable: transformers keeps the Python fallback (as on the L40S)"
  fi

  python - "$PROBE/work/runs" << 'EOF'
import json, sys
from pathlib import Path

EXAMPLES_PER_EPOCH = 11264  # r1: 9,505 Fold-0 train rows with rare repeats (mirror-aug runs have more)
for log in sorted(Path(sys.argv[1]).glob("probe_*/train_log.jsonl")):
    steps = [json.loads(line) for line in log.read_text().splitlines()]
    steps = [s for s in steps if "seconds_per_step" in s]
    if not steps:
        continue
    last = steps[-1]  # the window of steps 6-10: past warm-up
    batch = json.loads((log.parent / "args.json").read_text())["batch_size"]
    minutes = EXAMPLES_PER_EPOCH / batch * last["seconds_per_step"] / 60
    print(f"{log.parent.name}: {last['seconds_per_step']:.2f} s/step at bs {batch}, {last['tokens_per_s']:.0f} tok/s, "
          f"peak {last['peak_gb']:.1f} GB -> one Fold-0 epoch T ~ {minutes:.0f} min of training (L40S r1: ~57 min with GC)")
EOF
  cp "$PROBE"/*.log "$RESULTS/" 2> /dev/null || true
  cp "$PROBE/ocr_bench_raw_cuda.parquet" "$RESULTS/" 2> /dev/null || true
  for run in "$PROBE"/work/runs/probe_*; do
    [ -d "$run" ] || continue
    mkdir -p "$RESULTS/$(basename "$run")"
    cp "$run/train_log.jsonl" "$run/args.json" "$RESULTS/$(basename "$run")/" 2> /dev/null || true
  done
  echo "probe results: $RESULTS (small files; run persist to keep them)"
  exit 0
fi

if [ "$stage" != "setup" ]; then
  echo "usage: bash src/runpod_setup.sh [setup|sync|probe]"
  exit 2
fi

# ------------------------------------------------------------------------------------------------- setup
say "apt basics (only what is missing)"
SUDO=""
[ "$(id -u)" = "0" ] || SUDO="sudo"
missing=()
for tool in tmux unzip 7z git; do command -v "$tool" > /dev/null || missing+=("$tool"); done
ldconfig -p 2> /dev/null | grep -q libGL.so.1 || missing+=(libgl1)          # opencv (RapidOCR imports cv2)
ldconfig -p 2> /dev/null | grep -q libglib-2.0.so.0 || missing+=(libglib2.0-0)
if [ "${#missing[@]}" -gt 0 ]; then
  echo "installing: ${missing[*]}"
  packages=(tmux unzip p7zip-full git libgl1 libglib2.0-0)
  $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq "${packages[@]}" > /dev/null
fi

say "Python environment"
SYS_PY="$(command -v python3 || command -v python)"
SYS_VERSION="$("$SYS_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PRESERVE_TORCH=0
USE_VENV=0
if "$SYS_PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
  PY="$SYS_PY"
  if "$PY" -c "import sys, torch; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.cuda.is_available() and v >= (2, 5) else 1)" 2> /dev/null; then
    PRESERVE_TORCH=1
  fi
else
  USE_VENV=1
  echo "image Python $SYS_VERSION < 3.12 (numpy 2.5.5 / scipy 1.18.1 / lingua 2.2.0 need 3.12): using a 3.12 venv at $VENV"
  if [ ! -x "$VENV/bin/python" ]; then
    command -v uv > /dev/null || "$SYS_PY" -m pip install -q uv
    uv venv --seed --python 3.12 "$VENV"
  fi
  PY="$VENV/bin/python"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
"$PY" -m pip install -q "huggingface-hub==1.33.0" "hf_transfer==0.1.9"
echo "python $("$PY" -c 'import sys; print(sys.version.split()[0])') at $PY; keep the image's torch: $PRESERVE_TORCH"

pull

say "Python packages"
if [ "$PRESERVE_TORCH" = "1" ]; then
  REQ="$(mktemp -d)"
  # requirements-gpu.txt includes `-r requirements.txt`, resolved next to it: copy both, drop only the torch pins
  cp "$CODE/requirements-gpu.txt" "$REQ/requirements-gpu.txt"
  grep -v -E '^[[:space:]]*(torch|torchvision)[[:space:]]*(==|>=|<=|~=|$)' "$CODE/requirements.txt" > "$REQ/requirements.txt"
  "$PY" -c "import torch; print(f'torch=={torch.__version__}')" > "$REQ/constraints.txt"
  "$PY" -c "import torchvision; print(f'torchvision=={torchvision.__version__}')" >> "$REQ/constraints.txt" 2> /dev/null || true
  echo "keeping $(tr '\n' ' ' < "$REQ/constraints.txt")(the pod's CUDA build)"
  if ! "$PY" -m pip install -q -r "$REQ/requirements-gpu.txt" -c "$REQ/constraints.txt"; then
    echo "WARN a pinned package needs a different torch: installing the full requirements-gpu.txt instead"
    PRESERVE_TORCH=0
  fi
fi
if [ "$PRESERVE_TORCH" = "0" ]; then
  "$PY" -m pip install -q -r "$CODE/requirements-gpu.txt"
  # torch 2.15.0 exists only as a CUDA 13.2 build (very recent drivers). If the GPU is there but torch cannot use
  # it, fall back to torch 2.14.1 + CUDA 12.6 (any 12.x driver), as hf_pod_setup.sh does.
  if nvidia-smi > /dev/null 2>&1 && ! "$PY" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "torch $("$PY" -c 'import torch; print(torch.__version__)') cannot use this driver: installing torch 2.14.1+cu126"
    CU126=https://download.pytorch.org/whl/cu126
    "$PY" -m pip install -q --force-reinstall --no-deps torch==2.14.1 torchvision==0.29.1 --index-url "$CU126"
    "$PY" -m pip install -q torch==2.14.1 torchvision==0.29.1 --index-url "$CU126" --extra-index-url https://pypi.org/simple
  fi
fi
if [ "${OCR_GPU:-0}" = "1" ]; then
  "$PY" -m pip uninstall -y -q onnxruntime && "$PY" -m pip install -q onnxruntime-gpu==1.32.0
fi

say "GPUs"
NGPU="$(nvidia-smi --list-gpus 2> /dev/null | wc -l | tr -d ' ')"
nvidia-smi --list-gpus || echo "nvidia-smi not available"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
VRAM_GB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2> /dev/null | head -1 | awk '{printf "%d", $1 / 1024}')"
VRAM_GB="${VRAM_GB:-0}"
GC_DEFAULT=1
[ "$VRAM_GB" -ge 70 ] && GC_DEFAULT=0   # Run 0: 256 px bs 4 without GC peaks at 37 GB (short prompts); 80+ GB GPUs only
CPUS="$(nproc)"
WORKERS_DEFAULT=$(( CPUS / (NGPU > 0 ? NGPU : 1) - 1 ))
[ "$WORKERS_DEFAULT" -ge 2 ] || WORKERS_DEFAULT=2
[ "$WORKERS_DEFAULT" -le 12 ] || WORKERS_DEFAULT=12

cat > "$POD_ROOT/env.sh" << EOF
# written by src/runpod_setup.sh: source it in every shell (tmux pane) on the pod
export BUCKET="$BUCKET" POD_ROOT="$POD_ROOT" HF_HOME="$HF_HOME" HF_HUB_ENABLE_HF_TRANSFER=1 PIP_ROOT_USER_ACTION=ignore
$( [ "$USE_VENV" = "1" ] && echo "source \"$VENV/bin/activate\"" )
export GALAXUS_DATA_DIR="$DATA" GALAXUS_WORK_DIR="$WORK" RUNS="$WORK/runs" PY=python TOKENIZERS_PARALLELISM=false
export NGPU="$NGPU" WORKERS="\${WORKERS:-$WORKERS_DEFAULT}"   # CPU workers per run: $CPUS vCPUs / $NGPU GPUs
export SIZE="\${SIZE:-256}" BEST_LOSS="\${BEST_LOSS:-logit_adjusted}" GRAD_CKPT="\${GRAD_CKPT:-$GC_DEFAULT}"   # GPU: ${VRAM_GB} GB
export SKIP_PIP=1   # requirements are installed: run_ablations.sh setup must not reinstall torch
persist() { hf buckets sync "\$GALAXUS_WORK_DIR" "hf://buckets/\$BUCKET/work" --exclude "*.tmp.npz" --exclude ".ablations.lock" && echo "persisted to hf://buckets/\$BUCKET/work"; }
# gpu_run <gpu> <stage> [KEY=VALUE ...]: one run_ablations.sh stage on one GPU in the background, logged to work/logs/
gpu_run() {
  local gpu="\$1" stage="\$2"; shift 2
  mkdir -p "\$GALAXUS_WORK_DIR/logs"
  local log="\$GALAXUS_WORK_DIR/logs/\${stage}_gpu\${gpu}.log"
  ( cd "$CODE" && env CUDA_VISIBLE_DEVICES="\$gpu" "\$@" bash src/run_ablations.sh "\$stage" ) > "\$log" 2>&1 &
  echo "GPU \$gpu: \$stage \$* (pid \$!) -> \$log"
}
cd "$CODE"
EOF

if [ "${PREFETCH_MODEL:-1}" = "1" ]; then
  say "prefetch swiss-ai/Apertus-v1.5-8B into $HF_HOME (once, so parallel runs never race on the download)"
  hf download swiss-ai/Apertus-v1.5-8B > /dev/null && echo "model cached" || echo "WARN prefetch failed: check HF_TOKEN and the gated-model terms"
fi

"$PY" - << 'EOF'
import torch
assert torch.cuda.is_available(), "torch sees no GPU: check the torch wheel against the driver (nvidia-smi)"
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
memory = [round(torch.cuda.get_device_properties(i).total_memory / 1024**3) for i in range(torch.cuda.device_count())]
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, {len(names)} GPU(s): " + ", ".join(f"{n} {m} GB" for n, m in zip(names, memory)))
EOF
"$PY" -c "from huggingface_hub import whoami; print('HF user:', whoami()['name'])"
echo "pod ready: tmux new -s g; source $POD_ROOT/env.sh; bash src/run_ablations.sh setup; bash src/runpod_setup.sh probe"
