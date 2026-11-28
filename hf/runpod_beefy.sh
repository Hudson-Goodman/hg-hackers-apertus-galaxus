#!/usr/bin/env bash
# RunPod 1-4x H100 80GB / H200 141GB: bootstrap + launcher for both tracks at 384 px. Idempotent; run from the repo
# checkout (e.g. git clone into /workspace/galaxus/code). Python 3.12 PyTorch template (the pins need >= 3.12).
#   env: HF_TOKEN (Apertus is gated), KAGGLE_API_TOKEN (data), optional BUCKET=<user>/galaxus-work (pulls inputs/ first)
#   bash hf/runpod_beefy.sh setup                    # deps, GPU OCR, Orient V2, data, splits, features, cues, prefetch, env.sh
#   bash hf/runpod_beefy.sh smoke                    # PX=384 BS=4: s/img, peak GiB, projected epoch minutes on this GPU
#   GPU=0 RUN=pmb7_384_f0 bash hf/runpod_beefy.sh train-t2          # Track 2 (galaxus train.py), Fold 0, in the background
#   GPU=1 RUN=t1_dino_orient_384_f0 bash hf/runpod_beefy.sh train-t1 # Track 1 (src/train.py); FOLD=all for the final model
#   GPU=0 RUN=pmb7_384_f0 TAG=best bash hf/runpod_beefy.sh eval-tta  # Fold 0 raw vs --flip_tta_persp (gate TTA honestly)
#   GPU=0 RUN=pmb7_384_f0 TAG=best TTA=1 bash hf/runpod_beefy.sh predict-dev     # TRACK=t1 for a Track 1 run
#   PASSPHRASE=... (env only, never argv) ... bash hf/runpod_beefy.sh predict-final
# Knobs: PX EPOCHS BS GA NO_GC LR HEAD_LR EVAL_EVERY SAVE_EVERY OVERRIDES (verified label fixes csv) FULL_TRAIN=1 PROMPT_MODE=full
# EXTRA (more train.py flags), TTA_ENTROPY. Blend: python -m src.ensemble --part val --logits <t1 val_logits.npz> <t2 npz>
set -euo pipefail
CODE="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${POD_ROOT:-}" ]; then if [ -w /workspace ]; then POD_ROOT=/workspace/galaxus; else POD_ROOT="$HOME/galaxus"; fi; fi
DATA="$POD_ROOT/data"; W="$POD_ROOT/work"; RUNS="$W/runs"; V2="$POD_ROOT/Orient-Anything-V2"; G="$CODE/galaxus/src/galaxus"
export GALAXUS_DATA_DIR="$DATA" GALAXUS_WORK_DIR="$W" HF_HOME="${HF_HOME:-$POD_ROOT/hf_home}" HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PIP_ROOT_USER_ACTION=ignore PIP_BREAK_SYSTEM_PACKAGES=1
mkdir -p "$DATA" "$W/logs" "$RUNS" "$HF_HOME"
if [ -f "$POD_ROOT/env.sh" ]; then source "$POD_ROOT/env.sh"; fi
say() { printf '\n=== %s\n' "$*"; }
PX="${PX:-384}"; EPOCHS="${EPOCHS:-2}"; BS="${BS:-4}"; GA="${GA:-8}"; WORKERS="${WORKERS:-6}"; TAG="${TAG:-best}"
T2=(--bf16 --head pointer --mask --features_parquet "$W/features_train.parquet" --orient_cues "$W/train_v2.npz" --orient_mlp
    --orient_gate_init 0.2 --px "$PX" --area_resize --r 32 --lr "${LR:-1e-4}" --head_lr "${HEAD_LR:-1e-3}" --weight_decay 0.01
    --label_smoothing 0.03 --logit_adj 0.4 --sched cosine --mirror_aug --bs "$BS" --ga "$GA" --ntrain 0
    --splits "$W/splits.json" --prompt_mode "${PROMPT_MODE:-short}")
if [ "${NO_GC:-1}" = 1 ]; then T2+=(--no_gc); fi   # 80 GB: no gradient checkpointing (NO_GC=0 if the smoke OOMs at BS=2)
if [ -n "${OVERRIDES:-}" ]; then T2+=(--label_overrides "$OVERRIDES"); fi
bg() {  # bg <log> <cmd...>: detached from the ssh session, on $GPU
  local log="$1"; shift
  CUDA_VISIBLE_DEVICES="${GPU:-0}" setsid nohup "$@" > "$log" 2>&1 < /dev/null &
  echo "GPU ${GPU:-0}: pid $! -> $log   (tail -f $log)"
}
model_flags() {  # model_flags <run dir> <part> <dir of that part's features/cues>: the run's own flags (args.json) + its inputs
  if [ ! -f "$1/args.json" ]; then echo "${MODEL_ARGS:?$1 has no args.json (older run): set MODEL_ARGS to its model flags}"; return; fi
  python - "$1/args.json" "$2" "$3" "$W" "$V2" << 'PY'
import json, sys
a, part, fw, w, v2 = json.load(open(sys.argv[1])), *sys.argv[2:]
o = ["--head", a["head"], "--px", str(a["px"]), "--r", str(a["r"]), "--hproj", str(a.get("hproj", 512)), "--prompt_mode", a.get("prompt_mode", "short")]
o += [f"--{k}" for k in ("mask", "feat", "orient_mlp", "area_resize", "bf16") if a.get(k)]
if a.get("features_parquet"): o += ["--features_parquet", f"{fw}/features_{part}.parquet"]
if a.get("orient_cues"):  # the train cues first (their mean/std); a cue missing on dev/final is computed live, never zeroed
    o += ["--orient_cues", f"{w}/train_v2.npz" + ("" if part == "train" else f",{fw}/{part}_v2.npz")]
    o += ["--orient_live", "v2", "--orient_v2_repo", v2, "--orient_batch"] if part != "train" else []
print(" ".join(o))
PY
}
cues() {  # cues <csv> <out dir> <part> --images dir | --root dir/: Orient Anything V2 cues (GPU, batched) + orient_<part>.parquet
  [ -f "$2/$3_v2.npz" ] || python "$G/orient_cue.py" --csv "$1" "${@:4}" --model v2 --v2_repo "$V2" --out "$2/$3_v2.npz" --batch 32 --workers 8
  [ -f "$2/orient_$3.parquet" ] || python "$G/orient_cue.py" to_parquet "$2/$3_v2.npz" "$2/orient_$3.parquet"
}

case "${1:-help}" in
setup)
  say "apt + Python $(python -c 'import sys; print(sys.version.split()[0])')"
  python -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "need Python >= 3.12 (numpy/scipy/lingua pins): pick a py3.12 template"; exit 1; }
  { command -v git && command -v tmux && command -v unzip && ldconfig -p | grep -q libGL.so.1; } > /dev/null 2>&1 \
    || { apt-get update -qq && apt-get install -y -qq git tmux unzip libgl1 libglib2.0-0 > /dev/null; }  # libGL: opencv (RapidOCR)
  REQ="$(mktemp -d)"; cp "$CODE/requirements-gpu.txt" "$REQ/"; cp "$CODE/requirements.txt" "$REQ/"; : > "$REQ/c.txt"
  if python -c "import sys, torch; sys.exit(not torch.cuda.is_available())" 2> /dev/null; then  # keep the image's CUDA torch
    sed -i -E 's/^(torch|torchvision)==/# image torch: \1==/' "$REQ/requirements.txt"
    python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')" > "$REQ/c.txt"
  fi
  pip install -q -r "$REQ/requirements-gpu.txt" -c "$REQ/c.txt"; pip uninstall -y -q torchaudio 2> /dev/null || true  # a mismatched torchaudio breaks transformers
  python -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU: use a template whose torch matches the driver'; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
  CU=$(python -c "import torch; print(torch.version.cuda.split('.')[0])"); ORT=$([ "$CU" = 12 ] && echo 1.26.0 || echo 1.32.0)  # src/features.py note
  python -c "import onnxruntime as o, sys; sys.exit(o.__version__ != '$ORT' or 'CUDAExecutionProvider' not in o.get_available_providers())" 2> /dev/null \
    || { pip uninstall -y -q onnxruntime onnxruntime-gpu; pip install -q "onnxruntime-gpu==$ORT"; }
  SP=$(python -c "import site; print(site.getsitepackages()[0])")
  LDP="$(ls -d "$SP"/nvidia/*/lib 2> /dev/null | tr '\n' ':')$SP/torch/lib:/usr/local/cuda/lib64"; export LD_LIBRARY_PATH="$LDP:${LD_LIBRARY_PATH:-}"
  python - << 'PY' || echo "WARN GPU OCR unavailable: OCR runs on the CPU (slower features, same results)"
import glob, os, onnxruntime as o, rapidocr_onnxruntime as r
det = sorted(glob.glob(os.path.join(os.path.dirname(r.__file__), "models", "*det*.onnx")))[0]
got = o.InferenceSession(det, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]).get_providers()
print("onnxruntime", o.__version__, "providers", got); assert got[0] == "CUDAExecutionProvider"
PY
  say "Orient-Anything-V2 @ 73b11c9"
  if [ ! -d "$V2" ]; then git clone -q https://github.com/SpatialVision/Orient-Anything-V2 "$V2"; git -C "$V2" checkout -q 73b11c9dc83e84daeb563d0c766831f2c66b0a18; fi
  touch "$V2/utils/__init__.py" "$V2/vggt/__init__.py"
  say "data (final_encrypted.bin stays encrypted)"
  if [ ! -f "$DATA/train.csv" ]; then (cd "$DATA" && kaggle competitions download -c hackapertus-galaxus -q && unzip -q -o hackapertus-galaxus.zip && rm -f hackapertus-galaxus.zip); fi
  [ "$(sha256sum "$DATA/final_encrypted.bin" | cut -d' ' -f1)" = 4b37a260c9fcc0325e8ee43ec5db1519dea7ff6ced0d918fb691c1c563506465 ] && echo "final_encrypted.bin SHA-256 OK" || { echo "final_encrypted.bin SHA-256 MISMATCH"; exit 1; }
  say "inputs: canonical from the bucket if set, else built here"
  if [ -n "${BUCKET:-}" ]; then hf buckets sync "hf://buckets/$BUCKET/inputs" "$W"; fi
  [ -f "$W/splits.json" ] || (cd "$CODE" && python -m src.splits)
  { [ -f "$W/features_train.parquet" ] && [ -f "$W/features_dev.parquet" ]; } \
    || (cd "$CODE" && GALAXUS_OCR_CUDA=1 python -m src.features --parts train dev --workers "${OCR_WORKERS:-6}")
  cues "$DATA/train.csv" "$W" train --root "$DATA/"; cues "$DATA/dev.csv" "$W" dev --root "$DATA/"
  python -c "import pandas as p, sys; sys.exit('orient_azimuth' not in p.read_parquet(sys.argv[1]).columns)" "$W/features_train.parquet" \
    || (cd "$CODE" && python -m src.features --merge-orient "$W/orient_train.parquet" "$W/orient_dev.parquet" --parts train dev)  # Track 1 --use-orient
  say "prefetch (once, so parallel GPUs never race on a download)"
  hf download swiss-ai/Apertus-v1.5-8B > /dev/null && hf download facebook/dinov2-with-registers-base > /dev/null && echo "models cached"
  hf download Viglong/OriAnyV2_ckpt demo_ckpts/rotmod_realrotaug_best.pt > /dev/null
  cat > "$POD_ROOT/env.sh" << EOF
export GALAXUS_DATA_DIR="$DATA" GALAXUS_WORK_DIR="$W" RUNS="$RUNS" HF_HOME="$HF_HOME" HF_HUB_ENABLE_HF_TRANSFER=1 GALAXUS_OCR_CUDA=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false LD_LIBRARY_PATH="$LDP:\${LD_LIBRARY_PATH:-}"
persist() { hf buckets sync "$W" "hf://buckets/\${BUCKET:?}/work" --exclude "*.tmp.npz" && echo "persisted"; }
EOF
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
  python -c "from huggingface_hub import whoami; print('HF user:', whoami()['name'])"
  echo "ready: source $POD_ROOT/env.sh; bash hf/runpod_beefy.sh smoke";;
smoke)
  O="$W/smoke/t2_px${PX}_bs$BS"; rm -rf "$O"
  (cd "$G" && CUDA_VISIBLE_DEVICES="${GPU:-0}" python train.py --root "$DATA/" --out "$O" "${T2[@]}" --epochs 1 --max_steps "${SMOKE_IMAGES:-160}" ${EXTRA:-}) 2>&1 \
    | grep --line-buffered -E "train pool|^ep 0|rror|memory" || true
  python - "$O/log.txt" << 'PY' || echo "no training step finished: see $O/log.txt (OOM? BS=2, or NO_GC=0)"
import re, sys
t = open(sys.argv[1]).read(); pool = int(re.search(r"train pool (\d+)", t)[1]); s, peak = re.findall(r"([\d.]+)s/it .* peak ([\d.]+)GiB", t)[-1]
print(f"SMOKE {float(s):.2f} s/img (incl. warm-up), peak {peak} GiB -> one epoch of {pool} images ~ {float(s) * pool / 60:.0f} min")
PY
  ;;
train-t2)
  : "${RUN:?}"; O="$RUNS/$RUN"; mkdir -p "$O"; ARGS=("${T2[@]}" --epochs "$EPOCHS" --eval_every "${EVAL_EVERY:-4752}" --save_every "${SAVE_EVERY:-2400}")
  if [ "${FULL_TRAIN:-0}" = 1 ]; then ARGS+=(--full_train); fi   # all of train.csv: no holdout, saves lora_ep<N>
  cd "$G" && bg "$O/stdout.txt" python train.py --root "$DATA/" --out "$O" "${ARGS[@]}" ${EXTRA:-};;
train-t1)
  : "${RUN:?}"; ARGS=(--fold "${FOLD:-0}" --image-size "${SIZE:-$PX}" --epochs "$EPOCHS" --loss logit_adjusted --use-cv-features --use-ocr --use-orient
    --max-text-tokens 352 --mirror-aug --mirror-mode lr --aux-encoder facebook/dinov2-with-registers-base --aux-tokens 17 --head-type cross_dim
    --semantic-head-init --no-gradient-checkpointing --batch-size "$BS" --grad-accum "${GA1:-4}" --workers "$WORKERS" --run-name "$RUN")
  if [ -n "${OVERRIDES:-}" ]; then ARGS+=(--label-overrides-csv "$OVERRIDES"); fi
  cd "$CODE" && bg "$W/logs/$RUN.txt" python -m src.train "${ARGS[@]}" ${EXTRA:-};;
eval-tta)
  : "${RUN:?}"; L="$RUNS/$RUN"; MF="$(model_flags "$L" train "$W")"; read -r -a M <<< "$MF"
  for v in raw flip; do
    F=(); [ $v = flip ] && F=(--flip_tta_persp --tta_entropy "${TTA_ENTROPY:-0.25}")
    (cd "$G" && CUDA_VISIBLE_DEVICES="${GPU:-0}" python train.py --root "$DATA/" --splits "$W/splits.json" --load "$L" --tag "$TAG" --eval_only \
      --out "$L/evaltta_${v}_$TAG" "${M[@]}" --bs 8 ${F[@]+"${F[@]}"} > "$L/evaltta_${v}_$TAG.txt" 2>&1) || { tail -5 "$L/evaltta_${v}_$TAG.txt"; exit 1; }
    echo "$v: $(grep -h -E "^EVAL|^TTA" "$L/evaltta_${v}_$TAG/log.txt" | tr '\n' ' ')"
  done;;
predict-dev|predict-final)
  : "${RUN:?}"; L="$RUNS/$RUN"; PART="${1#predict-}"; CSV="$DATA/dev.csv"; IMG="$DATA/dev_images"; FW="$W"
  if [ "$PART" = final ]; then  # decrypted + derived final files live OUTSIDE $W (never persisted); passphrase via env only
    : "${PASSPHRASE:?export PASSPHRASE (env only, never on a command line)}"; FIN="$POD_ROOT/final"; FW="$POD_ROOT/final_work"; mkdir -p "$FIN" "$FW"
    [ -n "$(find "$FIN" -name final.csv | head -1)" ] || python -c "import os, py7zr, sys; py7zr.SevenZipFile(sys.argv[1], password=os.environ['PASSPHRASE']).extractall(sys.argv[2])" "$DATA/final_encrypted.bin" "$FIN"
    CSV=$(find "$FIN" -name final.csv | head -1); IMG="$(dirname "$CSV")/final_images"; [ -e "$DATA/final" ] || ln -s "$(dirname "$CSV")" "$DATA/final"
    T=$(date +%s); [ -f "$FW/features_final.parquet" ] || (cd "$CODE" && GALAXUS_WORK_DIR="$FW" GALAXUS_OCR_CUDA=1 python -m src.features --parts final --workers "${OCR_WORKERS:-6}")
    cues "$CSV" "$FW" final --images "$IMG"; echo "final features + cues: $(( $(date +%s) - T )) s"
  fi
  O="$L/predict_${PART}_$TAG"; mkdir -p "$O"; N=$(python -c "import pandas as p, sys; print(len(p.read_csv(sys.argv[1], dtype=str)))" "$CSV"); T=$(date +%s)
  ( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU:-0}"; done ) > "$O/vram_mib.txt" 2> /dev/null & MON=$!
  if [ "${TRACK:-t2}" = t1 ]; then
    (cd "$CODE" && CUDA_VISIBLE_DEVICES="${GPU:-0}" python -m src.predict --checkpoint "$L/best" --part "$PART" --flip-tta --tta-threshold 0.9 --ocr-gpu \
      --workers "$WORKERS" --orient-parquet "$FW/orient_$PART.parquet" --out-dir "$O") 2>&1 | tee "$O/stdout.txt"
  else
    MF="$(model_flags "$L" "$PART" "$FW")"; read -r -a M <<< "$MF"
    F=(); [ "${TTA:-0}" = 1 ] && F=(--flip_tta_persp --tta_entropy "${TTA_ENTROPY:-0.25}")
    (cd "$G" && CUDA_VISIBLE_DEVICES="${GPU:-0}" python train.py --load "$L" --tag "$TAG" --epochs 1 --out "$O" "${M[@]}" --bs 8 --sort_len ${F[@]+"${F[@]}"} \
      --predict "$CSV" --images "$IMG" --pred_out "$O/${PART}_pred.csv") 2>&1 | grep --line-buffered -v "it/s\]" | tee "$O/stdout.txt"
  fi
  S=$(( $(date +%s) - T )); { kill $MON && wait $MON; } 2> /dev/null || true
  echo "$PART: $N images in $S s = $(python -c "print(round($N / max(1, $S), 2))") img/s wall (incl. model load), peak GPU $(sort -n "$O/vram_mib.txt" | tail -1) MiB -> $O" | tee "$O/wall.txt";;
*) sed -n '2,13p' "$0";;
esac
