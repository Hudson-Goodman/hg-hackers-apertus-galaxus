#!/usr/bin/env bash
# Non-interactive training job on a Hugging Face L40S: src/hf_pod_setup.sh (bucket code + inputs, GPU pins), Kaggle data
# (downloaded in the job, never re-uploaded), then galaxus train.py with restart checkpoints. Launch (from a machine whose
# HF_TOKEN can bill jobs; KAGGLE_API_TOKEN = the Kaggle access token):
#
#   hf jobs run --flavor l40sx1 --timeout 5h --secrets HF_TOKEN --secrets KAGGLE_API_TOKEN \
#     -e BUCKET=Ogno/galaxus-work -e RUN=pmf1 -e TRAIN_ARGS='...' pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel \
#     bash -c 'pip install -q huggingface-hub==1.33.0 && hf buckets cp hf://buckets/$BUCKET/code/hf/pod_train.sh /tmp/p.sh && bash /tmp/p.sh'
#
# Health checks: the run dir is persisted to the bucket every 5 min (log.txt, stdout.txt). When the first restart
# checkpoint s$CHECK_AT exists, a second process evaluates it on CHECK_N fold-0 images (eval_check_s<step>.json) while
# training continues (NF4 needs ~9 GB, the L40S has 48 GB).
set -euo pipefail
: "${BUCKET:?}" "${RUN:?}" "${HF_TOKEN:?}" "${KAGGLE_API_TOKEN:?}"
export PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore   # the pytorch image's python is Debian-managed (PEP 668)
python3 --version; command -v python || ln -sf "$(command -v python3)" /usr/local/bin/python
command -v git > /dev/null || { apt-get update -qq && apt-get install -y -qq git tmux unzip libgl1 libglib2.0-0 > /dev/null; }   # git: transformers fork
export POD_ROOT="${POD_ROOT:-$HOME/galaxus}"; mkdir -p "$POD_ROOT/code" && hf buckets sync "hf://buckets/$BUCKET/code" "$POD_ROOT/code"
# keep the image's CUDA 12.8 torch 2.11 (tested on codegott; its torchaudio matches). torch 2.15 = CUDA 13.2 and the image's
# torchaudio then breaks `import transformers` (RuntimeError: different CUDA versions)
sed -i -E 's/^(torch|torchvision)==/# image torch: \1==/' "$POD_ROOT/code/requirements.txt"
bash "$POD_ROOT/code/src/hf_pod_setup.sh"
pip uninstall -y -q torchaudio || true   # unused; transformers imports it whenever installed (metadata check), and a mismatched one kills the import
python -c "import torch, transformers, peft, bitsandbytes; from transformers import AutoProcessor, AutoModelForMultimodalLM; print('imports ok: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
source "$POD_ROOT/env.sh"   # GALAXUS_DATA_DIR, GALAXUS_WORK_DIR, persist(); cd code
pip install -q "pandas==3.1.1" "pyarrow==26.0.1" "accelerate==1.16.0" 2>&1 | tail -2 || true   # the versions train.py ran with
# competition data (final_encrypted.bin skipped)
if [ ! -f "$GALAXUS_DATA_DIR/train.csv" ]; then
  (cd "$GALAXUS_DATA_DIR" && kaggle competitions download -c hackapertus-galaxus -q && unzip -q -o '*.zip' -x 'final_encrypted.bin' && rm -f ./*.zip)
fi
ls "$GALAXUS_DATA_DIR" | head; ls "$GALAXUS_WORK_DIR"
OUTD="$GALAXUS_WORK_DIR/runs/$RUN"; mkdir -p "$OUTD"
pip list 2>/dev/null | grep -i -E "^(torch|transformers|peft|bitsandbytes|pandas|accelerate) " | tee "$OUTD/versions.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$OUTD/gpu.txt"
( while sleep 300; do persist > /dev/null 2>&1 || true; done ) & SYNC=$!
cd galaxus/src/galaxus
# early health check: evaluate the first restart checkpoint on a fold-0 subset while training runs
CHECK_AT="${CHECK_AT:-400}"; CHECK_N="${CHECK_N:-200}"
python - "$GALAXUS_WORK_DIR/splits.json" "$GALAXUS_DATA_DIR/train.csv" "$CHECK_N" "$OUTD/splits_check.json" << 'PY'
import csv, json, random, sys
pf = json.load(open(sys.argv[1]))["product_fold"]
f0 = sorted({r["product_id"] for r in csv.DictReader(open(sys.argv[2])) if pf.get(r["product_id"]) == 0})
random.Random(0).shuffle(f0); keep = set(f0[: int(sys.argv[3]) * 6 // 10])   # ~1.6 images per product
json.dump({"product_fold": {p: (0 if p in keep else (f if f != 0 else 1)) for p, f in pf.items()}}, open(sys.argv[4], "w"))
print("check fold-0 products", len(keep))
PY
( while [ ! -f "$OUTD/pointer_s$CHECK_AT.pt" ]; do sleep 30; done; sleep 20
  python train.py --root "$GALAXUS_DATA_DIR/" --splits "$OUTD/splits_check.json" --load "$OUTD" --tag "s$CHECK_AT" --eval_only \
    --out "$OUTD/check_s$CHECK_AT" ${CHECK_ARGS:-} > "$OUTD/check_s$CHECK_AT.txt" 2>&1 || echo "CHECK FAILED" >> "$OUTD/check_s$CHECK_AT.txt"
  persist > /dev/null 2>&1 || true ) & CHECK=$!
S=$(date +%s)
python train.py --root "$GALAXUS_DATA_DIR/" --splits "$GALAXUS_WORK_DIR/splits.json" --out "$OUTD" ${TRAIN_ARGS:-} 2>&1 \
  | grep --line-buffered -v "it/s\]" | tee "$OUTD/stdout.txt" || echo "TRAIN FAILED" | tee -a "$OUTD/stdout.txt"
echo "train wall $(( $(date +%s) - S )) s" | tee -a "$OUTD/stdout.txt"
if [ -f "$OUTD/pointer_s$CHECK_AT.pt" ]; then wait $CHECK 2> /dev/null || true; else kill $CHECK 2> /dev/null || true; fi
kill $SYNC 2> /dev/null || true; persist
echo "job done -> hf://buckets/$BUCKET/work/runs/$RUN"
