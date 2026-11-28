#!/usr/bin/env bash
# Runs INSIDE a Hugging Face Job (L40S). Launch from any machine with a token that can bill jobs:
#
#   hf jobs run --flavor l40sx1 --timeout 8h [--namespace <org>] \
#     --secrets HF_TOKEN --secrets GH_TOKEN --secrets KAGGLE_API_TOKEN \
#     -e OUT_REPO=<user-or-org>/galaxus-runs -e RUN=pm2fo -e REF=integration -e TRAIN_ARGS='...' \
#     pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel \
#     bash -c 'curl -fsSL -H "Authorization: token $GH_TOKEN" \
#       https://raw.githubusercontent.com/Hudson-Goodman/apertus-hack-hg/$REF/hf/train_job.sh | bash'
#
# Data: downloaded from Kaggle inside the job (never re-uploaded). Outputs: the run dir (LoRA, pointer, logs, restart
# checkpoints lora_s<step>) is synced every 10 min to the PRIVATE HF repo OUT_REPO under runs/$RUN.
# Optional: CUES_REPO_FILE=<path in OUT_REPO> of a train orient-cue npz to pass as --orient_cues.
set -euo pipefail
: "${OUT_REPO:?}" "${RUN:?}" "${HF_TOKEN:?}" "${GH_TOKEN:?}" "${KAGGLE_API_TOKEN:?}"
REF="${REF:-jevify}"; W=/work; mkdir -p $W && cd $W
export HF_HOME=$W/hf HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
pip install -q "git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4" \
  peft==0.22.0 bitsandbytes==0.50.2 accelerate==1.16.0 safetensors==0.8.0 "huggingface_hub==1.33.0" \
  pandas==3.1.1 pyarrow==26.0.1 scikit-learn==1.9.1 pillow==13.0.0 kaggle py7zr==1.1.4 \
  lingua-language-detector==2.2.0 einops
git clone -q --depth 1 -b "$REF" "https://x-access-token:$GH_TOKEN@github.com/Hudson-Goodman/apertus-hack-hg.git" repo
hf repo create "$OUT_REPO" --private --exist-ok >/dev/null 2>&1 || true
# data from Kaggle (competition files only; final_encrypted.bin skipped)
mkdir -p data/raw && cd data/raw
kaggle competitions download -c hackapertus-galaxus -q && unzip -q -o '*.zip' -x 'final_encrypted.bin' && rm -f ./*.zip
cd $W; export GALAXUS_DATA_DIR=$W/data/raw GALAXUS_WORK_DIR=$W/work; mkdir -p work
(cd repo && python -m src.splits)
CUES=""; if [ -n "${CUES_REPO_FILE:-}" ]; then CUES="--orient_cues $(hf download "$OUT_REPO" "$CUES_REPO_FILE" --local-dir $W/cues)"; fi
OUTD=$W/runs/$RUN; mkdir -p $OUTD
( while sleep 600; do hf upload "$OUT_REPO" $OUTD "runs/$RUN" --private --quiet >/dev/null 2>&1 || true; done ) & SYNC=$!
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee $OUTD/gpu.txt
cd repo/galaxus/src/galaxus
python train.py --root $GALAXUS_DATA_DIR/ --splits $GALAXUS_WORK_DIR/splits.json --out $OUTD $CUES ${TRAIN_ARGS:-} 2>&1 \
  | grep --line-buffered -v "it/s\]" | tee $OUTD/stdout.txt || echo "TRAIN FAILED" | tee -a $OUTD/stdout.txt
kill $SYNC || true; hf upload "$OUT_REPO" $OUTD "runs/$RUN" --private
echo "job done -> https://huggingface.co/$OUT_REPO/tree/main/runs/$RUN"
