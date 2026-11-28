#!/usr/bin/env bash
# codegott: launch a prediction HF job. usage: [PART=dev|final] [WAIT_FEATS=1 | LOCAL_FEATS=1 [OCR_WORKERS=4]] [EXTRA="--orient_batch --sort_len"] launch_pred.sh <RUN> <LOAD_RUN> <TAG> [DEV_N] [BS]
# PART=final needs PASSPHRASE exported in this shell (passed as a job secret, never as -e)
set -euo pipefail
export HF_TOKEN=$(tr -d "[:space:]" < ~/galaxus/.hf_job_token) KAGGLE_API_TOKEN=$(tr -d "[:space:]" < ~/.kaggle/access_token)
HF=~/galaxus/.venv-fork/bin/hf; B=Ogno/galaxus-work; W=/galaxus/work
$HF buckets cp ~/galaxus/bucket-code/hf/pod_predict.sh hf://buckets/$B/code/hf/pod_predict.sh 2>&1 | tail -1
MODEL="--bf16 --head pointer --mask --features_parquet $W/features_${PART:-dev}.parquet --orient_cues $W/train_v2.npz --bs ${5:-4} ${EXTRA:-}"
$HF jobs run --detach --flavor l40sx1 --timeout 2h --namespace Ogno --secrets HF_TOKEN --secrets KAGGLE_API_TOKEN $( [ "${PART:-dev}" = final ] && echo --secrets PASSPHRASE ) \
  -e PIP_BREAK_SYSTEM_PACKAGES=1 -e PIP_ROOT_USER_ACTION=ignore -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e BUCKET=$B -e RUN=$1 -e LOAD_RUN=$2 -e TAG=$3 -e DEV_N=${4:-} -e PART=${PART:-dev} -e WAIT_FEATS=${WAIT_FEATS:-0} -e LOCAL_FEATS=${LOCAL_FEATS:-0} -e OCR_WORKERS=${OCR_WORKERS:-4} -e POD_ROOT=/galaxus \
  -e "PREDICT_ARGS=$MODEL" \
  pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel \
  bash -c "pip install -q huggingface-hub==1.33.0 && hf buckets cp hf://buckets/\$BUCKET/code/hf/pod_predict.sh /tmp/p.sh && bash /tmp/p.sh"
