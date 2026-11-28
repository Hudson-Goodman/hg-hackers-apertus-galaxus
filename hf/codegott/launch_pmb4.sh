#!/usr/bin/env bash
# codegott: wait for features_train.parquet, push it + code to the private bucket, launch the HF L40S job (detached).
set -euo pipefail
export HF_TOKEN=$(tr -d "[:space:]" < ~/galaxus/.hf_job_token) KAGGLE_API_TOKEN=$(tr -d "[:space:]" < ~/.kaggle/access_token)
HF=~/galaxus/.venv-fork/bin/hf; B=Ogno/galaxus-work; F=~/galaxus/work-integ/features_train.parquet
until [ -f $F ]; do sleep 30; done; s0=-1; while [ "$(stat -c %s $F)" != "$s0" ]; do s0=$(stat -c %s $F); sleep 15; done
ls -la $F; cp $F ~/galaxus/bucket-inputs/
$HF buckets sync ~/galaxus/bucket-inputs hf://buckets/$B/inputs 2>&1 | tail -1
$HF buckets sync ~/galaxus/bucket-code hf://buckets/$B/code 2>&1 | tail -1
$HF buckets ls $B/inputs
W=/galaxus/work
MODEL="--bf16 --head pointer --mask --features_parquet $W/features_train.parquet --orient_cues $W/train_v2.npz"
$HF jobs run --detach --flavor l40sx1 --timeout 6h --namespace Ogno --secrets HF_TOKEN --secrets KAGGLE_API_TOKEN \
  -e PIP_BREAK_SYSTEM_PACKAGES=1 -e PIP_ROOT_USER_ACTION=ignore -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e BUCKET=$B -e RUN=pmb4 -e POD_ROOT=/galaxus -e CHECK_AT=400 -e CHECK_N=200 \
  -e "TRAIN_ARGS=$MODEL --mirror_aug --head_lr 2e-4 --epochs 1 --ntrain 9505 --save_every 400 --bs 4" \
  -e "CHECK_ARGS=${MODEL#--bf16 }" \
  pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel \
  bash -c 'pip install -q huggingface-hub==1.33.0 && hf buckets cp hf://buckets/$BUCKET/code/hf/pod_train.sh /tmp/p.sh && bash /tmp/p.sh'
