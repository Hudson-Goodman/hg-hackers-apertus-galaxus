#!/usr/bin/env bash
# codegott: wait until pmb6 (job 6b0a6c6454072e8b716c5640) leaves RUNNING, then launch the zero-shot baseline job.
set -euo pipefail
export HF_TOKEN=$(tr -d "[:space:]" < ~/galaxus/.hf_job_token) KAGGLE_API_TOKEN=$(tr -d "[:space:]" < ~/.kaggle/access_token)
HF=~/galaxus/.venv-fork/bin/hf; B=Ogno/galaxus-work; RUN=${1:-zs1}
while $HF jobs ps -a --namespace Ogno 2>/dev/null | grep "^6b0a6c64" | grep -q -E "RUNNING|QUEUED|STARTING|SCHEDULING"; do sleep 60; done
$HF jobs ps -a --namespace Ogno 2>/dev/null | grep -q "^6b0a6c64" || { echo "pmb6 not listed - not launching"; exit 1; }
$HF jobs run --detach --flavor l40sx1 --timeout 2h --namespace Ogno --secrets HF_TOKEN --secrets KAGGLE_API_TOKEN \
  -e PIP_BREAK_SYSTEM_PACKAGES=1 -e PIP_ROOT_USER_ACTION=ignore -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e BUCKET=$B -e RUN=$RUN -e LOAD_RUN=${2:-pmb5} -e POD_ROOT=/galaxus \
  pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel \
  bash -c "pip install -q huggingface-hub==1.33.0 && hf buckets cp hf://buckets/\$BUCKET/code/hf/pod_zeroshot.sh /tmp/p.sh && bash /tmp/p.sh"
echo "launched $RUN at $(date)"
