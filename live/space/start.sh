#!/usr/bin/env bash
# Space entrypoint: weights of the shipped run from the read-only bucket mount (/bucket), Apertus base from the Hub
# (gated: HF_TOKEN secret), then train.py --serve with exactly the --predict model flags of hf/codegott/launch_pred.sh.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GALAXUS_OCR_CUDA=1 TEMPS=/app/temps.json
SP=$(python -c "import site; print(site.getsitepackages()[0])")   # onnxruntime-gpu 1.26 finds CUDA/cuDNN in torch's wheels
export LD_LIBRARY_PATH="$(ls -d "$SP"/nvidia/*/lib 2> /dev/null | tr '\n' ':')$SP/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())"
R=/bucket/work/runs/${LOAD_RUN:-pmb6}
ls -la "$R/pointer_ep0.pt" "$R/lora_ep0/adapter_model.safetensors" "$R/features_formatter.txt" /bucket/work/train_v2.npz
MODEL=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('swiss-ai/Apertus-v1.5-8B'))")
echo "base model at $MODEL"
cd /app/galaxus/src/galaxus
exec python train.py --serve 7860 --model "$MODEL" --load "$R" --tag ep0 --out /app/home/out \
  --bf16 --head pointer --mask --orient_cues /bucket/work/train_v2.npz --orient_live v2 --orient_v2_repo /app/Orient-Anything-V2
