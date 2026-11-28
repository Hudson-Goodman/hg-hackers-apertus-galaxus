FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive \
    HOME=/app/home HF_HOME=/app/home/hf HF_HUB_ENABLE_HF_TRANSFER=1
RUN apt-get update -qq && apt-get install -y -qq git libgl1 libglib2.0-0 > /dev/null && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-gpu.txt ./
# same environment as the HF prediction jobs (hf/pod_predict.sh): image torch, the pinned requirements, GPU OCR
RUN sed -i -E 's/^(torch|torchvision)==/# image torch: \1==/' requirements.txt \
 && pip install -q -r requirements-gpu.txt \
 && (pip uninstall -y -q torchaudio onnxruntime onnxruntime-gpu || true) \
 && pip install -q onnxruntime-gpu==1.26.0 "pandas==3.1.1" "pyarrow==26.0.1" "accelerate==1.16.0" einops \
      "fastapi>=0.115" "uvicorn>=0.30" "python-multipart>=0.0.9"
RUN git clone -q https://github.com/SpatialVision/Orient-Anything-V2 /app/Orient-Anything-V2 \
 && git -C /app/Orient-Anything-V2 checkout -q 73b11c9dc83e84daeb563d0c766831f2c66b0a18 \
 && touch /app/Orient-Anything-V2/utils/__init__.py /app/Orient-Anything-V2/vggt/__init__.py
COPY . /app
RUN mkdir -p /app/home && chown -R 1000:1000 /app && chmod -R a+rwX /app
USER 1000
EXPOSE 7860
CMD ["bash", "/app/start.sh"]
