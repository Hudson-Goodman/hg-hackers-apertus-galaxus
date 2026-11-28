---
title: Galaxus Live
sdk: docker
app_port: 7860
startup_duration_timeout: 1h
---

Private live endpoint of the Hack Apertus Galaxus model (Apertus 1.5 8B + LoRA + pointer head, run pmb6), with
GPU OCR and Orient Anything V2 computed per image. See `galaxus/src/galaxus/serve.py` for the API.
