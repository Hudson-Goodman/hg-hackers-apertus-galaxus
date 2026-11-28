# Technical Report — Visual-Jev Apertus v1.5 for Product Image Classification

- **Challenge partner:** Digitec Galaxus
- **Challenge:** Hack Apertus x Galaxus — Product Image Classification
- **Event:** On-site Zurich (27–28 November 2026)
- **Team:** HG Hackers — Francesco Bosia, Marc Loewer, Marko Hollm
- **Demo:** video link to follow (added to the repository README)

---

## 1. Summary

We convert **Apertus v1.5 8B** (`swiss-ai/Apertus-v1.5-8B`) from a slow autoregressive text generator (`0.94 img/s`, `0.398` mean macro F1 zero-shot) into a **single-forward-pass, multi-head Visual-Jev decision engine** augmented with fast, open-weights CV, OCR, language-detection, and 3D orientation cues. Instead of decoding 30–120 JSON tokens per image, Apertus scores all 41 classes across the six Galaxus dimensions in **one prefill pass** with a custom 4D block-isolated attention mask and an FP32 bilinear pointer readout (`lm_head` completely bypassed). On our 2,371-image product-grouped validation split (10,761 scored human cells), our shipped L40S model (`pmb6`) reaches **`0.853` mean macro F1** (**`0.923` weighted F1**) — a **`+0.434`** paired-bootstrap gain over stock Apertus (`95% CI [+0.374, +0.469]`), **surpassing the finetuned Qwen 3.5 9B baseline on `background` (`0.933` vs. `0.911`)** — while running at **`4.53 img/s`** (`24.1 GiB` VRAM, **`~$11–12 / 100,000 images`** end-to-end on one L40S, **`5.84 img/s`** on one A100 80 GB). Blending with our independent Track 1 decision-token model reaches **`0.859` macro / `0.925` weighted F1** on the same split. Our selected final Kaggle submission is `pmb6` alone: **`0.84919` Public Dev LB**, within `0.004` of its Fold-0 estimate. Beyond classification, temperature-calibrated entropy (`ECE 0.002–0.028`) drives both a live `475 ms` HTTP inference endpoint and a fully automated out-of-fold audit that surfaced **70 high-precision suspected label errors** in `train.csv`.

---

## 2. Architecture

Stock VLMs waste most inference compute autoregressively formatting JSON strings and struggle on two structural weaknesses of discrete early-fusion visual tokens (Emu3.5): fine packaging text and 3D object orientation. Our architecture solves both while keeping Apertus v1.5 8B as the sole multimodal classifier:

```text
  Product Image (PNG/JPG) + Catalog Metadata (title, brand, type, category; 15% train dropout)
       │
       ├──► [1] opaque_rgb_on_white() ──► CV Image Facts (~16 ms: W/H, border white %, RGB std,
       │                                  edge contact, EU energy-bar score, fg object count)
       │                             ──► GPU RapidOCR ONNX (20.9 img/s) + Filtered Lingua (0.18 ms)
       │                                  (nutrition/cert/spec flags + confidence-gated language hint)
       │
       ├──► [2] Orient Anything V2 ────► 58-dim zero-shot 3D cue (24 azimuth + 12 polar + 12 rot bins,
       │        (518 px, batched)         sin/cos, peak, entropy, 180°/90° symmetry, confidence)
       │
       └──► [3] Apertus v1.5 8B (bf16 LLM + LoRA; Emu3.5 vision tokenizer STRICTLY float32)
                Input: [Image tokens | Catalog + CV + OCR prompt | 6 Masked Option Blocks + Answer:]
                4D Attention Mask: options mutually blind & share position IDs; blocks mutually blind
                       │  (1 prefill pass; 131k-row lm_head bypassed)
                       ▼
                FP32 Bilinear Pointer Readout (gated 58-d Orient V2 fusion on `perspective` only)
                       │
                       ▼
                6 Calibrated Distributions (41 logits) + Normalized Entropy H_norm (QA / Audit)
```

### Key Design Innovations
1. **Single-Pass Visual-Jev Masked Pointer Readout (`galaxus/src/galaxus/train.py`, `prompts.py`):** One forward pass processes the image, enriched context, and six multiple-choice question blocks ending in `Answer:`. A custom 4D additive attention mask and reset `position_ids` (`--mask`) keep sibling options mutually blind at identical positions and isolate the six dimension blocks from each other. Numerical invariance self-tests (`--selftest`) confirm **4.5% max relative hidden-state error** vs. running each block alone and **2.3%** under reversed option order (vs. **79%** unmasked). The FP32 pointer head scores each option `k` via `Wq·LN(h_decision + e_dim [+ gate_o·g_o(o)]) · Wk·LN(h_option_k) / sqrt(H) + b_k`, skipping the 131k-vocab `lm_head` completely.
2. **FP32 Vision-Tokenizer Protection:** Our initial architecture benchmark (`src/benchmark_apertus.py`) revealed that casting Apertus v1.5's Emu3.5 discrete vision tokenizer to `bf16` silently corrupts **7.5–9.6%** of visual tokens (and TF32 drifts ~1%). Both tracks explicitly keep `vision_tokenizer` in `float32` and assert it at startup while running the LLM backbone in `bf16`.
3. **High-Leverage Auxiliary Signals ("Crutches"):**
   * **Deterministic CV & Phase D OCR/Lingua (`src/features.py`):** Composites transparent PNGs onto pure white (matching Galaxus's labeling app), extracts border brightness/white-fraction/spread (`white` vs. `color` vs. `scene_lifestyle`), 4-edge contact (`detail_closeup`), `energy_bar_score` (AUC **0.987** for `energy_label`), and foreground object count (AUC **0.793**). RapidOCR runs on GPU (`GALAXUS_OCR_CUDA=1`, **20.9 img/s** at 6 workers), feeding expanded multilingual nutrition rules (recall `0.720 → 0.827` at `0.959` precision) and a guideline-filtered **Lingua** language hint (stripping brand, digits, and neutral technical terms; `0.18 ms/img`, standalone `0.608` F1 on `text_language`). Offline 5-fold probing jumped overall F1 from `0.559 → 0.627` (**`+0.220` on `text_language`**, **`+0.099` on `text_classification`**, **`+0.047` on `subject`**).
   * **Orient Anything V2 Perspective Lane (`galaxus/src/galaxus/orient_cue.py`):** Zero-shot 58-dim azimuth/polar/rotation distribution standardized on `train` (mean/std persisted inside checkpoints) and fused via a learned gate into the `perspective` decision state. Alone + category/type reached `0.688` macro F1 in 5-fold probing (vs. `0.575` for pure Apertus `r1`), lifting our `perspective` score by **`+0.191`** (`0.575 → 0.766`).
4. **Dual-Track Interoperability & Production Serving:** Our repository unites two complementary architectures — **Track 1 (`src/`)**: 6 decision query tokens, cached fp32 Emu3.5 codes, optional 17 DINOv2 spatial tokens, `logit_adjusted` loss; and **Track 2 (`galaxus/`)**: masked pointer head + Orient V2 lane — sharing `splits.json`, `features_*.parquet`, and sorted `save_logits` `.npz` files for one-command blending (`src/ensemble.py`). Track 2 also ships a live HTTP `/predict` endpoint (`train.py --serve`, `serve.py`, `explain.py`) returning calibrated probabilities and entropy uncertainty flags at **475 ms median server latency** with **100% agreement** against batch predictions.

### Target architecture (mandatory)

Our solution is deployable across **all three target architectures — (a) On-premise, (b) Air-gapped, and (c) Sovereign Swiss cloud** — without modification:

* **Zero proprietary APIs or outbound network calls at runtime:** Every runtime component is open-weights and loaded strictly from local disk (`HF_HUB_OFFLINE=1`): Apertus v1.5 8B (Apache-2.0), RapidOCR ONNX (Apache-2.0), Lingua (Apache-2.0, embedded n-gram models), and Orient Anything V2 (CC-BY-4.0).
* **Build-time vs. runtime separation:** At build/provisioning time, Python dependencies (`requirements-gpu.txt`), Apertus base weights, our LoRA+pointer adapter, RapidOCR ONNX weights, and Orient Anything V2 weights (~21 GB total) are fetched into a container image or local artifact store. At runtime, the service runs completely offline inside a single 48 GB L40S or 80 GB A100/H100 node (`24.1 GiB` peak VRAM for model + Orient V2; `37.1 GiB` concurrent with 4 GPU-OCR workers).

---

## 3. Use of Apertus

* **Model:** `swiss-ai/Apertus-v1.5-8B` (loaded via `AutoModelForMultimodalLM` from the pinned `swiss-ai/transformers` fork `3797303dda74844e3d1f8977ff5518bb91f818b4`).
* **Role:** Core multimodal classifier performing all six classification decisions jointly (fine-tuned via LoRA + pointer/decision heads; also evaluated zero-shot as our baseline).
* **Fine-tuning & serving recipe:**
  * **Weights & precision:** `bfloat16` decoder + LoRA (`r=16, alpha=32` in `pmb4–6`; `r=32, alpha=64` in Track 1 and our PR #8 A100/H100 recipe, dropout `0.05`, targeting `q/k/v/o/up/down` in `language_model.layers.*`); `float32` Emu3.5 vision tokenizer (runtime-asserted); `float32` Pointer head (`hproj=512`). At inference (`--eval_only`/`--predict`/`--serve`), LoRA adapters are fused in-place via `merge_and_unload()`.
  * **Training regularization & augmentation:** Repeat-factor sqrt sampling (shuffled per epoch to eliminate rare-class front-loading), 15% catalog metadata dropout (keeping image-derived CV/OCR lines so missing catalog metadata degrades gracefully), horizontal mirror augmentation (`--mirror_aug`) swapping the six left/right `perspective` labels, mirroring left/right CV edge stats and the 58-d Orient V2 azimuth/rotation distribution mathematically, and masking `text_*` targets when text is present. Loss is normalized per fixed 6 dimensions (`--loss_norm fixed`) and computed strictly on scored human cells.
  * **Serving stack:** PyTorch 2.11+cu128 (or 2.15+cu132), `peft==0.22.0`, `accelerate==1.16.0`, `onnxruntime-gpu` (`CUDAExecutionProvider`), batched `--bs 4 --orient_batch --sort_len` (length/aspect-sorted batching) or live HTTP server (`galaxus/src/galaxus/serve.py`).

---

## 4. Data

* **Source & scope:** Provided solely by the Digitec Galaxus Kaggle competition (`train.csv`: 11,876 images / 7,260 products; `dev.csv`: 5,261 images / 3,371 products; `final_encrypted.bin`: 5,292 images decrypted after 13:00 CET for inference only). No external product catalogs, shop lookups, reverse image searches, or dev pseudo-labels were used.
* **Leakage & label discipline:** All local validation uses deterministic 5-fold **product-grouped** splits stratified by rarest human class (`src/splits.py`, seed 42, zero product overlap; Fold 0 = 2,371 images / 1,444 products / 10,761 scored human cells). Model prelabels (`*_source == "model"`) and non-relevant cells (`*_relevant != "true"`) are strictly masked out of training loss and evaluation. Neither `dev` nor `final` images were inspected or hand-labeled.
* **Privacy & repository hygiene:** Competition images, CSVs, labels, and the final passphrase are kept strictly outside the public repository and published weights (enforced by `.gitignore` and automated hygiene tests). Product images contain occasional models/pets (`individuals` dimension) provided under the Hack Apertus competition terms; no personal data is extracted, stored, or redistributed.

---

## 5. Limitations

1. **Resolution bottleneck in `pmb4–6`:** Training `pmb4–6` used `thumbnail((256, 256))`, which caps the longest side and drops ≥30% of visual tokens on 61.5% of non-square images (mean 162.8 vs. 255.6 area-preserving tokens). This most affects fine-detail classes (`detail_closeup ↔ full_product`, `certification_seal` `0.522`, `accessories` `0.675`, `multiview` `0.659`). We implemented `--px 384 --area_resize`, `--orient_mlp`, `--orient_gate_init 0.2`, `--weight_decay`, `--label_smoothing`, `--sched cosine`, `--eval_every`, `--full_train`, and gated perspective Flip-TTA in PR #8 (`6af0d64`) and smoke-tested on A100. These upgrades are not part of the final submission, which still uses `pmb6` (256 px), so their effect on the leaderboard is untested.
2. **Epoch-3 overfitting in `pmb6`:** Without weight decay or label smoothing, `pmb6` training loss dropped to `0.018` (`T = 1.60–1.86`), causing slight regressions vs. `pmb5` on `text_classification` (`0.811 → 0.799`) and `text_language` (`0.820 → 0.815`) even as `perspective` improved (`0.744 → 0.766`).
3. **Spatial OCR layout ("Muesli-Box problem"):** RapidOCR text is injected as a flat snippet without 2D bounding-box / on-vs-off-product tags, leaving some ambiguity between text printed on packaging (`none`) and small digital corner badges (`certification_seal` / `other`).
4. **Perspective ceiling & front-face conventions:** `perspective` (`0.766` vs. Qwen `0.859`) remains the largest error source (`291 / 766` Fold-0 errors), partly because `pmb4–6` used a linear Orient map whose gate only reached `0.088`, and partly because symmetric products have ambiguous front-face conventions.
5. **Untested ablations:** Mid-layer truncation, the 20-dim late-fusion `--feat` arm, fused CUDA `xIELU` kernels, and full 5-fold out-of-fold ensembles were not completed within the 24-hour window.

---

## 6. Reproducibility

* **Pinned dependencies:** [requirements.txt](requirements.txt) and [requirements-gpu.txt](requirements-gpu.txt) pin all packages, including `transformers @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4`, `peft==0.22.0`, `accelerate==1.16.0`, `rapidocr-onnxruntime==1.4.4`, `lingua-language-detector==2.2.0`, `einops`, and `Orient-Anything-V2` pinned at commit `73b11c9dc83e84daeb563d0c766831f2c66b0a18`.
* **Seeds & splits:** `src/splits.py` (seed 42) deterministically builds `splits.json`; `pmb4`/`pmb5`/`pmb6` used seeds `0`/`1`/`2`.
* **Environment variables:**
  ```bash
  export LLM_NAME="swiss-ai/Apertus-v1.5-8B"
  export LLM_BASE_URL="http://localhost:8000"   # local weights or galaxus/src/galaxus/serve.py
  export LLM_API_KEY=""                         # empty for local/air-gapped weights
  export GALAXUS_DATA_DIR=/path/to/data GALAXUS_WORK_DIR=/path/to/work GALAXUS_OCR_CUDA=1
  ```
* **End-to-end commands (setup, train, evaluate, predict, serve):**
  ```bash
  # 1. Deterministic split + GPU CV/OCR/Lingua features + Orient Anything V2 cues
  python -m src.splits
  python -m src.features --parts train dev --workers 6
  python galaxus/src/galaxus/orient_cue.py --csv $GALAXUS_DATA_DIR/train.csv \
    --root $GALAXUS_DATA_DIR/ --model v2 --v2_repo $ORIENT_V2_REPO --out $GALAXUS_WORK_DIR/train_v2.npz

  # 2. Train Track 2 (bf16 L40S/A100/H100; see hf/runpod_beefy.sh for turnkey multi-GPU setup)
  cd galaxus/src/galaxus
  python train.py --bf16 --head pointer --mask --mirror_aug --bs 4 --ga 8 --epochs 1 --ntrain 9505 \
    --root $GALAXUS_DATA_DIR/ --splits $GALAXUS_WORK_DIR/splits.json \
    --features_parquet $GALAXUS_WORK_DIR/features_train.parquet \
    --orient_cues $GALAXUS_WORK_DIR/train_v2.npz --out $GALAXUS_WORK_DIR/runs/pmb4

  # 3. Predict dev/final (merged bf16, batched live Orient V2, aspect/length sorted) & validate
  python train.py --bf16 --head pointer --mask --load $RUN_DIR --tag ep0 --bs 4 --orient_batch --sort_len \
    --features_parquet $GALAXUS_WORK_DIR/features_dev.parquet --orient_cues $GALAXUS_WORK_DIR/train_v2.npz \
    --orient_live v2 --orient_v2_repo $ORIENT_V2_REPO --predict $GALAXUS_DATA_DIR/dev.csv \
    --images $GALAXUS_DATA_DIR/dev_images --pred_out $OUT/dev_pred.csv --out $OUT
  # final: same command with --features_parquet .../features_final.parquet --predict <final>/final.csv \
  #   --images <final>/final_images --pred_out $OUT/final_pred.csv (inference only)
  python kaggle/make_submission.py --data $GALAXUS_DATA_DIR --out $OUT/submission.csv $OUT/dev_pred.csv $OUT/final_pred.csv
  python kaggle/validate_submission.py $OUT/submission.csv $GALAXUS_DATA_DIR
  ```
* **Automated tests:** `pytest tests/test_pipeline.py` covers 80 unit tests across image compositing, split leakage, masking, mirroring, model forward/backward/reload parity, calibration, ensembling, and repo data hygiene (plus 44 CPU checks verifying PR #8).

---

## 7. Galaxus challenge: results and resources

* **Kaggle:** Team **HG Hackers**. **Selected final submission: Track 2 `pmb6` (inference on 1× L40S, HF Jobs), Public Dev LB = `0.84919`** (submission `59053528`; we take the private score on `final` from Kaggle). Our product-grouped Fold 0 estimate for the same model was `0.853` (`-0.004` vs. LB), so our validation tracks the leaderboard. Earlier Track 1 baseline `r1` (no OCR/Orient): **`0.78057`** (uncalibrated) vs. `0.77234` (calibrated).

### Per-Dimension Validation Progression (Shared Product-Grouped Fold 0: 2,371 Images, 10,761 Scored Cells)

| Model / Stage | Subject | Bg | Persp | Indiv | Text Cls | Text Lang | **Mean Macro F1** | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock Apertus 1.5 8B zero-shot (401 imgs) | .300 | .580 | .104 | .761 | .406 | .237 | **.398** | — |
| Track 1 `r1` (256 px, 1 ep, no OCR/Orient) | .777 | .935 | .575 | .981 | .754 | .651 | **.779** | .902 |
| Track 2 `pmb4` (+Pointer+Mask+CV/OCR+Orient+Mirror, ep 1) | .808 | .922 | .650 | .978 | .787 | .812 | **.826** | .904 |
| Track 2 `pmb5` (ep 2) | .826 | .929 | .744 | .983 | .811 | .820 | **.852** | .920 |
| Track 2 `pmb6` (ep 3, shipped L40S baseline) | .826 | **.933** | .766 | .978 | .799 | .815 | **.853** | .923 |
| Cross-track blend (`0.4 pmb5 + 0.4 pmb6 + 0.2 r1`) | .834 | **.935** | .765 | .980 | .813 | .827 | **.859** | **.925** |
| *Reference: Qwen 3.5 9B (organizer split, holdout / dev)* | *.875* | *.911* | *.859* | *.989* | *.842* | *.916* | *.899 / .917* | — |

*Paired comparison on the exact same 401 holdout images (`pmb6` `0.832` vs. stock zero-shot `0.398`): **`+0.434` mean macro F1 (`95% CI [+0.374, +0.469]`, 1,000× bootstrap)**.*

### What Mattered — and What Did Not
* **Biggest wins:**
  1. **Jevification (single-pass masked pointer readout):** `+0.434` F1 over stock Apertus at **4.8× higher speed** (`0.94 → 4.53 img/s`).
  2. **CV + GPU RapidOCR + filtered Lingua features:** offline probe `+0.068` overall / `+0.220` `text_language` / `+0.099` `text_classification`; drove Apertus `text_language` from `0.651 → 0.820` (`+0.169`) and `text_classification` from `0.754 → 0.811` (`+0.057`).
  3. **Orient Anything V2 + mirror augmentation:** lifted `perspective` from `0.575 → 0.766` (`+0.191`).
  4. **FP32 Emu3.5 vision tokenizer guard:** avoided 7.5–9.6% visual-code corruption observed in `bf16`.
  5. **Temperature-calibrated entropy (`evidence.py`):** 2-fold CV per-question `T` cut ECE from `0.055 → 0.010` (`subject`), `0.071 → 0.028` (`perspective`), and `0.058 → 0.019` (`text_language`); accuracy drops monotonically from `95–100%` (`H_norm < 0.1`) to `8–58%` (`H_norm ≥ 0.5`), enabling reliable automated QA routing.
  6. **GPU OCR + batched Orient + length sorting:** raised OCR from `3.2 → 20.9 img/s` (6.5×) and model inference to `4.53 img/s` (L40S) / `5.84 img/s` (A100) with 98.5–100% label agreement.
  7. **Cross-architecture ensembling:** blending Track 2 (`pmb5+pmb6`) with even our early text-blind Track 1 `r1` added **`+0.006`** macro F1 (`0.853 → 0.859`).
* **What did NOT work (quantified negative results):**
  * **FP8 (`e4m3`) decoder quantization (`fp8.py`):** slower than `bf16` on L40S (`2.85` vs. `4.53 img/s`) and dropped Fold 0 from `0.852 → 0.847` (`perspective -0.016`) — rejected.
  * **In-sample per-class logit-offset calibration (`src/calibrate.py`):** overfit 2,371 Fold-0 rows (`+0.017` optimistic in-sample vs. **`-0.009` honest 2-fold cross-fit**, confirmed by **`-0.0082` drop on Kaggle Public LB**, `0.78057 → 0.77234`) — disabled; raw logits submitted.
  * **Flip-TTA on non-mirror-trained model (`r1`):** consumed 35% of `predict-dev` wall time for `±0.000` F1 — gated behind `--mirror_aug` + entropy/relevance gates in PR #8.
  * **CPU OCR resize / box-cap shortcuts (`src/ocr_bench.py`):** `640–960 px` gave only `1.05–1.16×` CPU speedup while losing `-0.02` language F1; top-25 box cap lost `-0.107` nutrition F1 — solved cleanly via GPU OCR instead.
  * **`--no_gc` at `bs=4` on 80 GB A100:** OOM at `73 GiB` during 4D-mask backward; gradient checkpointing fits in `21.7 GiB` (`0.58 s/img`).

### Models Used

| Model | Version / Source | License | Role (Runtime vs. Dev) |
|---|---|---|---|
| **Apertus v1.5 8B** | `swiss-ai/Apertus-v1.5-8B` (+ our LoRA & Pointer head) | Apache-2.0 | **Runtime** core 6-dim classifier |
| **RapidOCR ONNX** | `rapidocr-onnxruntime==1.4.4` (`onnxruntime-gpu`) | Apache-2.0 | **Runtime** text extraction (20.9 img/s GPU) |
| **Lingua** | `lingua-language-detector==2.2.0` | Apache-2.0 | **Runtime** offline filtered language hint (0.18 ms/img) |
| **Orient Anything V2** | `Viglong/OriAnyV2_ckpt` (`SpatialVision/Orient-Anything-V2@73b11c9`) | CC-BY-4.0 | **Runtime** 58-d zero-shot 3D orientation cue |
| **DINOv2-base (with registers)** | `facebook/dinov2-with-registers-base` | Apache-2.0 | **Optional (Track 1)** 17-token visual prefix |

### Resources, Throughput & Cost per 100,000 Images/Day

| Pipeline / Hardware | Batch / Mode | Peak VRAM | Speed (img/s) | Time / 100k | Est. Cost / 100k |
|---|---|---:|---:|---:|---:|
| Stock Apertus 1.5 8B zero-shot (1× L40S, $1.80/h) | `bs=1`, ~29 gen tok | 17.7 GiB | 0.94 | 29.6 h | $53.19 |
| **Track 2 `pmb6` + live Orient V2 (1× L40S)** | `bs=4 --orient_batch --sort_len` | **24.1 GiB** | **4.53** | **6.13 h** | **$11.04** |
| **Concurrent GPU OCR (4w) + `pmb6` + Orient V2 (1× L40S)** | `bs=8` + 4 OCR workers | **37.1 GiB** | **4.12** (OCR 17.8) | **6.74 h** | **$12.14** |
| Track 2 `pmb6` full dev wall incl. load (1× L40S, pre-batch) | `bs=4`, 5,261 imgs | 24.1 GiB | 3.39 | 8.19 h | $14.75 |
| **Track 2 `pmb6` eval (1× A100-SXM4 80 GB, ~$1.90/h)** | `bs=4` | ~24 GiB | **5.84** | **4.76 h** | **~$9.04** |
| Track 1 `r1` decoder + tokenizer (1× L40S, 256 / 384 px) | `bs=1`, merged, no Orient | 18.8 GiB | 11.4 / 5.3 | 2.4 / 5.2 h | $4.39 / $9.37 |
| Live HTTP Endpoint (`serve.py`, 1× L40S Space) | single-image HTTP call | ~25 GiB | 475 ms median | 1.83 img/s (2-in-flight) | 100% batch parity |

*A single L40S processes Galaxus's entire 100,000 images/day production load end-to-end (CV + GPU OCR + Orient V2 + Apertus) in **6.7 hours** for **~$12.14/day** (well above the 2 img/s floor).*

### Commit and Published Weights
* **Repository commit:** [`f4b0741`](https://github.com/Hudson-Goodman/hg-hackers-apertus-galaxus/commit/f4b0741) on the public repository [Hudson-Goodman/hg-hackers-apertus-galaxus](https://github.com/Hudson-Goodman/hg-hackers-apertus-galaxus). This commit holds all the code; later commits add only this report and its PDF. It is a squashed, sanitized release of our team development repository (`integration` @ `66148b9`).
* **Published model weights (Hugging Face):** [Ogno/Jafpertus-SystemOne](https://huggingface.co/Ogno/Jafpertus-SystemOne), revision `afc8157de96ffa548f67c5de02d329e5b05deb81` (`pmb6` ep0: LoRA adapter `lora_ep0/`, pointer head `pointer_ep0.pt`, `features_formatter.txt`).

### Suspected Label Errors in `train.csv` (Bonus)
We flagged **70 suspected label errors** (`0.7%` of the 10,761 human-labelled, relevant cells of 2,371 product-grouped out-of-fold training images; **sent to the Galaxus hosts by Discord DM, never committed**) with a fully automated, deterministic consensus rule: a cell is listed only when temperature-calibrated predictions of our Track 2 model (pointer + mask + Orient, epochs 2 and 3 blended) disagree with the label with high confidence and low entropy, the prediction is stable across training checkpoints, and it is confirmed either by all three checkpoints at very high confidence (`37` rows), by the independently trained Track 1 decision-token model (`30` rows), or by preprocessing signals (`3` rows — border statistics, OCR, language detection). Preprocessing vetoes removed `5` otherwise qualifying cells that contradicted hard image evidence, and the list is ranked by a composite score of probability margin, entropy, and agreeing signals; no row was picked or edited by hand. To support the hosts' manual review, every row also carries a rule-based review flag: **42** are marked `likely_error`, and **28** are marked `verify_*` against specific guideline conventions our models are known to struggle with (`14` `detail_closeup` cut-off edge/part, `11` `perspective` front-face conventions, `2` single-model-family only, `1` multilingual area tie).

---

## License

Creative Commons Attribution 4.0 (CC-BY-4.0). All Hack Apertus projects are open-sourced.

## References

1. Swiss AI Initiative, *Apertus v1.5 8B* (`swiss-ai/Apertus-v1.5-8B`), Hugging Face, 2026.
2. Oumi, *How to Build a Decision Model Like Jev* (Visual-Jev single-pass classification & pointer readout), 2025.
3. SpatialVision, *Orient Anything V2* (`SpatialVision/Orient-Anything-V2`, `Viglong/OriAnyV2_ckpt`), 2025.
4. RapidAI, *RapidOCR ONNX Runtime* (`rapidocr-onnxruntime`), Apache-2.0.
5. P. M. Stahl, *Lingua Language Detector* (`lingua-language-detector`), Apache-2.0.
6. T. Darcet et al., *Vision Transformers Need Registers* (DINOv2 with registers), ICLR 2024.
