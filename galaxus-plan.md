# Galaxus plan: Jev-style Apertus classifier (draft for approval)

Status: DRAFT, written 27 Nov 2026. Sources: `galaxus-repo-facts.md`, `galaxus-pitch-notes.md`, `jev-research.md`, `galaxus-prior-work.md`.
Items marked **[my call]** are my proposals, not agreed. Items marked **[assumption]** need checking.

## 1. Intent
Enter the Galaxus challenge with an open, fast, on-prem classifier that returns all six dimensions (41 classes) in one Apertus forward pass, with calibrated per-dimension probabilities. Apertus stays the core classifier; open-weights helpers (OCR, language-ID, optionally SigLIP2) feed it. A plain LoRA/JSON finetune of Apertus runs in parallel as the fallback.

Why: the score is 30% performance (judged in groups against Qwen 3.5 9B 0.917), 20% innovation, 20% speed and cost, 15% insights, 15% code. Beating Qwen on raw score is not required; matching its group while being clearly faster, cheaper and well documented is.

## 2. Goals / non-goals / anti-goals
Goals
- Land in the Qwen-3.5-9B performance group on the 5,292 final images.
- At least 2 images/s (hard floor), aiming for several times that; report images/s, VRAM and cost per 100k images measured on one named GPU.
- Documented ablations (what mattered, what did not) for the insights section.
- Clean, reproducible repo, weights or commit published by 14:30 Saturday.
- Bonus: strong perspective scores; suspected label-error CSV.

Non-goals
- Using the 70B (adds little on images, costs more).
- Beating Qwen by a margin; research-grade novelty.

Anti-goals (failure even if it technically works)
- A pipeline where Apertus is a thin wrapper (the organisers are lax, but it must be "there in some form").
- Anything touching the final images before 13:00 Saturday, hand-labelling dev/final, Galaxus shop lookups, closed models at runtime.
- Images, csv, labels or the passphrase in the repo.

## 3. Constraints
- Team: 3 people. Hardware: `codegott` (WSL2, RTX 4080 Laptop 12 GB, 27 GB RAM, 24 cores, Python 3.14 so use a venv with 3.11/3.12). **Disk: Windows `C:` has only 49 GB free of 952 GB (95% full); WSL's reported 589 GB free is a virtual disk, so assume about 49 GB real [assumption: virtual disk file sits on C:, not verified].** Budget: data about 5.3 GB + one Apertus 8B copy about 16 GB + cached features. No fallback-B weights or training runs on the laptop; one HF cache location only. Cloud: about $10 per member + $20 per team of HF credit (about 27 L40S-hours at $1.80/h); Kaggle 30 GPU-h/week/account.
- Apertus 1.5 images are discrete Emu3.5 tokens (about 1,024 tokens at 512²). Proven path: `transformers` v5.24.x only. Keera/vLLM image support unverified. HF repos gated (accept license).
- Organisers: helpers and OCR fine, Apertus must be in the loop (per the team, to be confirmed on Discord in one line).
- Kaggle data and `labeling_guideline.md` not yet seen.

## 4. Approaches considered
- **A (chosen): Apertus-core, Jev-style heads, helpers feed it.** OCR text + GlotLID language + product context go in the prompt; one prefill pass; pooled mid-layer states (12-18); small linear/MLP heads per dimension; per-dimension temperature scaling.
- **B (fallback, runs in parallel): LoRA finetune of Apertus 8B with JSON output** (Qwen recipe ported: rank 32, 512px, loss on human labels, rare-class repeats, mirror aug).
- **C (rejected as the core): helper-heavy cascade** (SigLIP2 for most dimensions, Apertus only for subject). Fast but invites the "is Apertus classifying?" question. SigLIP2 stays as an ablation arm.

## 5. Design of the chosen pipeline (A)
1. Preprocess: composite transparent PNGs on white; resize to about 512 px (aspect kept).
2. Helpers (open weights): PaddleOCR for overlay text, GlotLID for text language. [my call: these also give direct features for `text_language`/`text_classification`.]
3. Prompt: image tokens + product title/type/category (with context dropout in training so it works without) + OCR text.
4. Apertus 8B forward pass only (no decoding). Extract mean-pooled hidden states over image-patch and text positions at layers 12-18.
5. Heads: one per dimension, trained on human labels only (prelabel cells masked, `*_relevant` respected). Start with logistic regression on frozen features; move to a small MLP, then a LoRA-tuned backbone if time allows.
6. Calibration: per-dimension temperature scaling on a product-grouped holdout. Output argmax; optionally a confidence gate for the label-error CSV.
7. Imbalance: class-weighted loss or repeat-factor sampling; report macro and weighted F1.
8. Mirror augmentation (left/right swap) only for images without text.

Fallback B: Unsloth/PEFT LoRA on Apertus 8B, JSON of six dimensions, same data splits.

## 6. Schedule (CET)
**Fri 27 Nov**
| When | What | Who |
|---|---|---|
| now to 10:30 | Plan approved; Discord message to hosts; accept Apertus license; set up `codegott` env (uv venv, transformers 5.24.x, 4-bit loading) | all |
| after 10:30 deep dive | Join Kaggle, form team, download data (about 5.3 GB), check final_encrypted.bin SHA-256, read `labeling_guideline.md`, compute class counts | P1 |
| +0 to 2 h | **Gate experiment:** 500 train images, 4-bit Apertus 8B on codegott, extract states, CPU logistic heads; compare to zero-shot JSON via Keera. Question: does the image path work and are heads within a few points? | P1 |
| +0 to 2 h | Helper pipeline: PaddleOCR + GlotLID on a train sample; check against `text_language`/`text_classification` labels | P2 |
| +0 to 2 h | Port the Qwen reference recipe to Apertus (data loader, split by `product_id`, JSON targets); smoke-test on 200 images | P3 |
| ~+2 h | **Decision gate**: heads within about 3 F1 points of generation and image path OK => A is the main entry; otherwise B becomes the main entry | all |
| afternoon | Full extraction on train+dev on cloud L40S; train heads; B LoRA run (about 1-2 h, within budget) in the background | P1 / P3 |
| evening | Ablations (see section 7), error analysis by dimension, perspective front/back rules from the guideline | all |
| night | Label-error candidates (high-confidence disagreements with human labels); write report skeleton; sleep | P2 |

**Sat 28 Nov**
| When | What |
|---|---|
| 01:00 | Kaggle quota resets (20/day); keep at least 3 for the last 90 min |
| morning | Freeze method. **Timed dry run on dev, full pipeline, on the reporting GPU** (images/s, VRAM, cost per 100k). Publish weights/commit. Record demo video, deck |
| 13:00 | Passphrase; decrypt; run final images (about 45 min at 2 img/s, far less if faster) |
| by 14:15 | Upload one file with dev + final rows and SELECT it on Kaggle |
| 14:30 | Deadline: Kaggle, sprintd (repo, video, deck, report, weights), label-error CSV by DM on Discord |
| 15:00 | Pitch (7 + 2 min) |

## 7. Ablations (for the insights score)
- Zero-shot Apertus JSON vs heads vs LoRA/JSON (the headline comparison).
- Layer choice (early / 12-18 / late) and pooling (mean vs image-only vs text-only).
- With vs without OCR text; with vs without product context (robustness when context is missing).
- Image resolution (256 / 384 / 512) vs F1 and images/s.
- SigLIP2 features alone vs Apertus features (the C arm).
- Class imbalance handling; mirror augmentation on/off for perspective.
- 4-bit/8-bit vs bf16 (speed, memory, F1).

## 8. Risks and fallbacks
| Risk | Response |
|---|---|
| Image path through transformers 5.24.x fails or is too slow | B (LoRA/JSON) becomes the entry at the gate; ask the buddy for a Keera image test |
| Heads trail generation by more than about 3 points | Use LoRA-tuned backbone + heads; or ship B and report heads as an insight |
| 12 GB is too small for useful runs | Laptop only for dev/smoke; all real runs on L40S credits |
| Credits run out | Cap B to one run; do extraction once, cache features to disk |
| Text dimensions weak (OCR on Apertus) | OCR text in the prompt; `text_language` from GlotLID plus head |
| Guideline definitions (front/back per product type) unclear | Read the guideline first; ask hosts on Discord |
| Time overrun | Cut order: ablations 7e/7g, SigLIP2 arm, MLP heads, label-error CSV, demo polish. Never cut the timed dry run |

## 9. Left to the builders
Exact head architecture and hyperparameters, which OCR/GlotLID versions, split sizes, and how to divide the report. **[assumption]** P1/P2/P3 role assignment to be decided by the team.

## 10. Open items
- Confirm on Discord that the helper design counts as Apertus classifying.
- Read `labeling_guideline.md`, get class counts.
- Confirm the reporting GPU class for speed and cost numbers.

## 11. Development plan (added 27 Nov, afternoon; supersedes section 5 and the fallback B description where they differ)

### 11.1 What we learned since the draft
- Image path works only with the swiss-ai transformers fork (`.venv-fork` on codegott); upstream 5.24.1 leaves the vision tokenizer weights uninitialised.
- 4-bit load: 8.2 GB VRAM, about 1.5 img/s on the laptop (not the reporting GPU).
- First frozen-head test (mean over ALL tokens, 4-bit, 600 images) was weak except background/individuals (about 0.94). That test deviated from the Jev research: it pooled the wrong positions. A corrected run (image-code positions only, text positions separate) is in progress. Treat all head numbers as provisional until it is read.
- Guideline digest: `galaxus-guideline-digest.md`. Key metric rule: predicting a class absent from the labels adds an F1 = 0 class, so rare-class predictions must be conservative.

### 11.2 Revised approaches
- **A = Jev-style frozen: Apertus + per-dimension heads on cached features** (cheapest, fastest, best on speed/cost).
- **B = Jev-style trained (new definition): LoRA r8-16 on Apertus + six readout heads on the pooled state, trained end-to-end on human labels, one prefill, no decoding, per-dimension temperature scaling.** Replaces "LoRA + JSON generation". The Qwen-style JSON generation recipe is only the **zero-shot/comparison baseline** (Keera or local), not an entry.
- Helpers (PaddleOCR text, GlotLID language) feed both through the prompt and as extra features for the text dimensions.
- Decision gate (about 2 h in): A if corrected heads reach the Qwen group on enough dimensions; else B; text dimensions use OCR features either way.

### 11.3 Repo layout (public, no data)
```
src/galaxus/
  data.py        load csv, composite transparent PNG on white, product-grouped split, relevance masks
  prompt.py      prompt builder (context dropout, OCR text)
  features.py    Apertus forward, image-position / text-position pooling, layer set, cache to disk
  helpers.py     PaddleOCR + GlotLID
  heads.py       per-dimension heads (logistic, MLP), class weights, mirror aug
  train_lora.py  LoRA + heads end-to-end (B)
  calibrate.py   per-dimension temperature scaling, abstention gate
  predict.py     image dir -> submission.csv, timed
  metric.py      local copy of competition metric (from the data, not committed if licensed)
configs/ scripts/ reports/ (ablation tables, no images) README.md
```
Data and features live under `~/galaxus/data` and `~/galaxus/feats` only, never in the repo.

### 11.4 Work packages (dependencies in brackets)
| WP | Content | Owner (proposal) | Depends on | Done when |
|---|---|---|---|---|
| WP1 | data.py, split by product_id, relevance masks, local metric | P1 | none | 80/20 grouped split reproducible; metric reproduces on sample_submission |
| WP2 | features.py with image/text pooling and layer sweep; cache | P1 | WP1 | features for 3,000 train images; layer/pooling table |
| WP3 | heads.py + calibrate.py on cached features | P1 | WP2 | macro F1 per dimension + ECE with and without temperature |
| WP4 | helpers.py: OCR + language ID, check against text labels | P2 | WP1 | accuracy of text_language and text_classification from OCR alone; features cached |
| WP5 | train_lora.py (B), smoke test 200 images on codegott, full run on cloud L40S | P3 | WP1 | loss falls; holdout F1 beats frozen heads |
| WP6 | zero-shot baseline via Keera/local JSON on the same holdout | buddy | WP1 | F1 per dimension on 150 images |
| WP7 | predict.py + timed dry run on dev on the reporting GPU (images/s, VRAM, cost per 100k) | P1 | A or B chosen | numbers in the report |
| WP8 | ablations (section 7), error analysis, label-error CSV | all | WP3/WP5 | tables in `reports/` |
| WP9 | report, deck, demo video | P2 | WP7, WP8 | all by 14:30 Sat |

### 11.5 Order of work
1. Now: corrected head experiment, WP1, WP4 and WP6 in parallel (small).
2. Gate decision from corrected head numbers plus WP6 baseline.
3. Cloud L40S: full-train feature extraction (A) and the LoRA run (B), whichever the gate favours, the other only if credits allow.
4. Evening: calibration, ablations, perspective rules and error analysis.
5. Sat morning: freeze, timed dry run, publish weights/commit. 13:00 final run.

### 11.6 Standing rules
- Only the fork environment for image code. One HF cache. No `pkill -f` patterns that match the ssh command line.
- Every number in the report comes from a script in the repo, run on the reporting GPU.
- Do not touch final images before 13:00 Saturday; no training on final or dev labels (dev has none; dev pseudo-labels are allowed).

### 11.7 Decision (user, 27 Nov): build the proven recipe out, do not simplify
Main entry = **a Visual-Jev port to Apertus 1.5 8B**: LoRA answer-SFT, readout through the existing LM head over the option letters, calibrated by temperature scaling. Frozen heads (A) stay as the cheap ablation arm and as a feature baseline; Kev's pointer head is the planned variant if the LM-head readout underperforms. Sources read on codegott in `~/galaxus/ref/{Visual-Jev,kev,parlamentsthemen}` (code is Apache-2.0).

What Visual-Jev actually does (`code/vdm/models/{prompts,vdm_model}.py`):
- Prompt = shared prefix (system + image + public context), then one suffix per question: `Question: ...`, `Options:` with letters A..., `Reply with the single letter`, ending at `Answer:`. The prefix must be a token-level prefix of every full sequence (asserted).
- Readout: LM-head logits of `" A"`, `" B"`, ... at the last position, softmax over the valid options only. Training uses cross-entropy on those option logits (answer-SFT), LoRA on the backbone.
- Their own ablation: LM-head readout matches a dedicated linear decision head (0.761 both), so no new head is needed.
- Inference: prefill the prefix once, fork the KV cache per question, run the suffixes as one padded batch (5.7 ms per question at 32 per image on an RTX 5090).
- Calibration: `calibrate.py fit` fits temperature and a risk threshold on option logits; their raw probabilities are overconfident.
- Known caveat from their README: the image-resolution setting was silently ignored by their transformers version, so check the real token count (ours: 839 tokens for a 512 px image through the fork).

Our adaptation (my calls, to be ablated):
1. Six questions = six dimensions, with option sets of 13/3/10/2/6/7 letters. Option text carries the class definitions from the guideline digest (short), so rare classes like `accessories` are described, not just named.
2. **Training uses one sequence per image** holding all six question blocks, with readouts at the six `Answer:` positions. Question blocks hold no answers, so there is no label leakage, but later questions can read earlier question text (unlike Visual-Jev's isolated branches). Cost: 1 forward per image instead of 6. Inference keeps the shared-prefix path, and we compare isolated vs sequential on dev.
3. Loss only on human-labelled, relevant cells; class weights or repeat sampling; mirrored perspective copies for images without text; context dropout on the product text.
4. OCR text from the helper goes into the shared prefix (Apertus cannot read fine print).
5. **Layer truncation (speed lever, from SwissGov-RSD: middle layers carry the signal):** read out at layer L (for example 20 of 32) and drop the rest. Cuts training and inference compute by about a third. Decided by the corrected head experiment's layer sweep, then ablated.
6. Compute budget: about 1,300 tokens per image at 512 px means roughly 2-3 L40S-hours per epoch for the 8B, which does not fit 3 epochs in the shared credits. Levers: 384 px (about 600 image tokens), layer truncation, one to two epochs, LoRA on the upper layers only. Measure tokens/s on the first cloud run before committing.
7. Fallback readout: Kev's pointer head (rank-16 LoRA plus option-vs-decide scoring), if LM-head readout trails.

### 11.8 Layer-truncation ablation protocol (fixed before running; user requirement: ablate and evaluate carefully)
Why it needs care: the LM head and final norm are trained for the output of layer 32. Reading option-letter logits from an earlier layer is a mismatch that only LoRA training can repair. Frozen-probe results (the SwissGov finding) do not transfer automatically to a trained readout. Truncation can look fine on average F1 and still damage rare classes, calibration or the text dimensions.

Arms (one variable changed at a time, everything else identical: data, split, seed set, LoRA rank, learning rate schedule, resolution, prompt):
| Arm | Readout layer | How |
|---|---|---|
| T32 | 32 (full) | reference |
| T28, T24, T20, T16 | truncated | layers above L removed; final norm + LM head applied to layer-L output; LoRA trained with that truncation |
| T32-cut24 (inference-only) | 24 | full-model LoRA, read at layer 24 at test time, no retraining. Shows whether the gain needs training for truncation. |
| Readout variant at best L | L | linear head / Kev pointer head instead of LM-head letters, to separate the layer effect from the readout effect |

Run order: T32 and T24 first (largest information); add T20/T28/T16 only if T24 is within noise of T32, to bracket the knee. Frozen-probe layer sweep (WP2/WP3) is only used to choose which L to try, never as evidence.

What is measured, per arm, on the same product-grouped holdout (and, once, on dev through Kaggle):
1. Macro F1 per dimension and the six-dimension mean; weighted F1.
2. Per-class F1 and recall for the rare classes (accessories, certification_seal, multipack_trade_unit, multiview, product_grouping, bottom_up, back_angle_*), plus the number of predicted classes absent from the labels (they cost an F1 = 0 class in the metric).
3. Calibration: ECE and NLL per dimension after temperature scaling, with the temperature fitted on a separate calibration split (not the test split).
4. Cost: tokens per image, training seconds per step, inference images/s, peak VRAM and cost per 100k, measured on the reporting GPU, not the laptop.
5. Uncertainty: at least 3 seeds for T32 and the best truncated arm (2 for the rest if credits are short); bootstrap confidence intervals over products, not images, because images of one product are correlated. Difference reported as mean with interval.

Pre-registered decision rule:
- Adopt truncation at L only if mean macro F1 is within 1 point of T32 (paired difference, interval includes zero or better), no dimension loses more than 3 points, no rare-class recall drops by more than 10 points, and ECE does not worsen after temperature scaling.
- Otherwise keep T32 and report truncation as a negative result (it counts for the insights score either way).
- The headline speed numbers are reported for the arm we ship, with T32 shown next to it.

Confounds to control: truncation lowers cost, so a fair comparison also needs an equal-compute control (T32 at lower resolution, e.g. 384 px) to show whether dropping layers beats dropping pixels. Add this arm (T32@384) to the table.

Leakage checks: tune on a calibration split and a holdout split only; never choose L or hyperparameters on dev score after seeing it; the final images are untouched until 13:00 Saturday.
