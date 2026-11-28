# Improving the Jevified Apertus model: ranked research

Written 27 Nov evening. Context: Visual-Jev recipe on Apertus 1.5 8B (Emu3.5 discrete image codes, LoRA answer-SFT,
LM-head letter logits at `Answer:` positions, 6 dims = 6 questions, per-dim temperature scaling). Baseline to beat:
finetuned Qwen 3.5 9B = 0.917 dev (holdout 0.899; per-dim: subject .875, background .911, perspective .859,
individuals .989, text_classification .842, text_language .916 — `galaxus-repo-facts.md:27-62`). Weakest: text
classification, perspective, subject — and all the headroom is in rare classes (certification_seal n=2, multiview
n=7, multipack_trade_unit n=8, promotional_text n=10, accessories n=17, other n=18, top_down n=30). Budget ~27
L40S-h. Rules: dev-time closed models & pseudo-labels **allowed** (`galaxus-repo-facts.md:68`); runtime open
weights only, Apertus classifies (`:66-67`); train labels may be cleaned (`:70`). Every item: **[evidence]** (cited)
or **[my guess]**.

## 1. Macro-F1-specific tricks

- **Post-hoc per-class logit bias / threshold tuning on a calibration split.** After temperature scaling, add
  per-class biases b_c to the letter logits and fit b by coordinate ascent to maximize the *exact local metric*
  (macro F1 computed with our local copy of `metric.py`) on a product-grouped calibration split. This directly
  buys back rare-class recall where macro-F1 weights classes equally. **[evidence for the mechanism]**: multiclass
  threshold tuning generalizes argmax (arXiv:2505.11276, https://arxiv.org/html/2505.11276v1); practice consensus
  is tune-on-validation (stats threads, ClassificationThresholdTuner). **[my guess]**: +0.5–1.5 pts overall macro,
  mostly subject/text_classification; ~2–4 h CPU-only; overfitting risk → keep biases ≥ 3 classes' support and
  validate on a second split.
- **The "predicted-but-absent class adds F1=0" rule** (verified in `metric.py`, digest §5): classes scored =
  labels ∪ predicted-valid. Mitigation is the same bias tuning: a class with tiny train support (certification_seal,
  multipack_trade_unit) gets a negative bias unless the calibration split shows positive F1. **[evidence: metric
  code]** — the metric itself is the objective; no extra literature needed.
- **Logit adjustment (Menon et al.) > class-weighted CE > focal for long-tail.** Post-hoc τ·log-prior adjustment
  is Fisher-consistent for balanced error; logit-adjusted CE during training is the trainable variant; focal loss
  *underperforms* LA on long-tail benchmarks. **[evidence]**: Menon et al., "Long-tail learning via logit
  adjustment", ICLR 2021, https://arxiv.org/abs/2007.07314 (focal comparison in the paper). Repeat-factor sampling
  (RFS) is the detection-grade alternative, arXiv:1908.03195 (LVIS, CVPR 2019) **[evidence]**; it duplicates images
  (we already do rare-class repeats up to 3×/epoch, as does the Qwen reference — `galaxus-repo-facts.md:47`).
  **Recommendation [my guess]**: keep repeats mild + do LA/post-hoc bias (free) rather than heavy loss re-weighting
  (risks hurting head classes that carry weighted-F1 optics).
- **Focal loss**: skip. **[evidence: Menon et al. show LA > focal in this exact regime]**.

## 2. Label noise (20% model prelabels; perspective noisiest)

- We already mask non-human cells from loss (plan §11.7.3). Remaining noise: human labels are noisy especially in
  perspective (guideline calls it "the noisiest dimension", digest §2) and text_language (only 59% human where
  relevant).
- **Cheap label-error list from disagreement** (doubles as the bonus CSV, `galaxus-repo-facts.md:23`): train 2–3
  seeds (needed for 11.8 uncertainty anyway) + the frozen-head arm A; flag cells where ≥2 members agree with each
  other against the train label with high confidence (p > 0.9); rank by confidence; emit
  `image_id,dimension,label,suggested_label`. **[method evidence]**: confident learning (Northcutt et al.,
  https://arxiv.org/abs/1911.00074; cleanlab) formalizes rank-by-self-confidence; model-disagreement ensembles are
  the budget version. **Cost [my guess]**: ~1 extra inference pass over 11k train images + CPU; ~2–3 h total.
  **[evidence]** the bonus itself: listed in official repo facts §assessment.
- **Cleaning the flagged perspective/text_language cells** (drop or relabel to ensemble consensus before the final
  retrain): **[my guess]** +0.3–1 pt on those dims; verify with one ablation run.
- **Soft labels**: only worth it for mirror-symmetric pairs (average left/right mass) — **[my guess]**, skip unless
  idle time.

## 3. Image-side levers

- **Resolution vs token count**: measured 839 codes at 512 px through the fork (plan §11.7 caveat); Emu3.5
  tokenizer scales codes with resolution (paper: https://arxiv.org/abs/2510.26583; specifics: ours measured).
  384 px ≈ 600 codes (plan §11.7.6 estimate) → ~35% cheaper prefill. Evidence that low token budgets suffice: Qwen
  reference used ≤306 vision tokens and still 0.917 (`galaxus-repo-facts.md:45`). **[my guess]**: 384 px costs
  ≤1 pt, arm T32@384 in 11.8 decides. Below 384 (256) expect visible loss on fine print/labels.
- **Multi-crop / tiling for fine text**: doubles tokens; OCR-in-prefix (§4) dominates it at far lower cost.
  **[my guess]: skip** unless OCR fails on nutrition tables.
- **Mirror TTA with label swap at test time** (flip image, swap left/right probs, average): helps the 4 symmetric
  perspective classes and `left_side/right_side`; only on text-free images (mirrored words are garbage).
  **[evidence]**: training-time mirror aug is in the proven Qwen recipe (`galaxus-repo-facts.md:47`);
  **[my guess]** test-time version: +0.2–0.5 on perspective only, doubles cost for those images — do it only if
  we're comfortably above the img/s floor, or report as ablation.
- **Tokenizer-code caching**: encode images → codes once, cache to disk (parquet/npz), reused by every training
  arm and ablation. Pure engineering; saves ~30% wall time across runs. **[evidence-trivial]**.

## 4. Text help (OCR + LID)

- **PaddleOCR text into the shared prefix** (already planned, §5.2/§11.7.4): Apertus's 839 discrete codes cannot
  preserve fine print; OCR restores exactly the signal text_classification needs (its 3 weak classes —
  certification_seal .67, other .75, promotional_text .78 — are overlay-text classes). **[my guess]**: +2–4 pts on
  text_classification, +0.5–1 on text_language; cost: one OCR pass (PaddleOCR PP-OCR mobile ~30–80 ms/img CPU,
  https://github.com/PaddlePaddle/PaddleOCR) + prompt plumbing. Tesseract (https://github.com/tesseract-ocr/tesseract)
  is slower/less accurate on stylized overlays; RapidOCR a lighter fallback (https://github.com/RapidAI/RapidOCR).
  **[my guess on the comparison]**.
- **GlotLID** (fastText-arch LID, 2,000+ labels, EMNLP 2023, https://arxiv.org/abs/2310.16248,
  https://huggingface.co/cis-lmu/glotlid) on OCR'd text: run the 7-way mapping (De/En/Fr/It/Nl/other/none) as a
  *feature* into the prompt (or a logit prior for the text_language question). fastText lid.176
  (https://fasttext.cc/docs/en/language-identification.html) is the older baseline; GlotLID is better on short
  noisy text. **[my guess]**: text_language +0.5–1 pt; LID itself is ~1 ms — free.
- **Allowed?** Yes: rules explicitly name OCR/image-encoder helpers as runtime-legal with Apertus classifying
  (`galaxus-repo-facts.md:66-67`); FAQ says ask on Discord if unsure (`:74`) — plan §10 already carries the one-line
  question. **[evidence]**.

## 5. Training

- **LoRA rank/targets**: reference proven config = r32, all-linear, dropout 0, lr 2e-4/5e-5 (lang/vision), cosine,
  warmup 5%, 3 epochs on H100 in 73 min (`galaxus-repo-facts.md:43-48`). parlamentsthemen: r16 on text, lr 5e-5, 1
  epoch (technical_report.md:46). **[my guess]**: start r16 all-linear, 1–2 epochs (our data is smaller than theirs
  relative to capacity); r8 vs r32 as a cheap ablation only.
- **Upper-layers-only LoRA + layer truncation**: literature says deep layers are redundant and **LoRA after layer
  removal recovers performance** — exactly our T-arm protocol. **[evidence]**: "The Unreasonable Ineffectiveness of
  the Deeper Layers", https://arxiv.org/abs/2403.17887 (LoRA recovery shown); ShortGPT block-influence pruning,
  https://arxiv.org/abs/2403.03853; LLM-Pruner https://arxiv.org/abs/2306.11695. Protocol fixed in plan §11.8 —
  follow it, don't improvise.
- **QLoRA vs bf16**: bf16 LoRA on 8B fits L40S 48 GB (16 GB weights + activations); QLoRA only for the laptop
  smoke test (4-bit measured: 8.2 GB, plan §11.1). **[evidence: measurements]**.
- **One sequence / 6 readouts vs isolated question sequences**: single-sequence is ~6× cheaper per image; risk is
  later questions attending to earlier question text. Already the chosen design (§11.7.2); the isolated-vs-seq
  dev comparison is the ablation. **[my guess]**: within noise on F1; huge compute win.
- **Context dropout** (title/category): required by the brief — organisers say the method must work without context
  (`galaxus-repo-facts.md:11`). **[evidence]**.
- **Curriculum / packing**: skip, low ROI in 27 GPU-h. **[my guess]**.
- **DoRA** (https://arxiv.org/abs/2402.09353) / **rsLoRA** (https://arxiv.org/abs/2312.03732): marginal gains in
  reports, extra plumbing; only if GPU idle. **[my guess]**.
- **Distilling a bigger zero-shot teacher is dev-time legal**: "Development: any tools and models, including
  closed ones … e.g. for training targets. Pseudo-labels on the unlabeled dev images are allowed."
  (`galaxus-repo-facts.md:68`). Two uses: (a) pseudo-label the 5,261 dev images with the best available teacher →
  +47% training data; (b) relabel the train cells whose `*_source=model` where relevant (text_language has 41%
  model labels). Teacher candidates: Gemini 4 Argon zero-shot scores 0.834 (`:27-31`) — **[my guess]**: +0.5–1.5
  pts overall from the data add; risk: teacher biases leak (its perspective is likely worse than ours); cap dev
  pseudo weight or filter by confidence.

## 6. Speed levers (the 20% axis)

- **Layer truncation** (T24): ~25% fewer prefill FLOPs, likely ≤1 pt F1 (11.8 protocol; literature above).
  **[evidence]**. Biggest *defensible* speed lever.
- **384 px**: ~35% fewer image codes (§3). **[evidence-adjacent / guess on F1 cost]**.
- **Batched prefill, no decode**: our whole path is prefill + gather letter logits at 6 positions — no
  `generate()`. Visual-Jev measured suffixes at 5.7 ms/question (32 q, RTX 5090,
  https://arxiv.org/abs/2609.25845); the suffix cost is negligible for us too. **[evidence]**.
- **Background-code compression** (novel): product shots are mostly white cutouts; Emu3.5 codes for uniform
  background are likely long identical runs — dedupe runs to one code (+ a separator) could cut 30–50% of the 839
  codes. Needs retrain with compressed layout; one ablation decides. **[my guess — but novel, cheap to test,
  great story for innovation+speed]**.
- **KV prefix caching / batched 6-question suffix**: only needed if isolated-branch inference wins the F1
  ablation (§5); Visual-Jev's fork-per-question pattern is the template (plan §11.7). **[evidence for cost]**.
- **INT4/FP8 weights**: AWQ https://arxiv.org/abs/2306.00978, GPTQ https://arxiv.org/abs/2210.17323, bnb NF4.
  L40S (Ada) has FP8 tensor cores. Prefill is compute-bound so expect ~1.3–2×; the fork's discrete-tokenizer
  path + quantization compatibility is untested. **[evidence for the methods; my guess for our measured speedup]**.
- **torch.compile / static cache**: static cache is decode-only (n/a); `torch.compile` on the decoder ~1.2–1.5×
  with compile hours and fork risk. **[my guess]** — do last, if at all.
- **vLLM/SGLang for Apertus 1.5**: exists but **only via the swiss-ai/vllm fork or GHCR Docker with the "Omni
  Patch"**; upstream vLLM support pending; image-token handling and prefix caching undocumented in the official
  guide (https://apertus-ai.org/docs/guides/vllm, fetched 27 Nov). **[evidence: state of support; my guess: high
  risk, 10–30 img/s if it works]** — treat as an optional serving experiment after the HF fast path is timed; the
  HF-only path is the shippable baseline.
- **Expected throughput [my guess]**: bf16 prefill ~1,300 tokens on L40S ≈ 60–120 ms/img serial → ~8–15 img/s
  serial, ~20–40 batched — comfortably above the 2 img/s floor; report measured numbers from WP7, never these
  estimates.

## 7. Ensembling / readout

- **LM-head letters vs Kev pointer head**: Visual-Jev's own ablation: LM-head readout == dedicated linear head
  (0.761 both) (plan §11.7) — **[evidence]** keep LM-head, pointer head only as fallback (§11.7.7).
- **Linear heads on frozen layer features as second opinion**: arm A already produces them; use for (a) the label-
  error ensemble (§2), (b) optional logit stacking. **[evidence for availability]**.
- **Stacking letter-logits + head-logits (z-scored average) per dimension**: **[my guess]** +0.3–0.8 pt, ~2 h CPU
  on cached outputs; only after both are calibrated.
- **Calibration stack**: per-dimension temperature (argmax-preserving, small-data-safe — Guo et al.
  https://arxiv.org/abs/1706.04599; Visual-Jev's `calibrate.py` shows their raw probs are overconfident)
  **[evidence]**, then per-class bias tuning for macro-F1 (§1) **[evidence-mechanism]**; isotonic overfits small
  calibration sets — avoid (sklearn docs, https://scikit-learn.org/stable/modules/calibration.html) **[evidence]**.

## 8. Minimal ablation table for the insights axis (~fits 27 L40S-h with room to spare)

| # | Arm | GPU-h | Expected effect (vs T32@512 ref) |
|---|---|---|---|
| 1 | T32@512 reference (r16, 1 ep) | 2 | — |
| 2 | T24 truncation | 1.5 | F1 −0.3±0.7 [guess]; −25% FLOPs [arith] |
| 3 | T32@384 px | 1 | F1 −0.5±0.7 [guess]; −35% codes |
| 4 | +OCR prefix | 2 | text_classification +2–4 [guess] |
| 5 | +dev pseudo-labels | 2 | +0.5–1.5 [guess] |
| 6 | mirror aug on/off | 1.5 | perspective ±1 [guess] |
| 7 | imbalance: none vs post-hoc bias vs LA-CE | 1.5 | post-hoc ≥ LA-CE > none [guess]; post-hoc itself free |
| 8 | isolated-branch eval of #1 (eval only) | 0.3 | F1 ≈ single-seq [guess] |
| 9 | seeds 2–3 of ref + best arm | 3 | CIs for 11.8 (required) |
| 10 | label-cleaned retrain (from §2 list) | 1.5 | +0.3–1 [guess] |

Sum ≈ 16 h; leaves ~8 h for final inference, timed dry run, label-error pass and slack. Report paired diffs with
product-level bootstrap CIs (11.8 rule 5). Every number comes from a repo script (§11.6).

## 9. Innovation angles (realistic in 24 h, beyond "train longer")

1. **First open multimodal Jev on a sovereign open model** — the framing itself: TypeSafe's Jev can't see images
   (jev-research.md §identification); Visual-Jev proved the recipe on Qwen 4B; ours is Apertus 1.5, on-prem,
   air-gappable — matches the organisers' adoption preference (`galaxus-repo-facts.md:24`). **[evidence-adjacent]**.
2. **Background-code compression** (§6) — novel, cheap, hits both the speed and innovation axes.
3. **Pre-registered truncation protocol** (11.8) with honest CIs — methodological rigor scores insights.
4. **Label-error CSV from ensemble disagreement** — bonus axis, near-zero marginal cost (§2).
5. **Jev-shaped serving demo**: one request → 6 typed distributions with calibrated probabilities (the
   `/v1/systemone` shape), even on the HF path. **[my guess]**: cheap, demo-friendly.

## Ranked top-10 (gain / hour of work, then gain / GPU-h)

| # | Item | Expected gain | Cost | Risk | First step (owner-ready) |
|---|---|---|---|---|---|
| 1 | Per-dim temperature + per-class bias tuned on calibration split against local metric.py | +0.5–1.5 macro pts | 2–4 h CPU | low (overfit → 2nd split) | `calibrate.py`: coordinate-ascent over b_c, product-grouped split (P1) |
| 2 | OCR (PaddleOCR) text into prefix + GlotLID feature | +2–4 text_classification, +0.5–1 text_language | 4–6 h | low-med (noisy OCR) | OCR 500 train images, score vs text dims labels (P2, WP4) |
| 3 | Dev pseudo-labels from closed teacher (legal, §5) | +0.5–1.5 | 2–3 h | med (teacher bias) | One Keera/Gemini pass over dev.csv, confidence-filter, mix at 0.5 weight (P3) |
| 4 | Label-error CSV via 3-seed + head disagreement | bonus + cleaner perspective labels | 2–3 h | low | After run 9: disagreement script → `errors.csv` (P2) |
| 5 | 384 px (T32@384 arm) | −0.5 F1 for −35% codes; decides speed story | 1 h | low | Tokenize 500 images at 384, compare (P1) |
| 6 | Layer truncation T24 per 11.8 | −25% FLOPs for ≤1 pt | 1.5 h | med (rare-class damage) | Run 2 of the table; freeze protocol first (P1/P3) |
| 7 | Post-hoc LA / mild RFS instead of heavy class weights | +0.3–0.8, protects head classes | 1 h | low | Add τ·log-prior to letter logits, sweep τ on calibration (P1) |
| 8 | Background-code compression | 30–50% fewer codes if it works | 3–4 h | med-high (layout retrain) | Measure code-run stats on 100 images before committing (P1) |
| 9 | Stacking letter + head logits | +0.3–0.8 | 2 h CPU | low-med | Cache both arms' dev outputs, z-scored average (P2) |
| 10 | vLLM-fork serving experiment (swiss-ai/vllm + Omni patch) | 10–30 img/s vs HF path | 4 h | high | Timed only after WP7 numbers exist; skip if HF ≥ 15 img/s (P1) |

Not worth it: focal loss (§1), tiling (§3), curriculum/packing, DoRA/rsLoRA (unless idle), QLoRA for real runs,
SGLang (less documented for Apertus than the vLLM fork), test-time mirror TTA by default (§3).
