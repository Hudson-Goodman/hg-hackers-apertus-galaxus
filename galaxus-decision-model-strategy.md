# Galaxus decision-model strategy (letters vs pointer vs pointer+features)

**Verdict first:** keep letters as the shipping default; add a Kev/AVB-style **pointer head** as the one architecture arm (`--head letters|pointer`); put ALL extra-input ambitions **at that head as gated late fusion** — not as soft tokens, and only secondarily as OCR-in-prompt. Rationale: Visual-Jev's own ablation found LM-head readout ≡ linear head (0.761, galaxus-plan.md §11.7), so letters ≈ pointer in raw quality [evidence]; the pointer's unique value is that scores come from class-*content* vectors — the only place extra inputs can enter without touching the frozen 4-bit backbone [my guess for the gain].

## 1. Letters vs reserved tokens vs pointer head

- What letters already give: per-block softmax over the first len(classes) letter rows (train.py:105) → no cross-dim confusion at decode; capacity is a non-issue at ≤13 options — Oumi rejected letters only because Jev needs up to 255 (oumi-jev-article-notes.md §Option tokens).
- What letters cost: (a) **shared rows across dims** — " A" must encode full_product (block 1) *and* none (blocks 5–6), gradients interfere; (b) **letter priors** — fixed mapping makes "A" the majority class in 3 of 6 dims (prompts.py:6-55), which macro-F1 punishes on rare classes; (c) pretraining baggage on letters (Oumi).
- **Reserved per-(dim,class) tokens: Apertus has room without growing matrices** — tokenizer max id 266439, config vocab_size 266752 → **312 unused rows**, embeddings **untied** (`tie_word_embeddings False`, verified on codegott), embed/lm_head stay full-precision under bitsandbytes by default. 47 rows (41 classes + 6 dim tags) fit; train those rows directly (requires_grad) or via `modules_to_save`; init each from the lm_head row of its class name (Oumi's init-from-existing-rows). Still **skip for the deadline**: the pointer buys the same decoupling with zero vocab surgery.
- **Pointer head (recommended arm):** s_k = (W_q d)ᵀ(W_k c_k)/√d + b_k; d = hidden at the block's `Answer:` ':' (id 1058), c_k = hidden at the end of option k's text line; softmax over k, CE. Same bilinear form as Kev (kev/model.py:205-223) and AVB's bev-train ChoiceHead, which adds a tiny set-attention over choice slots and runs the head in fp32 — "bf16 logits too coarse for a stable loss" (github.com/avbiswas/bev-train, network.py). Scoring content vectors kills (a)+(c) at once.
- Pitfalls you flagged:
  - **c_k causal visibility:** c_k sees only options ≤ k, so later options can't be compared against; Jev's tag-after-text exists precisely so the option's own full text is visible. Fix order effects by **shuffling option order per image** and persisting the permutation for decode (cheap, also kills the A-prior); cleanest is bev-train's construction — all choices share the same starting position ids + mask so no choice sees another → order-invariant by construction. Do shuffle first; bev-mask only if dev still shows order bias.
  - **W_q/W_k shared vs per-dim:** per-dim doubles params and starves small dims (text_language n=203 in heads2.log). Start **shared W + learned dim embedding added to d** (Kev pattern).
  - **Init near LM-head behaviour:** W_k rows ← lm_head rows of each class name's first token, W_q ← row of ':' — at init the pointer ≈ "would the decoder emit this class name after Answer:", the same prior letters exploit (Oumi's init translated to pointer form).
  - **Scale/norm:** LayerNorm c_k and d, 1/√d scale, fp32 head, per-dim temperature post-hoc (kev/calibrate.py).
  - **Marker forging:** fast tokenizers match registered special strings even with `add_special_tokens=False` (verified in Towards AI part 2) — `clean()` (prompts.py:95) defuses "Answer:" but **not** `<|image|>`-style strings that OCR/titles could carry and that would inject placeholder tokens. Add `re.sub(r"<\|[^>]*\|>", " ", …)` to clean() — one line, prevents shifted readouts.
- RPS/ordinal loss: **no.** Perspective is face×angle structure, not 1-D ordinal; the cheap 80% is symmetric label smoothing on mirror pairs (front_angle_left/right, left/right_side). [my guess]

## 2. Extra inputs — ranked

1. **Pointer-head late fusion** (the actual ask): d' = LN(d) + g_dim(f); s_k = (W_q d')ᵀ(W_k c_k)/√d + b_k; g = per-dim Linear(f→d) with gate α **init 0** → at init exactly the no-feature pointer (zero-risk, ablates by α). Features per dim: border-ring vs centre whiteness + colour histogram → background (heads2.log: 0.935 from features alone); GlotLID probs + OCR word/script counts → text_language, text_classification; edge density/aspect → subject infographic/logo. ~50–200k params, rides the same LoRA run, +ms inference, 1-epoch testable, best innovation-axis story ("Jev-style decision head late-fusing perceptual features").
2. **OCR in prompt** (a): already supported (prompts.py:110), never exercised (M5) — orthogonal (reaches the backbone; fusion only reaches the head); cost ~+150–300 tok/img (−20–30% speed budget). Own arm.
3. **Offline stacker / per-class bias** (d): no GPU, do regardless on the best arm's saved preds (train.py:89). It is "extra inputs to the decision", just post-hoc — don't claim it as the innovation.
4. **Projected soft tokens** (b): **skip** — costs sequence tokens (speed floor), a new projector, and overlaps 1+2. Revisit only if OCR-in-prompt fails to move text_language.

## 3. Metric interactions

- Temperature does **not** change argmax → does not move macro-F1; fit per-dim T only for the stacker/honest probabilities (Oumi: fit under the actual scoring rule).
- The F1 lever is **per-class bias**: per-dim logit adjustment (subtract τ·log prior; Menon et al., arXiv:2007.07314), objective = official metric on the 400-image grouped holdout (train.py:59-65). One τ per dim — more free params overfit n=400 (review S2).
- Soft labels: no annotator-disagreement data exists; use label_smoothing 0.1 (parlamentsthemen recipe) + mirror-pair smoothing. Don't invent soft targets.

## 4. Tree batching for ≥2 img/s: **no.**

The prefix dominates (~600 of ~800 tok is image+context); branch-per-question saves <1.5×, Oumi's 26× came from long states and short questions. Towards AI part 2 adds a caution: hybrid linear-attention backbones can't block-mask at all (DeltaNet memory can't un-see); Apertus is full attention so it *can*, but the small win doesn't justify mask surgery + a fresh layout-mismatch risk (review B2). The img/s lever is **batched prefill of multiple images** on L40S bf16. Stay parked.

## 5. Ablations (≤5, in budget)

| arm | GPU | single number it must move |
|---|---|---|
| ref letters, 1 ep | ~2 h | holdout mean macro-F1 (entry bar) |
| `--head pointer` | ~2 h | same number — adopt only if ≥ +1.5 pts (noise floor at n=400) |
| pointer + fusion | ~2 h | mean of background+text_language F1 (the features' target dims) |
| +OCR in prompt | ~2 h | text_language F1 |
| post-hoc T + per-class bias on best | 0 | final holdout mean macro-F1 |

≈8 GPU-h for the four trained arms → ~19 h of the 27 left for the full-data final run + one rerun. Cut order under time pressure: OCR → fusion → pointer; ref + post-hoc always.

Sources: oumi-jev-article-notes.md; Towards AI "Part 2: Opening the Model" (Divye Singh, 2026-10-19, pub.towardsai.net/8953ccb26bb4 — marker forging, fp32-head rationale, DeltaNet mask limit); github.com/avbiswas/bev-train network.py (bilinear choice head, shared position ids, fp32 head; video chapters match the user's summary); Kev kev/model.py:205-223, kev/calibrate.py; arXiv:2007.07314. **Note: arXiv 2603.09951 is "Towards a Neural Debugger for Python" (Beck et al.) — no decision-head content; wrong reference for this task.** SemIf/Nimble/jevlike not fetched (time-box); peer's one-liners are consistent with the above.

## 6. Positions and masks (user decision, 2026-11-27)
User: "Masking is best, as it really makes the model architecturally invariant." Overrides "shuffle now, mask later". `--head pointer --mask` in train.py: letterless options, all options of a block at the same base position and mutually blind, blocks blind to each other, readout ':' sees every option of its block. Option span = its '-' token through the newline-merged token that follows it (BPE merges ")\n" vs "\n" depending on the previous char, so a span cut at the text end made options order-dependent: reversed-order error was 22-48 % before the fix, 2-4 % after). Verified on GPU (`--selftest`, 4 holdout rows, last-layer states, rel. error): block-alone 4.5 % mean, reversed order 2.3 %, unmasked control ~79 % (bf16 noise level vs a real break). 1-epoch run: runs/pm1 on codegott.
