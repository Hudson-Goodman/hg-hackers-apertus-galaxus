# Red-team review of the Galaxus plan (27 Nov evening)

Reviewer: independent session. Evidence cited as file:line (local docs, `galaxus/src/galaxus/*`, `kaggle/*`) or
URL. Live evidence: `~/galaxus/smoke_train.log` on codegott (read-only): `step 0 loss 3.398 tok 1372 207.36s/it
peak 13.0GiB`.

## BLOCKERS

**B1. The compute budget does not close; the plan's per-epoch arithmetic is optimistic by 2-6×.**
- Claim: "roughly 2-3 L40S-hours per epoch" (galaxus-plan.md:175); ablation table of ~16 GPU-h
  (galaxus-improvement-research.md §8); 3 seeds required (plan:196).
- Why it fails: honest arithmetic. Epoch tokens ≈ 11,276 × ~1,400 ≈ 15.8M (measured 1372/seq, log). Training
  FLOPs ≈ 8·N·T (fwd+bwd+checkpointing recompute) = 8 × 8.9e9 × 15.8e6 ≈ 1.1e18. At a *good* 30% MFU on L40S
  (~362 TFLOPS bf16 peak) ≈ 110 TFLOP/s → **~2.8 h/epoch only at that MFU**. The measured point contradicts it:
  207 s per accumulated step of 4×1372 tokens ≈ 5.5k tokens → ~1.9 TFLOP/s ≈ **0.5% MFU**. Step 0 includes
  warmup, but even a 10× better steady state (~20 s/step) is ~6 h/epoch in 4-bit on the laptop; on L40S 4-bit
  bitsandbytes dequant overhead typically costs another 1.5-2× vs bf16. With bf16 + batch>1 + MODE="short"
  (prompts.py:59, ~45% tokens) 2-4 h/epoch is plausible — **unmeasured**. 9 ablation arms × 1-3 epochs + 3 seeds
  at realistic cost = 30-60 GPU-h vs 27 available (plan:29). The 3-seed requirement alone eats ~6-9 h.
- Fix: (1) measure steady-state s/it on L40S **bf16 (not 4-bit), batch ≥4, short mode, 384px** before running
  the table; (2) cut arms to 5 (ref, T24, T32@384, +OCR, +pseudo) at 1 epoch; 3 seeds only for ref+winner
  (2 seeds acceptable per plan:196 "if credits are short"); (3) pack sequences or raise batch on L40S — batch 1
  with checkpointing is MFU-poison (smoke_train.py:54 uses one row at a time, by design of the smoke test only).

**B2. Train/inference layout mismatch (six-blocks-in-one-sequence vs shared-prefix forked branches).**
- Claim: training uses one sequence holding all six blocks (prompts.py:101-107; plan:171); inference "keeps the
  shared-prefix path" (plan:171), i.e. Visual-Jev-style isolated branches.
- Why it fails: in training, block k's tokens sit at absolute positions ~200k+·k with RoPE and attend to the
  *text* of earlier question blocks; at inference each branch restarts right after the prefix. Different positions
  (RoPE phase) + different attention context = distribution shift the calibration won't fix. Visual-Jev itself
  asserts the prefix is a token-level prefix of every full sequence precisely to avoid this (plan:162); Kev's
  shared_prefix goes to extreme lengths so branch positions continue the state (galaxus-kev-port-notes.md §2).
  Our plan even notes the difference (plan:171 "later questions can read earlier question text") but ships the
  mismatched pair as the default.
- Fix: cheapest safe move — **run inference in the same single-sequence layout as training** (~1,400 tokens,
  one prefill; the prefix cache buys ~nothing for 6 blocks on one image anyway). If the isolated-branch ablation
  wins on dev, retrain with isolated branches; never ship a layout pair you haven't scored together.

**B3. No verified fallback scores in the Gemini-3.8-Flash group (0.806); the plan bets everything on one
unproven training run.**
- Claim: fallbacks listed as "B becomes the entry", "ship B and report heads" (plan:87-88); gate compares heads
  to generation (plan:60).
- Why it fails: heads numbers are "provisional" and weak except background/individuals ~0.94 (plan:108 — from a
  pooling run later admitted wrong); zero-shot Apertus on images via Keera is unverified (repo-facts:116);
  majority-class macro F1 is far below 0.5. There is no measured artifact today above ~0.5. If the LoRA run
  diverges, or the fork breaks on L40S, or credits run out Saturday morning, the submission is a coin flip.
- Fix: floor-submission Friday night (majority-class file, already scripted: kaggle/baseline_submission.sh) to
  lock pipeline + a score; keep ONE alternate trained artifact alive (e.g., heads arm A on cached features) as
  insurance; define the switch decision at Fri 22:00 (see M-1), not Saturday 13:00.

## SERIOUS

**S1. Readout-position detection can crash inference on adversarial/boring inputs.**
- Claim/code: positions found by scanning for the token sequence "Answer:" and asserted `len(pos)==6`
  (smoke_train.py:41-43).
- Why it fails: OCR text or a product title containing "Answer:" yields extra matches → hard assert → the whole
  final run dies mid-Saturday. The ": \n\n" BPE-merge fight (prompts.py:106) shows token-matching is already
  fragile.
- Fix: build positions in the prompt builder (you know where each block ends — return offsets from
  `full_text()`), verify once against tokenizer ids, drop the assert in favor of a loud count-mismatch fallback
  that pads letters from the *last* six "Answer:"s. One hour of work, removes a single point of total failure.

**S2. Statistical power of the 11.8 protocol is insufficient for its own decision rule.**
- Claim: adopt truncation if mean macro F1 "within 1 point of T32", no dim loses >3, rare-class recall −10,
  3 seeds + bootstrap CIs (plan:196-200).
- Why it fails: holdout is the reference's 600 images/378 products (repo-facts:36); rare classes there have n=2
  (certification_seal) to n=30 (top_down) per repo-facts:62 — per-class and per-dim deltas of 1 pt are inside
  seed noise; the pre-registered threshold equals the noise floor, so T24 adoption is a coin flip and "no
  dimension loses more than 3 points" will trigger on noise. Multiple arms × 6 dims × per-class metrics =
  multiplicity with no correction.
- Fix: enlarge the holdout to ~1,500 images grouped (cheap: it's only labels already in train.csv), OR
  pre-register that only ≥2 pt effects are detectable and decide truncation on the *mean* + cost criterion only;
  evaluate T24 first and skip T16/T28 unless T24 is clearly safe (plan:189 already says this — enforce it, don't
  run all four "if credits allow").

**S3. Mirror augmentation has three quiet ways to corrupt perspective labels.**
- Claim: mirrored copies with swapped labels for text-free images (plan:173; reference recipe repo-facts:47).
- Why it fails: (1) the swap map must be exactly {left_side↔right_side, front_angle_left↔front_angle_right,
  back_angle_left↔back_angle_right} — any other pair (e.g. swapping front_angle with back_angle families, or
  forgetting back_angle_left/right is *already* name-inverted, digest §6) silently mislabels; (2) "text-free"
  must be decided by the OCR helper or a text detector, not a heuristic — mirrored text teaches garbage;
  (3) mirroring flips handed objects (mugs, kettles): guideline says handle left→right_side (digest §2), the
  geometric label swap is still consistent, but any *hand-coded* left/right rule based on object priors is not.
- Fix: implement the swap as a data-driven permutation test (assert swapped labels come from the 6 allowed
  classes only), gate on OCR emptiness, spot-check 20 mirrored samples by eye before the full run.

**S4. Inference throughput estimate ignores the discrete-image-tokenizer cost; the 2 img/s floor has less
margin than claimed.**
- Claim: "expect ~8-15 img/s serial" (galaxus-improvement-research.md §6); final run budgeted ~45 min at 2 img/s
  (plan:70, kaggle/final_run.sh header).
- Why it fails: my 8-15 estimate counted decoder prefill FLOPs only (~165 ms/img at 1,400 tokens on L40S) and
  ignored (a) Emu3.5 VQ encode per image — unmeasured, plausibly 50-300 ms/img, CPU or GPU single-stream;
  (b) chat-template render + tokenize per image; (c) the fact that Qwen hit 28.7 img/s with ≤306 vision tokens
  and vLLM (repo-facts:49) — we carry 2-4.5× the tokens. If the tokenizer runs on CPU single-threaded at
  ~300 ms/img, that alone caps us at ~3 img/s. Also `final_run.sh` (kaggle/final_run.sh) runs decrypt+extract
  inside the same timed window — 5,292 images extract in minutes, but any hiccup eats the 45 min buffer.
- Fix: measure end-to-end img/s on **dev images** (they're available now, same distribution) in the morning dry
  run — that is the number in the report; parallelize image loading/tokenization (24 cores on codegott; more on
  cloud) and checkpoint predictions to disk every N images so a crash resumes instead of restarting.

**S5. Publishing reproducible artifacts sits in a grey zone with dev pseudo-labels and the fork.**
- Claim: organisers may rerun any team's code from commit+weights (repo-facts:100); dev pseudo-labels allowed
  (repo-facts:68); no passing on competition data (repo-facts:72).
- Why it fails: if training mixes dev pseudo-labels from a closed teacher, a faithful rerun needs those labels —
  publishing them is arguably "passing on" competition-derived data; not publishing them breaks the rerun
  contract. Separately, the whole stack depends on the swiss-ai transformers fork commit + bnb 4-bit + peft
  versions; 4-bit dequant reproducibility across bnb versions is notoriously flaky.
- Fix: publish weights + inference path only (inference never touches the teacher); document the pseudo-label
  step as optional with a config flag off in the rerun config; pin `requirements.txt` to exact commits and run
  the "fresh clone → predict on 50 dev images" test Saturday 09:00, not Sunday.

**S6. Adaptive use of the dev leaderboard risks burning the daily quota and overfitting 5,261 images.**
- Claim: 20 submissions/UTC day (repo-facts:82); plan keeps 3 for the last 90 min (plan:68).
- Why it fails: dev is scored — every look is a tuning signal, and with pseudo-labeled dev in training the
  dev score is mildly self-referential; 3 people × casual resubmits can burn 20 before Saturday's final window.
- Fix: one named submitter; a rule that dev submissions carry a hypothesis ("arm X vs Y", logged in reports/);
  keep ≥5 in reserve after 01:00 reset, not 3.

## MINOR

**M1. Gate times are unstated for the fallback switch.** Add: Fri 22:00 go/no-go (see timeline below); Sat 09:00
freeze; Sat 14:00 select-check. (plan §6 has times but no explicit no-go criteria).

**M2. `kaggle/final_run.sh` defaults `DATA=data/raw` (cwd-relative) and needs `DEV_PRED` set; under pressure
someone will run it from the wrong directory.** Fix: absolute paths or `cd "$(dirname "$0")/.."` at the top.

**M3. Option-letter priors are baked in.** Fixed class→letter order (prompts.py:6-55) means letter "A" is
`full_product`/`none`/`none` — the model can learn letter-frequency priors. Fine while train and inference share
the mapping (they do), but any second opinion (heads arm) uses a different parameterization; stacking must align
on probabilities, never letters (galaxus-improvement-research.md §7). Also freeze the mapping across ablation
arms or per-arm comparisons confound letter effects with truncation effects.

**M4. Identical images across train/dev (logos, placeholders; data README via digest §6) make holdout/dev
estimates slightly optimistic vs final.** One line in the report; no fix available, do not chase.

**M5. Smoke test skips context dropout and OCR** (smoke_train.py:37 uses `full_text(r)` default) — the two
planned robustness levers are untested by the only running code. Add both flags to the smoke before the cloud
run.

**M6. "MODE short vs full" is marked "ablate" (prompts.py:59) but is exactly the kind of prompt-format choice
that must be frozen before the ablation table, or arms differ in tokens AND format simultaneously.** Freeze
short for all arms (it was chosen for the budget), note as limitation.

**M7. Qwen-reference "thinking block" and version-pin gotchas don't carry over, but the fork's equivalent
(conversation template + `add_generation_prompt`) is invoked per image (smoke_train.py:39) — render the prefix
once per image and reuse, not per question, if isolated branches are ever used.**

## (a) Top-5 changes now

1. **Stop trusting the laptop run.** It is at 13 GiB peak on a 12 GB card → CUDA sysmem spilling; every timing
   from it is garbage. Port the smoke to L40S bf16 (not 4-bit), batch ≥4, MODE="short", 384px; measure
   steady-state s/it and end-to-end img/s on 200 dev images. Everything else (ablation table, epochs, seeds)
   is decided by those two numbers.
2. **Make layouts identical**: v1 inference = same single-sequence layout as training; park the shared-prefix
   fork until the isolated-branch ablation justifies a retrain (B2).
3. **Move readout-position construction into `full_text()`** and delete the scan-and-assert (S1) — 1 h, removes
   the likeliest Saturday-night crash.
4. **Submit the floor Friday night** (majority-class via kaggle/baseline_submission.sh) and set the go/no-go at
   Fri 22:00: if holdout macro F1 of the best trained artifact < ~0.82, demote LoRA-B to "keep training
   overnight" and promote heads-A/OCR-hybrid to entry (B3).
5. **Shrink the ablation table to 5 arms × 1 epoch** with holdout ≥1,500 images, 2-3 seeds only for ref+winner,
   pre-registered ≥2 pt detectability (S2 + B1). Truncation decision by mean+cost only.

## (b) Minimal-viable-path timeline (CET) with go/no-go checkpoints

- **Fri 20:00** — L40S smoke: steady-state s/it (bf16, batch 4, short, 384px) + img/s on 200 dev images.
  **G1: s/it ≤ 1.5 s and img/s ≥ 3 else re-scope to shorter seq/512→384px/heads.**
- **Fri 22:00** — full data smoke (500 imgs, 200 steps): loss ↓, holdout F1 of letters readout on 300 held-out
  images. Floor submission live (majority class). **G2: loss falling and pipeline validated else pivot to
  heads-A as entry.**
- **Fri 24:00 → Sat 06:00** — reference run T32@512-short, 1 epoch, r16 (≈3-5 h). OCR+pseudo passes run
  in parallel on other hardware. Label-error job off the ref checkpoint.
- **Sat 07:00** — holdout score of ref run. **G3: macro F1 ≥ 0.82 → it's the entry; 0.75-0.82 → enter it but
  keep heads as co-entry; <0.75 → heads/OCR entry, LoRA continues in background.**
- **Sat 09:00** — timed dry run on dev on the reporting GPU (the number for the report). **G4: ≥2 img/s with
  headroom ≥2×; else strip options text (shorter blocks) or drop to 384px-only inference.**
- **Sat 11:00** — best-of arms submitted to dev once (calibrated). Freeze weights, publish, fresh-clone rerun
  test on 50 images.
- **Sat 13:00** — passphrase; `final_run.sh` with chunked checkpointed inference; 13:50 latest inference done.
- **Sat 14:00** — **G5: named human confirms the submission is SELECTED in the Kaggle UI**; 14:15 upload
  deadline honored; DM label-error CSV.
- Cut order if behind: pseudo-labels → T24/384 arms → OCR re-run → label-error polish. Never cut: floor
  submission, dry run, select step.
