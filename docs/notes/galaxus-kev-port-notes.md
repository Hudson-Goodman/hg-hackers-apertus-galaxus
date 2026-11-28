# Kev → Apertus 1.5 8B port notes (Galaxus)

Sources on codegott: `~/galaxus/ref/kev/kev/{model,train,data,shared_prefix,calibrate}.py` (upstream, commit 1f04cfa),
`~/galaxus/ref/parlamentsthemen/third_party/kev/{README.md,apertus.patch}`, `technical_report.md`, `scripts/gpu/*.sh`.
Kev = decision model: causal-LM backbone + block-causal multi-question mask + pointer readout, LoRA-trained.

## 1. Kev's exact model

**Serialization markers** (`model.py:9-11`): 5 existing Qwen tokens reused as delimiters, so no new embedding rows:
`<|fim_prefix|>`=`<state>`, `<|fim_middle|>`=`<q>`, `<|box_start|>`=`<opt>`, `<|box_end|>`=`</opt>`,
`<|fim_suffix|>`=`<decide>`. `encode()` (`model.py:87-127`) packs one record as
`[<state> state…]` then per question `[<q> instr <opt> opt </opt> <opt> opt </opt> … <decide>]`. It returns `ids`,
`seg` (0=state, k=question k), `pos` (branch positions restart after the state), `decide_idx[Q]`, `opt_idx[Q][K]`
(index of each `</opt>`, i.e. the last token of each option span), and per-token `opt` (OPT_NONE=-1 for
state/instr, 0..K-1 in-span, OPT_DECIDE=-2; `model.py:84`). Option text is sanitized so users can't forge
delimiters (`user_tokens`, `model.py:78-82`). Optional `option_isolation` makes each option span its own
sub-branch with shared positions → permutation-invariant by construction (`model.py:94-97,117-118,176-183`);
not available on hybrid backbones (`model.py:263`).

**Scoring** (`PointerHead`, `model.py:205-223`): bilinear dot-product between the `<decide>` hidden state and each
option-span's `</opt>` hidden state: `z = (k(h_opts) @ q(h_decide)) * scale`, `q,k = Linear(d, dp)` (dp = head_dim,
default 256), `scale = 1/sqrt(dp)`. Logits [K] per question → softmax → one probability per option.
`temperature` (default 1.0, `model.py:214`) divides logits in eval mode only; fitted post-hoc on dev rows
(`calibrate.py`), never trained; argmax-invariant.

**Loss** (`train.py:41-61 question_loss`): per-question cross-entropy over options (or CE vs a soft target);
optional single modifier: label smoothing, Brier add-on, focal; optional ordinal ranked-probability score for
`score` questions (`ord_w`). `batch_loss` (`train.py:342-365`) sums: mean per-question CE per variant +
`anchor_w` · KL(frozen-base zero-shot ‖ model) per anchored question + `perm_kl` · symmetric KL between two option
orders of the same question (perm_frac 0.3 of eligible records). Loss normalized per source record group
(`train.py:626-627`), grad clip 1.0 (`train.py:503`).

**LoRA config** (`model.py:266-275`): `LoraConfig(task_type="FEATURE_EXTRACTION", r=lora, lora_alpha=2*lora,
lora_dropout=0.05)`; target sets all/dense/attn/qv of `q,k,v,o,gate,up,down_proj` (+ DeltaNet
`in_proj_qkv,z,a,b,out_proj` on hybrids); optional `special_embeddings` trains just the 5 delimiter embedding rows
via `trainable_token_indices`. **Trained**: LoRA adapters + pointer head from scratch (head gets its own lr,
`train.py:376-378,576-578`). **Frozen**: backbone (unless `--full_ft 1`), vision of any multimodal base is n/a
upstream. Backbone loaded without LM head — they never generate (`model.py:251-257`, `AutoModel…model`).

## 2. Shared forward pass across questions

- **Packed form** (attention-only backbones): all questions appended after the state in one sequence; additive
  block-causal mask `branch_mask_batch` (`model.py:159-185`): query i attends j iff `j<=i and (seg[j]==0 or
  seg[j]==seg[i])` — every branch sees the whole state + itself, never another branch; state runs once. Bounded
  by MAX_PACKED 2048 / ROW_PASS_TOKENS 16384 (`model.py:14,23`).
- **Row form** (hybrid/recurrent backbones, or packed >ROW_PASS_TOKENS, `model.py:329-383`): each question is one
  causal row = state + its branch (`rows_of`, `model.py:188-202`); exact equivalent, state recomputed per row;
  serving reuses the state prefix cache instead (`prefix`/`probs_and_prefix`/`probs_with_prefix`,
  `model.py:416-462`).
- **shared_prefix** (`shared_prefix.py`, training on hybrids only): each layer runs a state pass then a branch
  pass reading a functional `Prefix` (keys/values + DeltaNet conv window + recurrent state, `shared_prefix.py:30-71`),
  so cost is state + Σ branches instead of Q·(state+branch); gradients flow back into the state; grad
  checkpointing replays both passes per layer (`shared_prefix.py:125-132`).
- Apertus 1.5 8B is attention-only → the packed form suffices; our 6 questions (~≤13 options) fit trivially.

## 3. Training hyperparameters

Upstream defaults (`train.py` parse_args:371-438): base Qwen3-0.6B-Base, **lr 2e-4** (AdamW, wd 0.01), epochs 1,
batch 1, accum 8, lora 16, head_dim 256, fp32, OneCycleLR pct_start 0.1 (`train.py:588`), context MAX_STATE 384 /
MAX_BRANCH 1024 / MAX_PACKED 2048; augmentation p_none 0.1, p_none_distract 0.12, p_distract 0.15 (`train.py:400-402`);
perm_kl 0.0. parlamentsthemen actually used (`technical_report.md:44-47`, `launch_train.sh:5-7`): **base
`swiss-ai/Apertus-v1.5-8B` (text part), LoRA r 16, lr 5e-5, bf16 weights+autocast, 1 epoch, label smoothing 0.1,
`--max_state 4096` (inputs "truncated to 1,024 tokens" = packed limit), `--length_sort 1`, `--checkpointing`,
--data JSONL of 6,728 records**, on four RTX A6000; adapter 159 MB + head 8 MB on HF `merabro/Apertus-ParlTopics-8B`.
Their questions were **yes/no per topic card** ("Is this a yes/no head", `technical_report.md:46,48`); inference
calibrates with Platt scaling and per-topic thresholds. Checkpoint = adapter + head.pt + tokenizer + meta
(`train.py:550-551,667-668`).

## 4. What apertus.patch changes

`third_party/kev/README.md:5`: upstream commit `1f04cfa`, **only `kev/model.py` changed**, 3 hunks:
1. (`apertus.patch:9-19`) `SPECIAL_APERTUS = ["<|fim_begin|>", "<|fim_hole|>", "<|tool_output_start|>",
   `<|tool_output_end|>", "<|fim_end|>"]`; `specials(tok)` picks it whenever `<|fim_prefix|>` is unknown, cached by
   `id(tok)`.
2. (`apertus.patch:27-33`) `encode()`: uses `specials(tok)`; **prepends `tok.bos_token_id`** (Apertus only; state
   token budget reduced by `len(bos)`); delimiter ids from the Apertus set.
3. (`apertus.patch:41,49-50`) LoRA: `special_embeddings` indices from `specials(tok)`; **targets filtered to
   modules actually present** (`targets = [t for t in targets if t in present]`) — Apertus's block set differs
   (e.g. naming/extra norms), unknown suffixes would otherwise make peft raise.
Gotchas: `id(tok)`-keyed cache (per tokenizer object only); `user_tokens` regex rewrites `<|name|>`→`<¦name¦>` so
the Apertus delimiters stay unforgeable; patch was made for the **text-only** model (`models/apertus-1.5-8b-text`,
`launch_train.sh:6`), not the multimodal wrapper.

## 5. Port plan: images via Apertus1p5ForConditionalGeneration

One record = one product image; **state = image tokens + product context text** (title, product_type, brand,
category, subcategory); **6 questions = 6 dimensions** with 13/3/10/2/6/7 options (exact class names from the
guideline); label = class index; only include the questions whose cell is scored/relevant (`_relevant` columns) —
keeps encode small and `question_loss` happy; unscored submission cells get the dimension prior at serve time
(empty cell = wrong in the metric anyway).

Changes needed:
1. **Load** (`model.py:257`): instantiate `Apertus1p5ForConditionalGeneration` (swiss-ai fork); keep
   `model.language_model` (or `.model.language_model` per fork layout) as the backbone; keep vision tower +
   projector loaded, **always frozen**; take hidden_size from the text config. Bypass `AutoModelForCausalLM`.
2. **Encode** (`model.py:87-127`): state = `[BOS] <state> [image tokens ×N] context-text…`; track image-token
   index ranges in the enc dict; never truncate across an image span (current truncation cuts a flat prefix,
   `model.py:104` — cut text only, or raise ContextOverflow). Image placeholders use a token the tokenizer maps
   via the processor convention; `user_tokens` must never see them.
3. **Forward splice** — all three paths need `inputs_embeds`: embed ids, replace image positions with
   `vision_tower(pixel_values)` → `multi_modal_projector` outputs, then run the decoder with the custom mask:
   packed `hidden_batch` (`model.py:316-324`), rows `_rows_hidden` (`model.py:335-362`), shared-prefix state pass
   (`shared_prefix.py:102`). Positions run straight through image tokens; image tokens are ordinary keys under the
   block-causal mask. Add `pixel_values` (batched, per state owner) to `Variant`/encode plumbing.
4. **LoRA targets** (`model.py:268-274` + patch): keep the patch's `present` filter but **restrict matches to the
   language-model subtree**, else the suffix filter also adapts vision-tower q/k/v/o projections. Exclude
   `multi_modal_projector` and embeddings (except `special_embeddings` delimiter rows, indices from
   `specials(tok)` + verify the fork's embed module name is still `embed_tokens`).
5. **Attention backend** (`model.py:253`): Apertus 8B is attention-only → sdpa on CUDA with the 4-D additive
   block-causal mask, as upstream; no DeltaNet/`Prefix` machinery needed, drop `is_hybrid` special-casing.
6. **Context budget**: image tokens inflate the state; raise `--max_state` like parlamentsthemen did (4096,
   `launch_train.sh:6`); `training_context` (`model.py:31-38`) grows branch/packed limits with it. Verify the
   fork's vision token count per image fits (e.g. ~N hundred tokens); MAX_PACKED grows accordingly.
7. **Hyperparameters to start**: parlamentsthemen's recipe — LoRA r16, lr 5e-5, bf16, 1 epoch, label smoothing
   0.1, `--length_sort 1`, `--checkpointing 1`; head_dim 256; CE per dimension-question. Consider `--head_lr`
   > lr since the head trains from scratch.
8. **Calibration**: fit `head.temperature` **per dimension** (6 temperatures) on dev rows via
   `metrics.fit_temperature` (`calibrate.py:28-44` does one temperature per workload; extend to per-question-key),
   not Platt — the metric is macro-F1 per dimension, and temperature preserves argmax.
9. **Metric coupling** (`metric.py`): macro-F1 punishes predicted-but-unlabeled classes (F1=0 class injected) →
   consider masking the softmax to a shortlist per dimension (e.g. drop placeholder/energy_label/bottom_up unless
   confident) — but only after a raw baseline; argmax over all classes first.
10. **Verify parity** upstream-style: rows vs packed equivalence test, and an embeds-vs-processor check (processor
    text-only path vs our manual splice) on a tiny image set.

Risk list: fork attr names (`language_model` vs `model`), vision-token count/positions convention, image-token id
colliding with `user_tokens` sanitization, BOS handling duplication (patch adds BOS; processor may too), and
`trainable_token_indices` support in the fork's peft version.
