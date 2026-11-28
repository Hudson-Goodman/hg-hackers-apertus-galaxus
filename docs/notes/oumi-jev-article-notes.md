# Oumi: "How to Build a Decision Model Like Jev" (notes from fetched article)
Source: https://oumi.ai/blog/how-to-build-a-decision-model-like-jev (Greer, Persons, 2026-10-19). Oumi's best guess at Jev; NO hyperparameters, data, code or ablations in it.

## Core
- Decision model = ordinary LLM that answers by scoring a fixed set of tokens at ONE readout position; no text decoding. Softmax over option tokens only, CE vs correct option.
- Readout = the model's own output-head (LM-head) logits at the option tokens, NOT a probe on the last hidden state. Author found it works better: reuses the output layer, option tokens live in the same space as words.
- Each prompt ends with a special readout token; only logits of option tokens are kept.

## Option tokens
- Letters rejected (only 26, up to 255 options needed, "A" carries pretraining baggage). Use reserved tokens <opt_0>..<opt_254> (spare/unused vocab slots or newly added rows in both embedding and output tables).
- Init: copy letter rows and perturb so they differ; fine-tuning moves them.
- Design choices: (a) tag placed AFTER its option text so under causal attention it can see that option; (b) init from letter rows for a useful prior; (c) shuffle option order to avoid positional bias.
- Yes/No: two reserved tokens. Score: one token per level tied to the level's RANK, CE + ranked-probability-score penalty (distance-aware).
- LoRA or full FT across all layers must learn tag->option mapping (no rank/lr given).

## Calibration
- Temperature scaling per question type, fit on held-out data. T does not change argmax. Fit with the benchmark's actual scoring rule (max-likelihood T can lose points under thresholded rules).
- Check per task, not pooled. Overconfidence grows on long inputs.
- Labels matter more than T: single-best-answer labels teach false certainty; if truth is a probability, train on the probability.

## Serving
- Naive: one sequence per question with prefix caching still scales with question count.
- Tree batching: document/state once, each question a branch in ONE sequence; attention mask lets each branch see state + itself, not siblings; each branch keeps the position ids it would have alone => identical answers to separate sequences. All readouts from one forward pass. ~26x fewer tokens in their example. Single question = ordinary sequence.

## Base-model notes (speculative)
- Jev likely Qwen3.5-35B-A3B with swapped vocab (FVT init for new tokens). Fine-tuning changes behavior more than knowledge, so base choice matters.

## Not covered
LoRA settings, loss beyond CE+RPS, data, any way to add extra non-text inputs, ablations.
