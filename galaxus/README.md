# Apertus as a Jev-style decision model (Hack Apertus x Galaxus)

Product-image classification for the Digitec Galaxus challenge (six dimensions, 41 classes, score = mean macro F1 over
the dimensions). Apertus v1.5 8B does the classifying; it is turned into a decision model: instead of generating text,
it scores a fixed set of options at one readout position and is trained with cross-entropy over those options only.
The recipe follows Visual-Jev / Oumi's "How to Build a Decision Model Like Jev", with a pointer head in the style of Kev
and bev-train.

## How it works

- **One sequence per image, six question blocks** (subject, background, perspective, individuals, text_classification,
  text_language). Each block lists its options as `- class (short hint)` lines and ends with `Answer:`. See `prompts.py`.
- **Backbone:** Apertus 1.5 8B in 4-bit NF4, LoRA (r=16) on attention and MLP projections, batch size 1, gradient
  accumulation 8, 256 px images.
- **Readout (`--head`):**
  - `letters` (default): LM-head logits of the option letters at the `Answer:` colon.
  - `pointer`: score of option k is a bilinear form between the hidden state at the `Answer:` colon (decision) and the
    hidden state at the end of option k's line (choice), computed in fp32. Optional gated fusion of image statistics
    (`--feat`, gate initialised to 0, so it starts as the no-feature model).
- **Attention layout (`--mask`, needs `--head pointer`):** the prefix (image, product context) is causal. Within a
  block, every option sees the prefix and its own question but not its sibling options, and all options start at the
  same position id. The readout token sees its whole block. Blocks do not see each other. So a block computes what it
  would in a sequence of its own, and option order cannot matter. `python train.py --selftest` checks this numerically:
  block-alone relative error 4.5 %, reversed option order 2.3 %, unmasked control about 79 %.
- **Training details:** loss only on cells with a human label that are marked relevant; repeat-factor sampling;
  15 % context dropout; product-grouped holdout (400 images); LR warmup then linear decay.

## Results (holdout of 400 images, single seed, 1 epoch on 2,400 training images, laptop RTX 4080, 12 GB)

| dimension | letters (r1) | pointer + mask (pm2) |
|---|---|---|
| subject | 0.644 | 0.701 |
| background | 0.879 | 0.932 |
| perspective | 0.298 | 0.406 |
| individuals | 0.968 | 0.979 |
| text_classification | 0.653 | 0.662 |
| text_language | 0.451 | 0.581 |
| **mean macro F1** | **0.649** | **0.710** |

Speed of this early laptop run was 1.74-1.84 img/s. These are historical laptop numbers; the shipped model (pmb6:
0.853 on the 2,371-image holdout, 4.4-4.5 img/s eval and 3.39 img/s end to end on an L40S) is documented with its
logs in `runs/README.md`.
Pointer and mask were changed together, so the gain is not attributed to either one alone. A per-class logit bias
(`posthoc.py`) showed no gain under a 2-fold cross-check on 400 images and is not used. These numbers are directional,
not a final score.

## Files

| path | content |
|---|---|
| `galaxus/src/galaxus/train.py` | training, evaluation, `--selftest`, and prediction (`--predict`) |
| `galaxus/src/galaxus/prompts.py` | question blocks, option text, readout positions, input sanitising |
| `galaxus/src/galaxus/posthoc.py` | per-dimension logit-adjustment fit with cross-check |
| `galaxus/src/galaxus/smoke_train.py`, `train_r1_letters_backup.py` | early smoke test and the letters-arm backup |
| `kaggle/` | download, local scoring, submission merge and validation, final-run script |
| `docs/notes/galaxus-*.md`, `docs/notes/jev-research.md`, `docs/notes/oumi-jev-article-notes.md` | plan, review, strategy and research notes |

## Usage

Requires the swiss-ai transformers fork, `peft`, `bitsandbytes`, a CUDA GPU, and the challenge data. Paths in
`train.py` default to the development machine (`/home/codegott/galaxus/...`); override with `--root` and `--out`.

```bash
# train the pm2 configuration (pointer head + mask, 1 epoch)
python train.py --head pointer --mask --head_lr 2e-4 --ntrain 2400 --nhold 400 --epochs 1 --out runs/pm2

# evaluate a saved run on the holdout (also saves logits)
python train.py --head pointer --mask --nhold 400 --load runs/pm2 --tag ep0 --eval_only --out runs/pm2eval

# predict a CSV (image_id, image_path, product_title, ...); writes the six-dimension submission format
python train.py --head pointer --mask --load runs/pm2 --tag ep0 \
    --predict data/raw/dev.csv --images data/raw/dev_images --pred_out out/dev_pred.csv --out runs/pm2eval

# merge, validate, submit
python kaggle/make_submission.py --data data/raw --out out/submission.csv out/dev_pred.csv
python kaggle/validate_submission.py out/submission.csv data/raw
```

### Shared conventions with the `src/` pipeline (integration flags, all off by default)

```bash
# folds + prompt features from src/ (built once: python -m src.splits; python -m src.features --parts train dev)
python train.py --head pointer --mask --head_lr 2e-4 --epochs 1 --ntrain 2400 \
    --splits $GALAXUS_WORK_DIR/splits.json \
    --features_parquet $GALAXUS_WORK_DIR/features_train.parquet,$GALAXUS_WORK_DIR/features_dev.parquet \
    --bf16 --out runs/x
# orient cue -> prompt-line parquet for src.features --merge-orient
python orient_cue.py to_parquet ../work/cues/train_v2.npz $GALAXUS_WORK_DIR/orient_train.parquet
```

- `--splits` (PR #4): validate on the whole Fold 0 of `src.splits` (2,371 images, 1,444 products), train on folds 1-4.
- `--features_parquet` (PR #4, `preproc_hook.py`): the context block becomes `src.features.format_user_prompt` (catalog +
  image facts + OCR with language hint); `--ctx_drop` then drops only catalog fields; the formatter is saved in the run
  dir and reused on `--load`. `--mirror_aug` mirrors left/right-perspective training images.
- `--bf16` and `--model` (PR #3): bf16 weights on the L40S, vision tokenizer kept float32 and asserted.
- Every evaluation writes `val_logits_<tag>.npz` and every `--predict` writes `<csv stem>_logits.npz` next to
  `--pred_out` (`src.calibrate.save_logits` format: all images, sorted class order, ready for `python -m src.ensemble`).
- `kaggle/final_run.sh` builds `features_final.parquet`, then runs `train.py --predict` (`RUN`, `TAG`, `PREDICT_ARGS`).

Run from `galaxus/src/galaxus` (or set `PYTHONPATH`) so `import prompts` resolves. Do not use `prepare_model_for_kbit_training`:
it upcasts embeddings and the LM head to fp32 and spills a 12 GB card.

## Status and open items

- Done on GPU (see `runs/README.md`): full dev prediction (pdev6, 5,261 images, 3.39 img/s on an L40S), training with
  the OCR/feature prompt (`--features_parquet`), the folds and bf16 (pmb4-pmb6), live endpoint (`live/`).
- Not done: the layer-truncation ablation and the `--feat` arm. The higher-resolution recipe from PR #8 (384 px, r32)
  has only been smoke-tested on an A100, not trained.
- Final run: passphrase on Sat 28 Nov 13:00 CET, upload and select the submission on Kaggle by 14:15, deadline 14:30.
  The Kaggle CLI cannot select the final submission; it has to be done in the web UI.
- Model weights have to be published before the deadline; they are not in this repository.
