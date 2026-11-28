# Preprocessing drop-in contract (for a separate trainer)

Inputs live outside git: `GALAXUS_DATA_DIR` (Kaggle data), `GALAXUS_WORK_DIR` (`splits.json`, `features_{train,dev}.parquet`;
also in the team bucket under `inputs/`). Add this repo to `PYTHONPATH` and `pip install -r requirements.txt` (adds `lingua-language-detector`).

**1. Same folds.** Validate on Fold 0 like every run here (5 product-grouped folds, rare-class balanced):

```python
from src.paths import read_part; from src.splits import load_splits
train = read_part("train")                                   # strings + absolute image_file column
fold = train["product_id"].map(load_splits()["product_fold"])
val, trn = train[fold == 0], train[fold != 0]
```

**2. Same prompt text** (product context + CV line + OCR line with the language hint, keyword flags, energy-label bars, objects):

```python
from src.features import load_features, format_user_prompt, extract_features, mirror_features
feats = load_features("train").to_dict("index")              # cached CV + OCR, keyed by image_id (dev: "dev")
text = format_user_prompt(row, feats[row["image_id"]])       # row: a train.csv record (dict)
mirrored = format_user_prompt(row, mirror_features(feats[row["image_id"]]))  # prompt of the horizontal-flip copy
# new images at inference (final): the same columns, from one decode (CV ~13 ms, OCR ~0.4-1 s per image on CPU)
feats_new = extract_features(path)                           # == the cache for train/dev images (tested)
```

Deterministic; median 177 Apertus tokens, `DEFAULT_MAX_TEXT_TOKENS = 320` covers p99. `drop_metadata=True` (or a set of fields)
leaves catalog fields out, and a dropped brand never reaches the OCR filters.

**3. Same pixels** (what the Apertus vision tokenizer sees):
```python
from src.image_prep import load_rgb, prepare_rgb, opaque_rgb_on_white, resize_native_aspect
rgb, info = load_rgb(path)                                   # = opaque_rgb_on_white(Image.open(path)) + size/alpha facts
pixels = prepare_rgb(rgb, 256, mirrored=False)               # = resize_native_aspect(rgb, 256): area ~256^2, sides % 16
```

**4. Calibrate / blend any model's logits.** `.npz` with `image_ids` + one `logits_<dimension>` (N x classes, sorted
`src.constants.CLASSES[dim]` order) per dimension, as `src.calibrate.save_logits` writes them:
```bash
python -m src.calibrate --logits his/val_logits.npz                         # Fold-0 OOF -> his/calibration.json
python -m src.ensemble --part val --logits his/val_logits.npz ours/val_logits.npz   # -> <work>/ensembles/<blend>/
python -m src.calibrate --logits <work>/ensembles/<blend>/val_logits.npz    # calibration of the blend
python -m src.ensemble --part dev --logits his/dev_logits.npz ours/dev_logits.npz \
    --calibration <work>/ensembles/<blend>/calibration.json                # validated submission.csv
```
Plugging a head into `src/train.py` directly instead: `docs/HEAD_INTERFACE.md`.

**5. Optional orientation signal (Orient Anything) for `perspective`.** Deliver `orient_{train,dev,final}.parquet`:
`image_id` (str), `orient_azimuth` (deg, any convention, stored mod 360), `orient_polar` (deg, [-90, 90]),
`orient_rotation` (deg, optional), `orient_conf` (0-1, e.g. front-facing confidence / has_front); optionally
the same four with a `_mirror` suffix (the model run on the horizontally flipped image). Missing images: no row or NaN.
```bash
python -m src.features --merge-orient <work>/orient_train.parquet --parts train --dry-run  # report only
python -m src.features --merge-orient <work>/orient_train.parquet <work>/orient_dev.parquet --parts train dev
```
- The report (`<work>/orient_diagnostics.md`) gives the circular mean azimuth and polar/conf medians per perspective class,
  the mirror check (`mirror(front_angle_left) ~ front_angle_right`, `left_side` vs `right_side`, head-on on the 0/180 axis)
  and the 5-fold probe delta on perspective. Fix the convention before training if it says "NOT consistent".
- **Why a prompt hint, not rules:** Galaxus defines the front per product type (kettle spout, shoe toe, screen side,
  mouse buttons), and a generic 3D model's "front" will often disagree. `Orientation hint: azimuth 315 deg, polar 12 deg,
  conf 0.87` (22 Apertus tokens) lets Apertus learn when to trust it, together with the pixels and the product type.
- Mirroring negates the azimuth and the rotation, or uses the `_mirror` columns (`mirror_features`, tested). An
  unmirrored azimuth on a flipped image would teach left as right.
- `train.py` turns the line on automatically with the CV line when the train features carry orient values (`--no-use-orient`
  for the A/B) and records `include_orient` in `jev_config.json`. Older checkpoints never get it.
- At runtime, pass `predict.py --orient-parquet orient_final.parquet`: Orient Anything runs on the final images before
  predict (GPU, ~10-15 ms per image; relevance-gate it like flip-TTA if needed), and its time counts towards our $/100k.
