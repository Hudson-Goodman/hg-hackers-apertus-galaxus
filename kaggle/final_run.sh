#!/usr/bin/env bash
# Saturday 28 Nov, from 13:00 CET. Reads the passphrase from the PASSPHRASE env var (never put it on the command line,
# in the repo or in logs), extracts the final images, precomputes the prompt features, runs inference, merges with the
# dev predictions, validates and submits.
#
#   export PASSPHRASE='...'          # from Discord / Kaggle Discussion tab
#   RUN=runs/<best> TAG=ep0 DEV_PRED=out/dev_pred.csv \
#   PREDICT_ARGS='--head pointer --mask --features_parquet $FEATS_DIR/features_final.parquet' \
#     bash kaggle/final_run.sh
#
# Default PREDICT_CMD = galaxus/src/galaxus/train.py --predict with RUN/TAG/PREDICT_ARGS; override PREDICT_CMD for anything
# else. It must write a CSV: image_id + six dimension columns. {images} {csv} {out} are substituted.
# PREDICT_ARGS must repeat the training flags of RUN (head, mask, features, orient cues + --orient_live).
# FEATURES=1 (default) builds features_final.parquet first (OCR ~0.5 s/img on CPU, parallel; never inline in predict).
# Timeline: inference ~45 min at 2 img/s -> submit by 14:15, SELECT the submission on Kaggle (web UI) before 14:30.
set -euo pipefail
: "${PASSPHRASE:?export PASSPHRASE first}"; : "${DEV_PRED:?set DEV_PRED (dev predictions csv)}"
K="$(cd "$(dirname "$0")" && pwd)"; REPO="$(dirname "$K")"
# WORK must be OUTSIDE the repo (src.paths refuses a work dir inside git, after the whole OCR pass)
DATA="$(cd "${DATA:-data/raw}" && pwd)"; WORK="${WORK:-$(dirname "$REPO")/work}"; mkdir -p "$WORK"; WORK="$(cd "$WORK" && pwd)"
case "$WORK/" in "$REPO"/*) echo "WORK=$WORK is inside the repo; set WORK outside it" >&2; exit 1;; esac
FEATS_DIR="${FEATS_DIR:-$WORK/features}"; FEATURES="${FEATURES:-1}"
mkdir -p "$WORK/final" "$FEATS_DIR" out
if [ ! -f "$WORK/final/final.csv" ] && [ -z "$(find "$WORK/final" -name final.csv | head -1)" ]; then
  python - <<PY
import os, py7zr
with py7zr.SevenZipFile("$DATA/final_encrypted.bin", password=os.environ["PASSPHRASE"]) as a:
    a.extractall("$WORK/final")
PY
fi
CSV=$(find "$WORK/final" -name final.csv | head -1); IMG=$(dirname "$CSV")/final_images
echo "final csv: $CSV  images: $IMG  ($(($(wc -l <"$CSV")-1)) rows)"
if [ "$FEATURES" = 1 ] && [ ! -f "$FEATS_DIR/features_final.parquet" ]; then
  # src.paths.read_part("final") looks for <GALAXUS_DATA_DIR>/final/final.csv
  [ -e "$DATA/final" ] || ln -s "$(cd "$(dirname "$CSV")" && pwd)" "$DATA/final"
  S=$(date +%s); (cd "$REPO" && GALAXUS_DATA_DIR="$(cd "$DATA" && pwd)" GALAXUS_WORK_DIR="$(cd "$FEATS_DIR" && pwd)" python -m src.features --parts final)
  echo "features: $(( $(date +%s) - S )) s -> $FEATS_DIR/features_final.parquet"
fi
OUT=out/final_pred.csv
if [ -z "${PREDICT_CMD:-}" ]; then
  : "${RUN:?set RUN (trained run dir) or PREDICT_CMD}"; TAG="${TAG:-ep0}"
  PREDICT_CMD="python $REPO/galaxus/src/galaxus/train.py --root $DATA/ --load $RUN --tag $TAG --epochs 1 --out $RUN/final_predict ${PREDICT_ARGS:-} --predict {csv} --images {images} --pred_out {out}"
fi
CMD="${PREDICT_CMD//\{images\}/$IMG}"; CMD="${CMD//\{csv\}/$CSV}"; CMD="${CMD//\{out\}/$OUT}"; CMD="${CMD//\$FEATS_DIR/$FEATS_DIR}"
echo "predict: $CMD"
START=$(date +%s); eval "$CMD"; END=$(date +%s)
N=$(($(wc -l <"$OUT")-1)); echo "inference: $N images in $((END-START)) s = $(python -c "print(round($N/max(1,$END-$START),2))") img/s"
grep -h "PREDICT done\|features missing for\|ORIENT predict" "${RUN:-.}/final_predict/log.txt" 2>/dev/null | tail -3 || true  # check the fallback counts
python "$K/make_submission.py" --data "$DATA" --out out/submission_final.csv "$DEV_PRED" "$OUT"
python "$K/validate_submission.py" out/submission_final.csv "$DATA"
bash "$K/submit.sh" out/submission_final.csv "final $(date -u +%H:%M)Z"
echo "NOW: open the competition > My Submissions and SELECT out/submission_final.csv for the final ranking (before 14:30)."
