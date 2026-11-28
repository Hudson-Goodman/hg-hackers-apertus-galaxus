#!/usr/bin/env bash
# GPU ablation sequence for the Jevified Apertus-v1.5-8B classifier. Run from the repository root, one stage at a time:
#
#   bash src/run_ablations.sh setup         # deps, HF login check, data, features, splits
#   bash src/run_ablations.sh run0          # benchmark_apertus.py: internals, fp32 tokenizer, 256/384/512 speed+VRAM (~15 min)
#   bash src/run_ablations.sh smoke         # 10 optimizer steps end to end on the GPU (~5 min)
#   bash src/run_ablations.sh codes         # cache Emu3.5 codes for train (+mirrors) at $SIZE (once per size)
#   bash src/run_ablations.sh aux           # cache DINOv2 soft tokens ($AUX_ENCODER, $AUX_TOKENS) for train+dev (+mirrors), ~1-2 min
#   bash src/run_ablations.sh run1          # baseline: masked CE, no CV/OCR, no mirroring
#   bash src/run_ablations.sh run2          # logit-adjusted loss with rare repeats 0 vs 200 (priors = effective epoch counts)
#   bash src/run_ablations.sh run3          # + CV border stats + OCR prompt lines (and 384+OCR vs 512 if s512 codes exist)
#   bash src/run_ablations.sh run3b_dinov2  # Pareto: 256px vs 384px, both + DINOv2 (17 tok) + CV/OCR, plus end-to-end speed
#   bash src/run_ablations.sh run4          # + smart mirroring (flip-TTA scored at the end of training) + no-metadata check
#   bash src/run_ablations.sh heads         # head registry: $HEADS with --semantic-head-init on the run3 config
#   bash src/run_ablations.sh extras        # guideline system prompt; human labels of non-relevant cells (weight 0.5)
#   bash src/run_ablations.sh ensemble      # blend $ENSEMBLE_RUNS (ours and/or the teammate's val logits) + calibrate the blend
#   bash src/run_ablations.sh oof           # optional: folds 1-4 with the best config, for label-error mining (4x cost)
#   bash src/run_ablations.sh errors        # mine suspected label errors from all available out-of-fold logits
#   bash src/run_ablations.sh distill       # optional: teacher logits (dev + train) of $TEACHER_RUN, then a KD student run
#   bash src/run_ablations.sh run5          # final: all train folds (+ optional label overrides / dev pseudo-labels)
#   bash src/run_ablations.sh predict-dev   # dev submission (dry run of Saturday's pipeline, timed)
#   bash src/run_ablations.sh predict-final # after 13:00 on 28 Nov: decrypt + predict final + merge with dev
#   bash src/run_ablations.sh tta-gate      # optional: flip-TTA relevance gate on vs off for $GATE_RUN (cached val)
#   bash src/run_ablations.sh flags         # print how BEST_FLAGS is split into arguments (one per line)
#
# Every training run appends a row to $GALAXUS_WORK_DIR/ablations.{jsonl,md} (file-locked). Knobs: SIZE, EPOCHS (1 = fast
# Fold-0 screening; use 2-3 on bigger GPUs), BATCH_SIZE / GRAD_ACCUM (default 4 x 4), GRAD_CKPT (0 = no gradient
# checkpointing: +38% speed, 80+ GB GPUs), BEST_LOSS, BEST_FLAGS, AUX_ENCODER, AUX_TOKENS, HEADS, ENSEMBLE_RUNS,
# FINAL_RUN, OCR_GPU (1 = predict.py --ocr-gpu), ORIENT_PARQUET (orient_*.parquet files for predict, space-separated),
# RUN2_REPEATS, RUN3B_SIZES. BEST_FLAGS may carry JSON:
# BEST_FLAGS='--head-kwargs {"mixer_dim": 512}'. Flip-TTA skips images whose perspective is confidently not scored
# (predict.py --tta-relevance-gate, on by default).
# Multi-GPU pods: run `codes` (and `aux`) ONCE first, then one stage per GPU in parallel, e.g.
#   CUDA_VISIBLE_DEVICES=0 bash src/run_ablations.sh run3 > $RUNS/../log_run3.txt 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 bash src/run_ablations.sh run4 > $RUNS/../log_run4.txt 2>&1 &
# Each run writes only its own $RUNS/<run name>; cache saves are atomic and ensure_codes is locked.
set -euo pipefail

export GALAXUS_DATA_DIR="${GALAXUS_DATA_DIR:-$PWD/../hackapertus-galaxus}"
export GALAXUS_WORK_DIR="${GALAXUS_WORK_DIR:-$PWD/../work}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export TOKENIZERS_PARALLELISM=false
PY="${PY:-python}"
SIZE="${SIZE:-384}"            # pick 256 / 384 / 512 from Run 0 (speed/VRAM) and run3b (accuracy)
EPOCHS="${EPOCHS:-1}"          # lean Fold-0 screening on the L40S; EPOCHS=2 or 3 on an H100 / overnight
FINAL_EPOCHS="${FINAL_EPOCHS:-3}"
BEST_LOSS="${BEST_LOSS:-logit_adjusted}"   # set from Run 2
AUX_ENCODER="${AUX_ENCODER:-facebook/dinov2-with-registers-base}"
AUX_TOKENS="${AUX_TOKENS:-17}"
HEADS="${HEADS:-cross_dim cosine linear}"
WORKERS="${WORKERS:-6}"
BATCH_SIZE="${BATCH_SIZE:-4}"   # examples per forward pass; BATCH_SIZE x GRAD_ACCUM = examples per optimizer step (16)
GRAD_ACCUM="${GRAD_ACCUM:-4}"
GRAD_CKPT="${GRAD_CKPT:-1}"     # 0 = --no-gradient-checkpointing: +38% train speed at 256px (Run 0), but 37 GB at bs 4 (H100/H200 only)
RUNS="$GALAXUS_WORK_DIR/runs"
GC_ARGS=()
[ "$GRAD_CKPT" = "0" ] && GC_ARGS+=(--no-gradient-checkpointing)
TRAIN_OPTS=(--batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --workers "$WORKERS" ${GC_ARGS[@]+"${GC_ARGS[@]}"})
COMMON=(--image-size "$SIZE" --epochs "$EPOCHS" "${TRAIN_OPTS[@]}")
PREDICT_EXTRA=()
[ "${OCR_GPU:-0}" = "1" ] && PREDICT_EXTRA+=(--ocr-gpu)
if [ -n "${ORIENT_PARQUET:-}" ]; then   # orientation values for uncached images (checkpoints trained with the hint)
  read -r -a ORIENT_FILES <<< "$ORIENT_PARQUET"
  PREDICT_EXTRA+=(--orient-parquet "${ORIENT_FILES[@]}")
fi
# BEST_FLAGS -> BEST_ARGS, split by src/flags.py (shlex rules + JSON values kept whole); never expanded unquoted
BEST_ARGS=()
if [ -n "${BEST_FLAGS:-}" ]; then
  "$PY" -m src.flags > /dev/null   # fails loudly (set -e) on unbalanced brackets or quotes
  while IFS= read -r -d '' arg; do BEST_ARGS+=("$arg"); done < <("$PY" -m src.flags)
fi

# calibrate a run on its flip-TTA validation logits when they exist (what predict --flip-tta produces), else plain
calibrate_run() {
  local dir="$RUNS/$1"
  local logits="$dir/val_logits.npz"
  [ -f "$dir/val_logits_tta.npz" ] && logits="$dir/val_logits_tta.npz"
  "$PY" -m src.calibrate --logits "$logits" --out "$dir/calibration.json"
}

ensure_codes() {  # $1 = image size. Locked: parallel runs (one per GPU) build each size's cache once, not concurrently
  mkdir -p "$GALAXUS_WORK_DIR/codes"
  (
    if command -v flock > /dev/null; then flock 9; fi
    [ -f "$GALAXUS_WORK_DIR/codes/s$1_train.npz" ] || "$PY" -m src.vision_codes --parts train --image-size "$1" --mirror all --batch-size 16 --workers "$WORKERS"
  ) 9> "$GALAXUS_WORK_DIR/codes/.s$1.lock"
}

stage="${1:-help}"
case "$stage" in
  setup)
    [ "${SKIP_PIP:-0}" = "1" ] || pip install -r requirements-gpu.txt   # SKIP_PIP=1: done by src/hf_pod_setup.sh
    "$PY" -c "from huggingface_hub import get_token; assert get_token(), 'run: hf auth login (Apertus 1.5 is gated: accept its terms on the model page first)'"
    if [ ! -f "$GALAXUS_DATA_DIR/train.csv" ]; then
      mkdir -p "$GALAXUS_DATA_DIR"
      kaggle competitions download -c hackapertus-galaxus -p "$GALAXUS_DATA_DIR"
      (cd "$GALAXUS_DATA_DIR" && unzip -q hackapertus-galaxus.zip && rm hackapertus-galaxus.zip)
    fi
    sha256sum "$GALAXUS_DATA_DIR/final_encrypted.bin"   # expect 4b37a260c9fcc0325e8ee43ec5db1519dea7ff6ced0d918fb691c1c563506465
    mkdir -p "$GALAXUS_WORK_DIR"
    # Features: copy features_train.parquet / features_dev.parquet from the laptop (scp into $GALAXUS_WORK_DIR) or recompute:
    [ -f "$GALAXUS_WORK_DIR/features_train.parquet" ] || "$PY" -m src.features --parts train dev --workers "$(nproc)"
    "$PY" -m src.splits     # deterministic (seed 42): identical to the local splits.json
    ;;

  run0)
    "$PY" -m src.benchmark_apertus --sizes 256 384 512 --batch-sizes 1 4 8 16
    ;;

  smoke)
    "$PY" -m src.train --fold 0 --image-size "$SIZE" --limit-train 64 --limit-val 64 --max-steps 10 --eval-every 5 \
      --batch-size "$BATCH_SIZE" --grad-accum 1 --workers 2 ${GC_ARGS[@]+"${GC_ARGS[@]}"} --run-name "smoke_s$SIZE"
    ;;

  codes)
    "$PY" -m src.vision_codes --parts train --image-size "$SIZE" --mirror all --batch-size 16 --workers "$WORKERS"
    ;;

  aux)
    "$PY" -m src.aux_cache --parts train dev --aux-encoder "$AUX_ENCODER" --aux-tokens "$AUX_TOKENS" --mirror all \
      --batch-size 64 --workers "$WORKERS"
    ;;

  run1)
    "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss ce --no-cv-features --no-ocr --no-mirror-aug \
      --run-name "r1_baseline_ce_s$SIZE"
    calibrate_run "r1_baseline_ce_s$SIZE"
    ;;

  run2)
    # logit adjustment with and without rare-class repeats; both use the effective per-epoch class counts as prior
    for repeat in ${RUN2_REPEATS:-0 200}; do   # RUN2_REPEATS=200: one arm only (budget)
      "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss logit_adjusted --rare-repeat-target "$repeat" \
        --no-cv-features --no-ocr --no-mirror-aug --run-name "r2_logit_adjusted_rep${repeat}_s$SIZE"
      calibrate_run "r2_logit_adjusted_rep${repeat}_s$SIZE"
    done
    if [ "${RUN2_WEIGHTED_CE:-0}" = "1" ]; then
      "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss weighted_ce --no-cv-features --no-ocr --no-mirror-aug --run-name "r2_weighted_ce_s$SIZE"
      calibrate_run "r2_weighted_ce_s$SIZE"
    fi
    ;;

  run3)
    "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss "$BEST_LOSS" --use-cv-features --use-ocr --no-mirror-aug \
      --run-name "r3_${BEST_LOSS}_cv_ocr_s$SIZE"
    calibrate_run "r3_${BEST_LOSS}_cv_ocr_s$SIZE"
    # 384px + OCR vs 512px without OCR (does cheap OCR replace pixels?); needs `SIZE=512 bash src/run_ablations.sh codes`
    if [ -f "$GALAXUS_WORK_DIR/codes/s512_train.npz" ]; then
      "$PY" -m src.train --fold 0 --image-size 512 --epochs "$EPOCHS" "${TRAIN_OPTS[@]}" \
        --loss "$BEST_LOSS" --use-cv-features --no-ocr --no-mirror-aug --run-name "r3_${BEST_LOSS}_cv_noocr_s512"
      calibrate_run "r3_${BEST_LOSS}_cv_noocr_s512"
    fi
    ;;

  run3b_dinov2)
    # Headline speed/accuracy Pareto check: 256px (~278 image tokens, Qwen-equivalent) vs 384px (~607), both with
    # DINOv2 spatial soft tokens + CV/OCR. Accuracy from Fold 0, speed from an uncached end-to-end predict on 512 val images.
    for size in ${RUN3B_SIZES:-256 384}; do   # RUN3B_SIZES=256: skip the 384 arm (budget)
      ensure_codes "$size"
      run="r3b_${BEST_LOSS}_dino${AUX_TOKENS}_cv_ocr_s$size"
      "$PY" -m src.train --fold 0 --image-size "$size" --epochs "$EPOCHS" "${TRAIN_OPTS[@]}" \
        --loss "$BEST_LOSS" --use-cv-features --use-ocr --no-mirror-aug --aux-encoder "$AUX_ENCODER" --aux-tokens "$AUX_TOKENS" \
        --run-name "$run"
      calibrate_run "$run"
      "$PY" -m src.predict --checkpoint "$RUNS/$run/best" --part val --limit 512 --flip-tta --tta-threshold 0.9 \
        --workers "$WORKERS" --out-dir "$RUNS/$run/speed_val512" ${PREDICT_EXTRA[@]+"${PREDICT_EXTRA[@]}"}
    done
    grep -h -E '"(images_per_s|tta_images|tta_skipped_irrelevant|image_decodes)"' "$RUNS"/r3b_*/speed_val512/val_report.json 2>/dev/null || true
    ;;

  run4)
    "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss "$BEST_LOSS" --use-cv-features --use-ocr --mirror-aug --mirror-mode lr \
      ${BEST_ARGS[@]+"${BEST_ARGS[@]}"} --run-name "r4_${BEST_LOSS}_cv_ocr_mirror_s$SIZE"
    calibrate_run "r4_${BEST_LOSS}_cv_ocr_mirror_s$SIZE"
    # robustness: the same checkpoint without any catalog metadata (production context can be missing)
    "$PY" -m src.predict --checkpoint "$RUNS/r4_${BEST_LOSS}_cv_ocr_mirror_s$SIZE/best" --part val --use-caches --drop-metadata
    ;;

  heads)
    # the run3 config with each head type and the semantic LM-head init (compare against r3_* in ablations.md)
    for head in $HEADS; do
      "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss "$BEST_LOSS" --use-cv-features --use-ocr --no-mirror-aug \
        --head-type "$head" --semantic-head-init --run-name "r6_head_${head}_sem_s$SIZE"
      calibrate_run "r6_head_${head}_sem_s$SIZE"
    done
    ;;

  extras)
    # guideline system prompt (~290 tokens: +~35% sequence length at 384px) and human labels of non-relevant cells
    "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss "$BEST_LOSS" --use-cv-features --use-ocr --no-mirror-aug \
      --system-prompt guideline --run-name "r6_prompt_guideline_s$SIZE"
    calibrate_run "r6_prompt_guideline_s$SIZE"
    "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss "$BEST_LOSS" --use-cv-features --use-ocr --no-mirror-aug \
      --include-irrelevant-human --irrelevant-weight 0.5 --run-name "r6_irrel05_s$SIZE"
    calibrate_run "r6_irrel05_s$SIZE"
    ;;

  ensemble)
    # ENSEMBLE_RUNS: run names under $RUNS (their val_logits_tta.npz or val_logits.npz) and/or paths to teammate .npz files
    read -r -a members <<< "${ENSEMBLE_RUNS:-r3b_${BEST_LOSS}_dino${AUX_TOKENS}_cv_ocr_s256 r3b_${BEST_LOSS}_dino${AUX_TOKENS}_cv_ocr_s384}"
    files=()
    for member in "${members[@]}"; do
      if [ -f "$member" ]; then files+=("$member")
      elif [ -f "$RUNS/$member/val_logits_tta.npz" ]; then files+=("$RUNS/$member/val_logits_tta.npz")
      else files+=("$RUNS/$member/val_logits.npz"); fi
    done
    name="${ENSEMBLE_NAME:-ens_$(date +%H%M%S)}"
    "$PY" -m src.ensemble --part val --logits "${files[@]}" --mode "${ENSEMBLE_MODE:-prob}" \
      --out "$GALAXUS_WORK_DIR/ensembles/$name/val_logits.npz"
    "$PY" -m src.calibrate --logits "$GALAXUS_WORK_DIR/ensembles/$name/val_logits.npz"
    echo "dev blend: python -m src.ensemble --part dev --logits <member dev_logits.npz ...> --calibration $GALAXUS_WORK_DIR/ensembles/$name/calibration.json --out $GALAXUS_WORK_DIR/ensembles/$name/dev_logits.npz"
    ;;

  oof)
    for fold in 1 2 3 4; do
      "$PY" -m src.train --fold "$fold" "${COMMON[@]}" --loss "$BEST_LOSS" --use-cv-features --use-ocr --mirror-aug \
        ${BEST_ARGS[@]+"${BEST_ARGS[@]}"} --run-name "oof_fold${fold}_s$SIZE"
    done
    ;;

  errors)
    "$PY" -m src.mine_label_errors --logits "$RUNS/r4_*_s$SIZE/val_logits.npz" "$RUNS/oof_fold*_s$SIZE/val_logits.npz" --top 400
    echo "review $GALAXUS_WORK_DIR/review_errors.html, mark verified rows, then: $PY -m src.mine_label_errors --finalize"
    ;;

  distill)
    # Teacher = a Fold-0 checkpoint (trained on folds 1-4 only, so the Fold-0 score stays clean). Its logits on dev
    # (unlabelled) and on train (KD applies only to cells without a human target) become soft targets for a student.
    TEACHER_RUN="${TEACHER_RUN:-r4_${BEST_LOSS}_cv_ocr_mirror_s$SIZE}"
    teacher="$RUNS/$TEACHER_RUN/best"
    "$PY" -m src.predict --checkpoint "$teacher" --part dev --use-caches --flip-tta --workers "$WORKERS" --out-dir "$RUNS/$TEACHER_RUN/teacher"
    "$PY" -m src.predict --checkpoint "$teacher" --part train --use-caches --flip-tta --workers "$WORKERS" --out-dir "$RUNS/$TEACHER_RUN/teacher"
    "$PY" -m src.train --fold 0 "${COMMON[@]}" --loss "$BEST_LOSS" --use-cv-features --use-ocr --mirror-aug ${BEST_ARGS[@]+"${BEST_ARGS[@]}"} \
      --soft-targets-npz "$RUNS/$TEACHER_RUN/teacher/train_logits.npz" "$RUNS/$TEACHER_RUN/teacher/dev_logits.npz" \
      --distill-alpha "${DISTILL_ALPHA:-0.5}" --distill-temp "${DISTILL_TEMP:-2}" --run-name "r7_kd_from_${TEACHER_RUN}"
    calibrate_run "r7_kd_from_${TEACHER_RUN}"
    ;;

  run5)
    EXTRA=()
    [ -f "$GALAXUS_WORK_DIR/label_overrides.csv" ] && EXTRA+=(--label-overrides-csv "$GALAXUS_WORK_DIR/label_overrides.csv")
    [ -f "$GALAXUS_WORK_DIR/pseudo_dev.csv" ] && EXTRA+=(--extra-pseudo-csv "$GALAXUS_WORK_DIR/pseudo_dev.csv")
    "$PY" -m src.train --fold all --image-size "$SIZE" --epochs "$FINAL_EPOCHS" "${TRAIN_OPTS[@]}" \
      --loss "$BEST_LOSS" --use-cv-features --use-ocr --mirror-aug ${BEST_ARGS[@]+"${BEST_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} --run-name "final_s$SIZE"
    ;;

  predict-dev)
    FINAL_RUN="${FINAL_RUN:-final_s$SIZE}"
    CALIBRATION="${CALIBRATION:-$RUNS/r4_${BEST_LOSS}_cv_ocr_mirror_s$SIZE/calibration.json}"
    "$PY" -m src.predict --checkpoint "$RUNS/$FINAL_RUN/best" --part dev --calibration "$CALIBRATION" --flip-tta --tta-threshold 0.9 \
      --workers "$WORKERS" ${PREDICT_EXTRA[@]+"${PREDICT_EXTRA[@]}"}
    ;;

  predict-final)
    FINAL_RUN="${FINAL_RUN:-final_s$SIZE}"
    CALIBRATION="${CALIBRATION:-$RUNS/r4_${BEST_LOSS}_cv_ocr_mirror_s$SIZE/calibration.json}"
    if [ ! -f "$GALAXUS_DATA_DIR/final/final.csv" ]; then
      read -r -s -p "passphrase of the final images (never stored): " PASSPHRASE; echo
      # the passphrase goes through stdin: never on a command line, in a file or in the repository
      printf '%s' "$PASSPHRASE" | "$PY" -c "import py7zr,sys; py7zr.SevenZipFile(sys.argv[1], password=sys.stdin.read()).extractall(sys.argv[2])" \
        "$GALAXUS_DATA_DIR/final_encrypted.bin" "$GALAXUS_DATA_DIR/final"
      unset PASSPHRASE
      [ -f "$GALAXUS_DATA_DIR/final/final.csv" ] || { echo "final.csv not at $GALAXUS_DATA_DIR/final/final.csv: check the archive layout"; exit 1; }
    fi
    "$PY" -m src.predict --checkpoint "$RUNS/$FINAL_RUN/best" --part final --calibration "$CALIBRATION" --flip-tta --tta-threshold 0.9 \
      --workers "$WORKERS" ${PREDICT_EXTRA[@]+"${PREDICT_EXTRA[@]}"}
    ;;

  tta-gate)
    # the relevance gate's cost/benefit on Fold 0 (cached codes, so this measures TTA counts and scores, not speed)
    GATE_RUN="${GATE_RUN:-r4_${BEST_LOSS}_cv_ocr_mirror_s$SIZE}"
    for gate in tta-relevance-gate no-tta-relevance-gate; do
      "$PY" -m src.predict --checkpoint "$RUNS/$GATE_RUN/best" --part val --use-caches --flip-tta --tta-threshold 0.9 \
        --"$gate" --workers "$WORKERS" --out-dir "$RUNS/$GATE_RUN/gate_$gate"
    done
    grep -h -E '"(tta_images|tta_skipped_irrelevant|f1_macro|overall)"' "$RUNS/$GATE_RUN"/gate_*/val_report.json || true
    ;;

  flags)
    for arg in ${BEST_ARGS[@]+"${BEST_ARGS[@]}"}; do printf '%s\n' "$arg"; done
    ;;

  *)
    sed -n '2,36p' "$0"
    ;;
esac
