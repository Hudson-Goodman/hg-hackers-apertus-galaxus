#!/usr/bin/env bash
# Pipeline smoke test: majority-class submission (also the template for the fallback). Run early to prove the
# Kaggle auth + validator + submit path works. Costs 1 of the 20 daily submissions.
set -euo pipefail
K="$(dirname "$0")"; DATA="${DATA:-data/raw}"
python "$K/make_submission.py" --data "$DATA" --out out_baseline.csv
bash "$K/submit.sh" out_baseline.csv "majority-class pipeline test"
