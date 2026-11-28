#!/usr/bin/env bash
# codegott, Sat 13:00 (only with the user's go): decrypt the final images (PASSPHRASE exported in this shell, never on the
# command line), build features_final.parquet (OCR, 14 workers, ~25 min) and put it in the PRIVATE bucket inputs/ for the
# waiting HF predict job (PART=final WAIT_FEATS=1 launch_pred.sh ...).
set -euo pipefail
: "${PASSPHRASE:?export PASSPHRASE first}"
G=~/galaxus; DATA=$G/data/raw; FIN=$G/final; WORK=$G/work-integ; PY=$G/.venv-fork/bin/python
mkdir -p $FIN
[ -n "$(find $FIN -name final.csv | head -1)" ] || $PY -c "import os, py7zr, sys; py7zr.SevenZipFile(sys.argv[1], password=os.environ[\"PASSPHRASE\"]).extractall(sys.argv[2])" $DATA/final_encrypted.bin $FIN
CSV=$(find $FIN -name final.csv | head -1); echo "final csv $CSV: $(ls $(dirname $CSV)/final_images | wc -l) images"
[ -e $DATA/final ] || ln -s "$(dirname $CSV)" $DATA/final
S=$(date +%s); (cd $G/integ && GALAXUS_DATA_DIR=$DATA GALAXUS_WORK_DIR=$WORK $PY -m src.features --parts final)
echo "features: $(( $(date +%s) - S )) s"
HF_TOKEN=$(tr -d "[:space:]" < $G/.hf_job_token) $G/.venv-fork/bin/hf buckets cp $WORK/features_final.parquet hf://buckets/Ogno/galaxus-work/inputs/features_final.parquet
echo "features_final.parquet -> bucket inputs/ (private)"
