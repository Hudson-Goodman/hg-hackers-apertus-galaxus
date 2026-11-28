#!/usr/bin/env bash
# submit.sh submission.csv "message"   -> validates, submits, prints the newest submissions.
set -euo pipefail
F="${1:?csv}"; MSG="${2:-submission}"; DATA="${DATA:-data/raw}"
python "$(dirname "$0")/validate_submission.py" "$F" "$DATA"
kaggle competitions submit -c hackapertus-galaxus -f "$F" -m "$MSG"
sleep 20
kaggle competitions submissions -c hackapertus-galaxus | head -6
