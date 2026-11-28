#!/usr/bin/env bash
# Download + unzip the competition data into $DATA (default ./data/raw) and verify the encrypted final archive.
set -euo pipefail
DATA="${DATA:-data/raw}"
mkdir -p "$DATA"
if [ ! -f "$DATA/train.csv" ]; then
  kaggle competitions download -c hackapertus-galaxus -p "$DATA"
  python -m zipfile -e "$DATA/hackapertus-galaxus.zip" "$DATA"   # unzip may be missing
fi
EXPECT=4b37a260c9fcc0325e8ee43ec5db1519dea7ff6ced0d918fb691c1c563506465
GOT=$(sha256sum "$DATA/final_encrypted.bin" | cut -d' ' -f1)
[ "$GOT" = "$EXPECT" ] && echo "final_encrypted.bin SHA-256 OK" || { echo "SHA-256 MISMATCH: $GOT"; exit 1; }
