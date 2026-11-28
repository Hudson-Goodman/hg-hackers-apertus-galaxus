#!/usr/bin/env bash
# One-time setup of the Kaggle + 7z tooling (run on codegott, the cloud box, or locally).
# The Kaggle token is read from $KAGGLE_API_TOKEN_FILE (default ~/.kaggle/access_token); never print it.
set -euo pipefail
pip install --quiet kaggle py7zr pandas scikit-learn
mkdir -p ~/.kaggle
if [ -n "${KAGGLE_API_TOKEN_FILE:-}" ] && [ -f "$KAGGLE_API_TOKEN_FILE" ]; then
  install -m 600 "$KAGGLE_API_TOKEN_FILE" ~/.kaggle/access_token
fi
[ -f ~/.kaggle/access_token ] || { echo "no ~/.kaggle/access_token"; exit 1; }
chmod 600 ~/.kaggle/access_token
kaggle competitions list -s hackapertus | head -3
