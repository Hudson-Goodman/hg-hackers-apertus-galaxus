#!/usr/bin/env bash
# Example calls to the live Galaxus classifier (private HF Space Ogno/galaxus-live, 1x L40S).
# Every call computes everything live for that one image: GPU OCR + image stats, Orient Anything V2, Apertus 8B + LoRA
# + pointer head (run pmb6). Nothing is cached between calls.
#
# Auth: the Space is private, so every call needs a read token of the Ogno HF account:
#   export HF_TOKEN=hf_...      (never commit the token)
# The Space sleeps after 1 h without calls; waking it reloads the 16 GB model (several minutes): call /health early.
#
# usage: bash example_call.sh frame.png
set -euo pipefail
: "${HF_TOKEN:?export HF_TOKEN=<read token of the Ogno account>}"
URL=https://ogno-galaxus-live.hf.space
IMG="${1:?usage: example_call.sh <image.png|jpg>}"

# 1. Health: is the model loaded? Also lists the classes of every question.
curl -s -H "Authorization: Bearer $HF_TOKEN" "$URL/health"; echo

# 2. Score one image (multipart). The product fields are optional catalogue context the model also reads.
curl -s -H "Authorization: Bearer $HF_TOKEN" \
  -F image=@"$IMG" \
  -F product_title="Wireless computer mouse" \
  -F brand="Logitech" \
  -F product_type="Mouse" \
  -F category="PC & Notebook" \
  -F subcategory="Mice" \
  "$URL/predict"; echo

# 2b. The same with the raw image as the request body (context as query parameters).
curl -s -H "Authorization: Bearer $HF_TOKEN" -H "Content-Type: image/${IMG##*.}" \
  --data-binary @"$IMG" \
  "$URL/predict?product_title=Wireless%20computer%20mouse&product_type=Mouse"; echo

# Response (per question: label, calibrated probabilities of ALL classes, entropy):
# {
#   "answers": {
#     "perspective": {
#       "answer": "front_angle_left", "confidence": 0.71,
#       "entropy": 0.98, "entropy_norm": 0.43, "unsure": false,      # entropy_norm: 0 certain .. 1 uniform; unsure if >= 0.5
#       "top": [["front_angle_left", 0.71], ["left_side", 0.17], ["front_head_on", 0.06]],
#       "probabilities": {"front_head_on": 0.06, "front_angle_left": 0.71, ...}
#     },
#     "subject": {...}, "background": {...}, "individuals": {...}, "text_classification": {...}, "text_language": {...}
#   },
#   "temperature_scaled": true,             # softmax(logits / T_question), T fitted on our holdout
#   "ms": {"decode": .., "cv_ocr": .., "queue": .., "orient_v2_and_apertus": .., "total": ..},
#   "ocr": {"boxes": 1, "text": "..."},
#   "image_size": [w, h]
# }
# (numbers above illustrate the format only)
#
# For video: send a frame, wait for its answer, then send the newest frame (or keep 2 requests in flight: the server
# OCRs one image while the model scores the other).
