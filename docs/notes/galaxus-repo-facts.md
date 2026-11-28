# Galaxus challenge: facts from the official repo

Source: https://github.com/HackApertus/zurich-galaxus (read on 27 Nov 2026, latest commit 8c2b8a0 of 26 Nov 2026).
Files read: `README.md`, `challenge_description.md`, `FAQ.md`, `technical_report.md`, `reference/finetune_qwen35_reference.ipynb` (incl. its run outputs).
Not readable without joining Kaggle: `labeling_guideline.md/.pdf`, `metric.py`, the data itself.

## Task and scoring
- Classify every product image into one class per dimension, 41 classes in 6 dimensions: subject 13, background 3, perspective 10, individuals 2, text_classification 6, text_language 7.
- Score = macro F1 per dimension, averaged over the six. Only human labels count, and only in "relevant" cells (rules in `challenge_description.md`, section "Which cells are scored"). The classes counted are every class in the labels plus every valid class you predict, so predicting a class that never occurs costs you.
- Organisers also look at weighted F1 and per-dimension scores, because frequent classes are most of the shop's images.
- Product context (title, product type, brand, category, subcategory) comes with each image, but may be missing or poor in production: the method should work without it too.

## Assessment weights
| Part | Weight |
|---|---|
| Performance on the final images (counted in groups against the baselines) | about 30% |
| Innovation: how far beyond training longer | 20% |
| Speed and resource usage: images/s, memory, cost per 100,000 images | 20% |
| Insights: clear evidence of what mattered and what did not | 15% |
| Code quality and practicality | 15% |

- Performance groups: better than finetuned Qwen 3.5 9B / between Gemini 3.8 Flash and Qwen 3.5 9B / below Gemini 3.8 Flash. A few tenths of a percent are not decisive. The groups use the final-image scores of Qwen 3.5 9B and Gemini 3.8 Flash, published with the private leaderboard.
- Bonus: very good perspective scores, and a list of suspected label errors in `train.csv` (csv with columns `image_id, dimension, label, suggested_label`, sent by DM to the Galaxus hosts on Discord by 14:30 Saturday, never committed).
- In close cases they prefer the solution that is practical for Galaxus to adopt.

## Baselines (dev score = mean macro F1 over six dimensions)
| Model | Dev score |
|---|---|
| Production recipe: finetuned Qwen 3.5 9B, trained without dev and final images | 0.917 |
| Gemini 4 Argon, zero-shot, production prompt | 0.834 |
| Gemini 3.8 Flash, zero-shot, production prompt | 0.806 |

## Data (from the reference notebook's outputs)
- Kaggle download is about 5.3 GB (the notebook says 5.8 GB). Files: `README.md`, `train.csv`, `train_images/`, `dev.csv`, `dev_images/`, `final_encrypted.bin`, `labeling_guideline.md`, `labeling_guideline.pdf`, `metric.py`, `sample_submission.csv`.
- **train 11,276 images, dev 5,261 images, final 5,292 images** (the final images are encrypted; the passphrase is released Saturday 13:00).
- The reference holds out 600 train images (378 products) for a local score, split by `product_id` so that images of one product never sit in both train and holdout.
- Columns per image: `image_id`, `image_path`, `product_id`, `product_title`, `brand`, `product_type`, `category`, `subcategory`, plus the six dimension labels and per dimension `<dim>_source` (`human` or `model` prelabel) and `<dim>_relevant` (false where the dimension is not scored). `dev.csv` and `final.csv` have the product columns without labels.
- Human labels in train (out of 11,276 images): subject 10,975; background 9,409; perspective 7,704; individuals 9,340; text_classification 10,171; **text_language only 5,290**. The rest are unchecked model prelabels (about a fifth of all cells). Perspective has 3,572 prelabels, text_language 5,986.
- Transparent PNGs must be composited onto white. A plain `convert("RGB")` turns them black.
- Class distributions are not printed in the repo: compute them from `train.csv` (the pitch says classes are unbalanced).

## Reference recipe (Qwen 3.5 9B, Unsloth)
- bf16 LoRA on language and vision layers, `target_modules="all-linear"`, rank 32, alpha 32, dropout 0. Trainable 101,956,608 of 9,511,770,352 parameters (1.07%).
- AdamW 8-bit, cosine schedule, warmup 5%, weight decay 0.01. Learning rate 2e-4 for language, 5e-5 for the vision tower. Batch 4 x 4 accumulation = 16, 3 epochs.
- Images scaled to about 512 x 512 pixels (aspect kept, sides multiples of 32), JPEG quality 92: at most 306 vision tokens, median sequence length 640 (limit 2048).
- Answer = JSON with the six dimensions in a fixed order. Loss on human-labelled class values only (prelabel class values masked, keys and punctuation stay in the loss).
- Rare-class repeats (up to 3 per epoch, aiming at about 200 per class) and mirrored copies for left/right perspectives with the label swapped, only for images without text. 11,276 images + 1,196 repeats + 1,834 mirrored = 14,306 rows per epoch, 2,685 steps.
- Hardware and cost of their run: one H100 80 GB, 73 minutes of training, 38.2 GB peak. Merged model about 18 GB, adapters about 200 MB.
- Prediction: vLLM 0.26.0, greedy decoding, JSON schema constrained (`max_tokens=120`), thinking off, prefix caching, `max_num_seqs=256`. **About 28.7 images/s** on the same H100 for dev + final (10,553 images).
- Local holdout (600 images), reference notebook with its own short prompt:

| Dimension | F1 macro | F1 weighted |
|---|---|---|
| subject | 0.875 | 0.927 |
| background | 0.911 | 0.967 |
| perspective | 0.859 | 0.880 |
| individuals | 0.989 | 0.998 |
| text_classification | 0.842 | 0.970 |
| text_language | 0.916 | 0.940 |
| overall | 0.899 | 0.951 |

  Weakest classes: text_classification/certification_seal 0.67 (n=2), subject/accessories 0.69 (n=17), perspective/top_down 0.71 (n=30), subject/multiview 0.71 (n=7), text_classification/other 0.75 (n=18), subject/multipack_trade_unit 0.77 (n=8), text_classification/promotional_text 0.78 (n=10). The notebook says the leaderboard score differs by a few points from the holdout.
- Qwen-specific gotchas that do not carry over directly: the think block must be closed in the prediction prompt; Qwen makes one vision token per 32 x 32 pixels; versions are pinned (transformers 5.23.0 for training, 5.22.2 for vLLM).

## Rules
- Apertus v1.5 (8B or 70B), also finetuned or adapted, performs the classification. Apertus may run self-hosted or through the Hack Apertus inference API.
- Runtime: only Apertus and, for supporting tasks, other open-weights models (e.g. image encoder, OCR). No closed models or proprietary AI APIs at runtime.
- Development: any tools and models, including closed ones and coding assistants, e.g. for training targets. Pseudo-labels on the unlabeled dev images are allowed. Other data is allowed if available to all participants on equal terms.
- Not allowed: labeling dev or final images by hand; looking products up in the Galaxus shop or by reverse image search (Kaggle rules, Section B(6)); training or tuning on the final images (inference only).
- Train labels may be cleaned, also by hand.
- Deployable on-premises, air-gapped or in a sovereign Swiss cloud. The technical report lists every model used.
- The competition data is for this hackathon only: no commercial use, no passing it on (also not to other teams), delete it afterwards. Code and weights are open source under the Hack Apertus T&C. The repo and published weights never contain image files, csv files, labels or the passphrase.
- A few competition images may be shown in the pitch, deck, demo video and technical report.
- If unsure whether a design still counts as "Apertus classifying": ask on Discord before building (explicit advice in the FAQ).

## Timeline (CET)
| When | What |
|---|---|
| Fri 27 Nov, 09:00 | Challenge pitches |
| Fri 27 Nov, 10:30 | Deep dive with the matched teams |
| After the deep dive | Join Kaggle via the link from the deep dive and accept the rules. Form the Kaggle team (max 5, named like the Hack Apertus team) before the first submission. Download the data, check the SHA-256 of `final_encrypted.bin`, and test that `7z x final_encrypted.bin` asks for a passphrase (Mac: `7zz`) |
| During the hack | Dev predictions to the public leaderboard, 20 submissions per UTC day |
| Sat 28 Nov, 01:00 | The new day's 20 submissions start (UTC day), so keep some for the last 90 minutes |
| Sat 28 Nov, 13:00 | Passphrase published on Discord and the Kaggle Discussion tab. Run inference on the final images (5,292 images: about 45 minutes at 2 images/s) |
| Sat 28 Nov, 14:15 | Upload the final file and **select** it for the final ranking (Kaggle must score it first; with nothing selected, Kaggle takes the best public score, which may carry constant answers) |
| Sat 28 Nov, 14:30 | Deadline: Kaggle submission and sprintd project |
| Sat 28 Nov, 15:00 | Team pitches: 7 minutes + 2 minutes questions. Top 2 go to the Zurich Finals at 18:30 |

## Submission file
- One row per dev and final image, header `image_id,subject,background,perspective,individuals,text_classification,text_language`.
- Class names exactly as in the guideline, and `none` lowercase (a capital `None` is read as empty). No empty cells and no unknown class names, or Kaggle rejects the file.
- Before 13:00 Saturday keep the final rows as in `sample_submission.csv`. After 13:00 upload one file with dev and final rows. The dev rows must be present and valid, but do not change the final score.
- If Kaggle is down: send the file by DM to the Galaxus hosts on Discord before 14:30.
- Upload with `kaggle competitions submit -c hackapertus-galaxus -f submission.csv -m "..."`.

## What to hand in by 14:30 Saturday
1. The selected Kaggle submission.
2. On sprintd: public repo from the template, demo video (max 2 min), pitch deck (max 10 slides, pdf), technical report (max 6 pages, pdf, named `TeamName_Report.pdf` in the repo root).
3. Section 7 of `technical_report.md`: Kaggle team name and public score, macro F1 per dimension on your own validation split, what mattered (ablations welcome), every model used with version and role, resources (GPU, VRAM, batch size, images/s, estimated cost of 100,000 images per day), the commit and the revision of the published weights.
4. Weights published (e.g. on Hugging Face) by 14:30, named by revision. If Apertus is used unchanged, the commit is enough. They may rerun any team's code on the final images from that commit and those weights; a score that does not reproduce within its performance group may be disqualified (Kaggle rules, Section B(7)).
5. README or report section 6 explains setup, training and inference with pinned dependencies, configs and seeds.
6. Template env vars: `LLM_NAME`, `LLM_BASE_URL`, `LLM_API_KEY`. License: CC-BY-4.0 for the report, Apache-2.0 for the repo.

## Compute
- Each member: $10 Hugging Face coupon (sprintd Perks tab). On top, up to $20 of Hugging Face compute per team (team lead joins the Hack Apertus organisation on Hugging Face; one pool for all teams). Kaggle notebooks: 30 GPU hours per week per account. An L40S on Hugging Face costs about $1.80/h.
- Apertus v1.5 on Hugging Face is gated: log in and accept the terms before downloading. A Hugging Face account is required.
- Inference API: CSCS via Keera gateway, `https://gateway.keera.ch/api/v1`, models `apertus-v1-5-8b`, `-8b-thinking`, `-70b`, `-70b-thinking` (personal code on sprintd after check-in).

## Contacts and places
- Questions only in the Galaxus challenge channel on the Hack Apertus Discord (the Galaxus hosts' Discord names are pinned there; they are on site 27 and 28 Nov).
- Kaggle: competition `hackapertus-galaxus` (data, leaderboard, rules, discussion).
- Resources and Tools: https://hackapertus.notion.site/zurich-resources-tools

## Open questions
- Exact class distributions and the guideline definitions (read `labeling_guideline.md` after joining Kaggle).
- Does Keera accept image inputs for Apertus 1.5, and is image-input serving (vLLM/SGLang) usable? The research found `transformers` v5.24.x as the only publicly proven path.
- Does a hybrid with open-weights heads (SigLIP2, OCR) still count as "Apertus classifying"? Ask on Discord.
