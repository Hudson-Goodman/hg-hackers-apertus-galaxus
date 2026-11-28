# Kaggle scripts (competition `hackapertus-galaxus`)

| Script | Purpose |
| --- | --- |
| `setup.sh` | install kaggle/py7zr, place the token (`KAGGLE_API_TOKEN_FILE=...`) |
| `download_data.sh` | download + unzip + SHA-256 check of `final_encrypted.bin` |
| `localscore.py` | official `metric.py` on any labelled split of train.csv (human + relevant cells only) |
| `validate_submission.py` | Kaggle's checks locally (columns, exact class names, no empty cells, ids vs template) |
| `make_submission.py` | merge prediction CSVs into the template order; fill holes with train majority class |
| `submit.sh` | validate, submit, show last submissions |
| `baseline_submission.sh` | majority-class pipeline test |
| `final_run.sh` | Saturday: decrypt, infer, merge, validate, submit, time img/s |

Rules to remember: 20 submissions per UTC day (resets 01:00 CET); class names exact, `none` lowercase, read CSVs with
`keep_default_na=False`; before 13:00 keep final rows from the template; **select** the final submission in the Kaggle
UI (the CLI cannot) by 14:15-14:30; no data, labels or passphrase in the repo.
