# Running Training & Inference on Hugging Face Jobs

Guide for running both tracks (`src/` Jevified pipeline and `galaxus/` LoRA + pointer model) on Hugging Face GPU Jobs (`l40sx1`, ~$1.80/h = $0.03/min).

> **Important:** HF Job disks are **ephemeral** (wiped when a job ends) and Jobs **bill every minute they are running**, even when idle. Always persist outputs (`persist` or `hf upload`) and cancel interactive jobs as soon as you finish. Never push competition data, caches, or tokens to public repos.

---

## 1. One-Time Prerequisites (Laptop)

1. **Accept gated model terms** for [swiss-ai/Apertus-v1.5-8B](https://huggingface.co/swiss-ai/Apertus-v1.5-8B) (instant auto-approval).
2. **Authenticate HF CLI** (`huggingface-hub==1.33.0`) with a **write** token that has Jobs/Buckets billing access:
   ```bash
   hf auth login
   hf auth whoami
   ```
3. **Prepare secrets in your shell** (never commit or pass literally on the CLI):
   ```bash
   export HF_TOKEN=$(python -c "from huggingface_hub import get_token; print(get_token())")
   export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)   # Kaggle API token (chmod 600)
   ```
4. **(For interactive `--ssh` pods)** Register an SSH public key in your Hugging Face account settings (`~/.ssh/hf_jobs.pub`).
5. **(For Track 1 / Bucket workflow)** Create a **private** HF Bucket and upload the repo snapshot plus precomputed `inputs/` (`features_train.parquet`, `features_dev.parquet`, `splits.json`):
   ```bash
   export BUCKET=<hf-user>/galaxus-work
   hf buckets create "$BUCKET" --private
   # Sync clean repo (exclude .git and any local outputs)
   hf buckets sync . "hf://buckets/$BUCKET/code" --exclude ".git/**" --exclude ".pytest_cache/**"
   # Upload canonical precomputed features & folds once (saves ~1.5h CPU OCR per job)
   hf buckets cp ../work/features_train.parquet "hf://buckets/$BUCKET/inputs/features_train.parquet"
   hf buckets cp ../work/features_dev.parquet   "hf://buckets/$BUCKET/inputs/features_dev.parquet"
   hf buckets cp ../work/splits.json            "hf://buckets/$BUCKET/inputs/splits.json"
   ```

---

## 2. Option A — Track 1 (`src/`) Interactive SSH Pod (`src/hf_pod_setup.sh`)

`src/hf_pod_setup.sh` bootstraps a `python:3.12` HF Job with `tmux`, `libgl1` (needed by OpenCV/RapidOCR), `requirements-gpu.txt`, automatic CUDA 12.6 fallback if the host driver is too old for `torch 2.15+cu132`, and bucket sync (`work/` first, then `inputs/` last so canonical parquets win).

### Launch & connect

```bash
export BUCKET=<hf-user>/galaxus-work
hf jobs run --flavor l40sx1 --timeout 5h --ssh --detach --name galaxus-gpu \
  -e BUCKET="$BUCKET" --secrets HF_TOKEN --secrets KAGGLE_API_TOKEN \
  python:3.12 bash -c 'pip install -q huggingface-hub==1.33.0 && hf buckets sync hf://buckets/$BUCKET/code $HOME/galaxus/code && bash $HOME/galaxus/code/src/hf_pod_setup.sh; sleep infinity'
```

*(Add `-e OCR_GPU=1` to swap `onnxruntime` → `onnxruntime-gpu==1.32.0` for `predict.py --ocr-gpu`.)*

Wait ~5 min for `"pod ready"`, then connect:

```bash
hf jobs ps
hf jobs logs <job_id>
hf jobs ssh -i ~/.ssh/hf_jobs <job_id>
```

### Inside the pod

```bash
tmux new -s g                     # survives SSH drops (reattach: tmux attach -t g)
source ~/galaxus/env.sh           # sets GALAXUS_DATA_DIR, GALAXUS_WORK_DIR, RUNS, WORKERS=6, SKIP_PIP=1, persist()

# Download competition data once (verify SHA-256) & run stages
bash src/run_ablations.sh setup
SIZE=256 bash src/run_ablations.sh codes
SIZE=256 bash src/run_ablations.sh run3
persist                           # pushes $GALAXUS_WORK_DIR -> hf://buckets/$BUCKET/work
```

You can also run Track 2 (`galaxus/src/galaxus/train.py`) inside this same pod using the exact same `$GALAXUS_DATA_DIR`, `$GALAXUS_WORK_DIR/splits.json`, and `$GALAXUS_WORK_DIR/features_*.parquet`:

```bash
cd galaxus/src/galaxus
python train.py --head pointer --mask --bf16 --area_resize --head_lr 2e-4 \
  --root "$GALAXUS_DATA_DIR/" --splits "$GALAXUS_WORK_DIR/splits.json" \
  --features_parquet "$GALAXUS_WORK_DIR/features_train.parquet,$GALAXUS_WORK_DIR/features_dev.parquet" \
  --ntrain 9505 --epochs 2 --save_every 2000 --out "$RUNS/pm2_full"
persist
```

**When finished (from laptop):**

```bash
hf jobs cancel <job_id>           # stops billing immediately
hf jobs ps                        # confirm "No running jobs"
```

---

## 3. Option B — Self-Terminating Batch HF Job (Zero Idle Spend)

For unattended runs, pass a chained script instead of `sleep infinity` so the job terminates automatically as soon as the chain finishes (or hits an inner deadline that leaves time for a final `persist`):

```bash
hf jobs run --flavor l40sx1 --timeout 150m --ssh --detach --name galaxus-batch \
  -e BUCKET="$BUCKET" -e HF_XET_HIGH_PERFORMANCE=1 \
  --secrets HF_TOKEN --secrets KAGGLE_API_TOKEN \
  python:3.12 bash -c '
set -euo pipefail
pip install -q huggingface-hub==1.33.0
hf buckets sync "hf://buckets/$BUCKET/code" "$HOME/galaxus/code" > /dev/null
bash "$HOME/galaxus/code/src/hf_pod_setup.sh"
source "$HOME/galaxus/env.sh"
trap "persist || persist || true" EXIT
bash src/run_ablations.sh setup
SIZE=256 bash src/run_ablations.sh codes && persist
SIZE=256 bash src/run_ablations.sh run3 && persist
'
```

*(Verified on `l40sx1`: full Stage 1 — setup, `run0`, smoke, 256 px code cache, DINOv2 aux cache, 1-epoch `run1`, and uncached `predict-dev` — completed in 116 min for ~$3.48 at 98.8% GPU utilisation.)*

---

## 4. Option C — Track 2 (`galaxus/train.py`) via `hf/train_job.sh`

`hf/train_job.sh` clones the GitHub repo directly inside the HF Job, downloads Kaggle data, computes `splits.json`, and uploads `runs/$RUN` (including `--save_every` restart checkpoints) to a **private** HF model repo every 10 minutes and on exit:

```bash
export GH_TOKEN=<github-pat-with-repo-read>
hf jobs run --flavor l40sx1 --timeout 8h \
  --secrets HF_TOKEN --secrets GH_TOKEN --secrets KAGGLE_API_TOKEN \
  -e OUT_REPO=<hf-user>/galaxus-runs -e RUN=pm2_fold0 -e REF=jevify \
  -e TRAIN_ARGS="--head pointer --mask --bf16 --area_resize --head_lr 2e-4 --ntrain 9505 --epochs 2 --save_every 2000" \
  pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel \
  bash -c 'curl -fsSL -H "Authorization: token $GH_TOKEN" https://raw.githubusercontent.com/Hudson-Goodman/apertus-hack-hg/$REF/hf/train_job.sh | bash'
```

- Pass `-e CUES_REPO_FILE=<path-in-OUT_REPO>` to pull a precomputed Orient Anything `.npz` cue file and automatically attach `--orient_cues`.
- To resume from a restart checkpoint, pass `--load <dir> --tag s<step>` in `TRAIN_ARGS`.

---

## 5. Pulling Results & Cost Hygiene

- **Pull runs locally** (without overwriting newer local features):
  ```bash
  hf buckets sync "hf://buckets/$BUCKET/work/runs" ../work/runs
  ```
- **Check running jobs & billing:** `hf jobs ps`, `hf jobs logs <job_id>`, and <https://huggingface.co/settings/billing>.
- **Before the deadline:** publish final model weights (LoRA adapter + heads/pointer) to a public HF repo and record the repo + commit hash in `technical_report.md` §7. Delete any private scratch buckets (`hf buckets delete "$BUCKET"`) containing competition-derived features after the hackathon.
