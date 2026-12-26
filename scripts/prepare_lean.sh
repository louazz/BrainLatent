#!/usr/bin/env bash
# Low-disk data preparation: one subject at a time, never storing the 37 GB stimuli file.
#
#   scripts/prepare_lean.sh [SUBJECTS...]          default: 1
#   DATA_ROOT=/mnt/ext/data scripts/prepare_lean.sh 1 2 5 7
#
# For each subject: download its MindEye2 betas + trial tars -> convert to float16 -> delete raw.
# Then: splits, the shared test images only (~0.5 GB), and the CLIP/VAE targets, streaming every
# training image from the NSD server. Every step resumes if interrupted; re-running with more
# subjects adds them (the target cache grows in place).
# Requires that you accepted the NSD Terms and Conditions.
set -euo pipefail
# hf_xet (the Hub's newer transfer backend) stalled on a slow link during testing; plain HTTP works.
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
# Slow links: few parallel files and a long read timeout avoid starved, timed-out downloads.
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
HF_MAX_WORKERS=${HF_MAX_WORKERS:-2}
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
ROOT=${DATA_ROOT:-data}
[ $# -eq 0 ] && set -- 1
SUBJ_LIST=$(IFS=,; echo "$*")
COMMON=(--extra configs/lean.yaml "data.root=$ROOT" "data.subjects=[$SUBJ_LIST]")

free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
mkdir -p "$ROOT"
for s in "$@"; do
  ss=$(printf "%02d" "$s")
  if [ -f "$ROOT/processed/nsd/subj$ss/betas.h5" ]; then echo "subj$ss already processed"; continue; fi
  if [ "$(free_gb "$ROOT")" -lt 4 ]; then echo "less than 4 GB free in $ROOT; stopping" >&2; exit 1; fi
  echo "=== subj$ss: download (~1.9 GB) ==="
  $PY - "$ROOT/raw/mindeyev2" "$ss" "$HF_MAX_WORKERS" <<'PY'
import sys
from huggingface_hub import snapshot_download
out, ss, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
snapshot_download("pscotti/mindeyev2", repo_type="dataset", local_dir=out, max_workers=workers,
                  allow_patterns=["shared1000.npy", f"betas_all_subj{ss}_fp32_renorm.hdf5",
                                  f"wds/subj{ss}/train/*", f"wds/subj{ss}/new_test/*"])
PY
  echo "=== subj$ss: convert to float16, delete raw ==="
  $PY -m brainlatent.data.prepare --steps data "${COMMON[@]}" "data.subjects=[$s]"
done
echo "=== splits ==="
$PY -m brainlatent.data.prepare --steps splits "${COMMON[@]}"
echo "=== test images (shared images only) ==="
$PY -m brainlatent.data.prepare --steps test_images "${COMMON[@]}"
echo "=== CLIP / VAE targets (streams training images) ==="
$PY -m brainlatent.data.cache_targets "${COMMON[@]}" backend.clip_device=cuda  # no UNet loaded: CLIP fits on the GPU
df -h "$ROOT" | tail -1
