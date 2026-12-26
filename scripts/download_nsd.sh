#!/usr/bin/env bash
# Download the NSD data used by BrainLatent.
#
# You must have accepted the NSD Terms and Conditions first:
#   https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions
# The MindEye2 release (pscotti/mindeyev2) is a derivative of NSD and is covered by the
# same terms; its Hugging Face repo states no separate licence.
#
# Usage: scripts/download_nsd.sh [DATA_ROOT] [SUBJECTS...]      (default: data 1 2 5 7)
set -euo pipefail
# hf_xet (the Hub's newer transfer backend) stalled on a slow link during testing; plain HTTP works.
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
ROOT="${1:-data}"; shift || true
[ $# -eq 0 ] && set -- 1 2 5 7
SUBJECTS=("$@")

# 1) MindEye2 preprocessed betas (nsdgeneral, ~1.5-2 GB per subject) + trial metadata tars
PATTERNS=("shared1000.npy" "README.md")
for s in "${SUBJECTS[@]}"; do
  ss=$(printf "%02d" "$s")
  PATTERNS+=("betas_all_subj${ss}_fp32_renorm.hdf5" "wds/subj${ss}/train/*" "wds/subj${ss}/new_test/*")
done
python - "$ROOT/raw/mindeyev2" "${PATTERNS[@]}" <<'PY'
import sys
from huggingface_hub import snapshot_download
out, patterns = sys.argv[1], sys.argv[2:]
snapshot_download("pscotti/mindeyev2", repo_type="dataset", local_dir=out, allow_patterns=patterns)
print("MindEye2 files ->", out)
PY

# 2) NSD stimuli (73k COCO images at 425 px, ~37 GB). Needs the AWS CLI; the bucket is
#    public but use is governed by the NSD terms above.
mkdir -p "$ROOT/raw/nsd"
if [ ! -f "$ROOT/raw/nsd/nsd_stimuli.hdf5" ]; then
  aws s3 cp --no-sign-request \
    s3://natural-scenes-dataset/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5 "$ROOT/raw/nsd/"
fi
echo "Next: python -m brainlatent.data.prepare --config configs/data.yaml data.root=$ROOT"
