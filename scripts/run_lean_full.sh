#!/usr/bin/env bash
# Unattended end-to-end run in low-disk mode on a small GPU:
#   data (subject(s), streamed images) -> Stage 1 -> Stage 2 -> reconstruction (real + controls)
#   -> evaluation -> plain-text results file.
#
#   scripts/run_lean_full.sh [SUBJECTS...]            default: 1
#   CONTROL_TRIALS=300 RESULTS=results/RESULTS.txt scripts/run_lean_full.sh 1
#
# Every step resumes, and each is retried (network steps many times), so the script can simply be
# re-run after any interruption. Results: $RESULTS (default results/RESULTS_subjXX.txt).
set -uo pipefail
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
[ $# -eq 0 ] && set -- 1
SUBJ_LIST=$(IFS=,; echo "$*")
TAG=subj$(printf "%02d" "$@" | sed 's/\(..\)/\1_/g; s/_$//')
OUT=${OUTPUT_ROOT:-outputs/lean_$TAG}
RESULTS=${RESULTS:-results/RESULTS_$TAG.txt}
LOG=${LOG:-logs/run_lean_full_$TAG.log}
CONTROL_TRIALS=${CONTROL_TRIALS:-300}
CKPT=${CKPT:-stage2/best.pt}          # checkpoint used for reconstruction
SKIP_TRAIN=${SKIP_TRAIN:-}               # non-empty: data and training are already done
mkdir -p "$(dirname "$LOG")" "$(dirname "$RESULTS")"
ARGS=(--extra configs/lean.yaml --extra configs/model_small.yaml --extra configs/low_vram.yaml
      --extra configs/recon_budget.yaml "output_root=$OUT" "data.subjects=[$SUBJ_LIST]"
      "splits.holdout_subject=null" "reconstruct.checkpoint=$CKPT")

step() { echo; echo "[$(date '+%F %T')] === $* ==="; }
retry() {  # retry N CMD...: run until success, at most N times
  local n=$1; shift
  for ((i = 1; i <= n; i++)); do
    "$@" && return 0
    echo "[$(date '+%F %T')] attempt $i/$n failed: $*" >&2
    sleep $((i < 5 ? 60 : 300))
  done
  return 1
}
fail() { echo "[$(date '+%F %T')] FAILED: $*" >&2
  $PY scripts/write_results.py "$OUT" "$RESULTS" --log "$LOG" --note "PIPELINE FAILED at: $*" || true; exit 1; }

{
if [[ -z $SKIP_TRAIN ]]; then
step "data: prepare_lean ($SUBJ_LIST)"
retry 40 env PYTHON="$PY" scripts/prepare_lean.sh "$@" || fail "data preparation"
step "stage 1"
retry 3 $PY -m brainlatent.train.stage1 "${ARGS[@]}" || fail "stage 1"
step "stage 2"
retry 3 $PY -m brainlatent.train.stage2 "${ARGS[@]}" || fail "stage 2"
fi
step "reconstruct: real (all test images)"
retry 20 $PY -m brainlatent.inference.reconstruct "${ARGS[@]}" "reconstruct.modes=[real]" || fail "reconstruct real"
step "reconstruct: shuffled + noise controls (first $CONTROL_TRIALS test images)"
retry 20 $PY -m brainlatent.inference.reconstruct "${ARGS[@]}" "reconstruct.modes=[shuffled,noise]" \
  "reconstruct.max_trials=$CONTROL_TRIALS" || fail "reconstruct controls"
step "evaluate"
retry 20 $PY -m brainlatent.eval.evaluate "${ARGS[@]}" || fail "evaluate"
step "write results"
$PY scripts/write_results.py "$OUT" "$RESULTS" --log "$LOG" \
  --note "Small model preset (configs/model_small.yaml) to fit a 4 GB GPU, not the full model." \
  --note "Reconstruction budget K=4 samples, 25 scheduler steps (configs/recon_budget.yaml), not K=8 / 50." \
  --note "Prior-only controls (shuffled, noise) use the first $CONTROL_TRIALS test images; real uses all." \
  --note "Subjects: $SUBJ_LIST only; no Stage 3 new-subject experiment (needs subject 7 + others)." \
  --note "PNGs stored at 425 px (NSD resolution); metrics are computed at <= 425 px as in MindEye2." \
  --note "Reconstruction checkpoint: $CKPT. ${CKPT_NOTE:-}" \
  --note "Test protocol unchanged: shared1000 images, 3-repeat averaged betas, MindEye2 metric conventions."
step "done: $RESULTS"
} 2>&1 | tee -a "$LOG"
