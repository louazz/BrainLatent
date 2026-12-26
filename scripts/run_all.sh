#!/usr/bin/env bash
# Full BrainLatent pipeline.
#
#   scripts/run_all.sh                       # real data (after scripts/download_nsd.sh)
#   scripts/run_all.sh --debug               # CPU smoke run: synthetic data, mock diffusion, K=2
#   scripts/run_all.sh --extra configs/model_small.yaml --extra configs/low_vram.yaml   # small GPU
#   scripts/run_all.sh data.root=/scratch/nsd           # any key=value override is passed to every step
#
# 1. prepare + splits + cache targets
# 2. main experiment, all subjects:     stage1 -> stage2 -> reconstruct (real + prior-only) -> evaluate
# 3. new-subject experiment (holdout 7): stage1 -> stage2 (without subj 7) -> stage3 (each budget)
#                                        -> reconstruct + evaluate per budget -> scaling curve
# Set SKIP_MAIN=1 or SKIP_HOLDOUT=1 to run only one experiment. Every step resumes if re-run.
set -euo pipefail
# hf_xet (the Hub's newer transfer backend) stalled on a slow link during testing; plain HTTP works.
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
ARGS=()
DEBUG=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --debug) DEBUG=1; ARGS+=("--debug"); shift ;;
    --extra) ARGS+=("--extra" "$2"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
if [[ $DEBUG == 1 ]]; then ROOT=outputs/debug; else ROOT=outputs; fi
HOLDOUT=${HOLDOUT:-7}
MAIN=("output_root=$ROOT" "splits.holdout_subject=null")
HOLD=("output_root=$ROOT/holdout$(printf %02d "$HOLDOUT")" "splits.holdout_subject=$HOLDOUT")

step() { echo; echo "=== $* ==="; }

if [[ $DEBUG == 0 ]]; then
  step "prepare data + splits"
  $PY -m brainlatent.data.prepare --config configs/data.yaml "${ARGS[@]}"
  $PY -m brainlatent.data.prepare --config configs/data.yaml --steps splits "${ARGS[@]}" "splits.holdout_subject=$HOLDOUT"
  step "cache CLIP / VAE targets"
  $PY -m brainlatent.data.cache_targets --config configs/cache_targets.yaml "${ARGS[@]}"
fi

if [[ -z ${SKIP_MAIN:-} ]]; then
  step "main: stage 1";      $PY -m brainlatent.train.stage1 "${ARGS[@]}" "${MAIN[@]}"
  step "main: stage 2";      $PY -m brainlatent.train.stage2 "${ARGS[@]}" "${MAIN[@]}"
  step "main: reconstruct";  $PY -m brainlatent.inference.reconstruct "${ARGS[@]}" "${MAIN[@]}" \
                               "reconstruct.modes=[real,shuffled,noise]"
  step "main: evaluate";     $PY -m brainlatent.eval.evaluate "${ARGS[@]}" "${MAIN[@]}"
fi

if [[ -z ${SKIP_HOLDOUT:-} ]]; then
  step "holdout: stage 1";   $PY -m brainlatent.train.stage1 "${ARGS[@]}" "${HOLD[@]}"
  step "holdout: stage 2";   $PY -m brainlatent.train.stage2 "${ARGS[@]}" "${HOLD[@]}"
  step "holdout: stage 3";   $PY -m brainlatent.train.stage3 "${ARGS[@]}" "${HOLD[@]}"
  MINUTES=$($PY -c "
import sys
from brainlatent.train.common import resolve_config
a = sys.argv[1:]; debug = '--debug' in a
extra = [a[i + 1] for i, x in enumerate(a) if x == '--extra']
ov = [x for i, x in enumerate(a) if '=' in x and (i == 0 or a[i - 1] != '--extra')]
cfg = resolve_config('configs/stage3.yaml', extra, debug, ov)
print(' '.join(f'{float(m):g}' for m in cfg.stage3.minutes))" "${ARGS[@]}" "${HOLD[@]}")
  SUBJ=subj$(printf %02d "$HOLDOUT")
  for m in $MINUTES; do
    R=stage3/${SUBJ}_${m}min
    step "holdout: reconstruct + evaluate ($m min)"
    $PY -m brainlatent.inference.reconstruct "${ARGS[@]}" "${HOLD[@]}" "run_name=$R/recon" \
      "reconstruct.checkpoint=$R/best.pt" "reconstruct.modes=[real]"
    $PY -m brainlatent.eval.evaluate "${ARGS[@]}" "${HOLD[@]}" "run_name=$R/eval" "eval.recon_dir=$R/recon"
  done
  step "holdout: data-scaling curve"
  $PY -m brainlatent.eval.scaling --config configs/stage3.yaml "${ARGS[@]}" "${HOLD[@]}"
fi
echo; echo "done. Reports: $ROOT/eval/report.md and $ROOT/holdout$(printf %02d "$HOLDOUT")/stage3/scaling.md"
