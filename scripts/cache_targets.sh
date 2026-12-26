#!/usr/bin/env bash
# Prepare NSD, build the splits, then cache CLIP (c) and VAE (z0) targets.
# Usage: scripts/cache_targets.sh [extra key=value overrides]
#   e.g. scripts/cache_targets.sh data.root=/scratch/nsd backend.resolution=512
set -euo pipefail
python -m brainlatent.data.prepare --config configs/data.yaml "$@"
python -m brainlatent.data.cache_targets --config configs/cache_targets.yaml "$@"
