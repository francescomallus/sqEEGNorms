#!/usr/bin/env bash
# Compute z-scores and calibration for the trained models.
# Usage: bash run_zscores.sh TRAINING_DIR MODELS_DIR OUT_DIR [--ica]
set -euo pipefail

python "$(dirname "$0")/zscores.py" \
  --training_dir "$1" \
  --models_dir "$2" \
  --out_dir "$3" \
  ${4:-}
