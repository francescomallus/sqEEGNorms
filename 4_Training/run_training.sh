#!/usr/bin/env bash
# Train all 121 models, then merge the outputs.
# Usage: bash run_training.sh TRAINING_DIR MODELS_DIR [--ica]
set -euo pipefail

TRAINING_DIR="$1"
MODELS_DIR="$2"
ICA="${3:-}"
HERE="$(dirname "$0")"

python "$HERE/train_models.py" --training_dir "$TRAINING_DIR" --models_dir "$MODELS_DIR" $ICA

if [ "$ICA" = "--ica" ]; then SUFFIX="_ICA"; else SUFFIX=""; fi
python "$HERE/merge_training_outputs.py" "$MODELS_DIR/PVC_formulaC$SUFFIX"
