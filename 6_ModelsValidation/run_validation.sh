#!/usr/bin/env bash
# Evaluate the calibration of the trained models and compare standard and ICA preprocessing.
# Usage: bash run_validation.sh VALMETRICS_DIR OUT_DIR
# VALMETRICS_DIR is the valmetrics folder written by zscores.py (the ICA run in its ICA subfolder).
set -euo pipefail

HERE="$(dirname "$0")"
python "$HERE/model_validation.py" \
  --metrics_csv "$1/ALL_features_SHASH_evaluation_aggregated.csv" \
  --out_dir "$2/evaluation"
python "$HERE/ica_models_comparisons.py" \
  --valmetrics_dir "$1" \
  --out_dir "$2/ica_comparison"
