#!/usr/bin/env bash
# Extract PSD features for all diagnostic groups.
# Usage: bash run_psd_features.sh COUNTS_CSV PROJECT_ROOT [EPOCH_LEN] [--ica]
set -euo pipefail

COUNTS_CSV="$1"
PROJECT_ROOT="$2"
EPOCH_LEN="${3:-8}"
shift 3 || shift $#

python "$(dirname "$0")/psd_features.py" \
  --counts "$COUNTS_CSV" \
  --project_root "$PROJECT_ROOT" \
  --epoch_len "$EPOCH_LEN" \
  "$@"
