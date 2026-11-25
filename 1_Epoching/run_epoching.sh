#!/usr/bin/env bash
# Epoch all diagnostic groups, eyes closed and eyes open.
# Usage: bash run_epoching.sh COUNTS_CSV PROJECT_ROOT [EPOCH_DURATION] [RUNICA]
set -euo pipefail

COUNTS_CSV="$1"
PROJECT_ROOT="$2"
EPOCH_DURATION="${3:-8}"
RUNICA="${4:-0}"

python "$(dirname "$0")/epoching_all.py" \
  --counts "$COUNTS_CSV" \
  --project_root "$PROJECT_ROOT" \
  --epoch_duration "$EPOCH_DURATION" \
  --runica "$RUNICA"
