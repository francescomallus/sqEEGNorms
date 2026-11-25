#!/usr/bin/env bash
# Lifespan trajectories: model grid, left-right lateralization statistics, female-male agreement of scale and shape.
# Usage: bash run_trajectories.sh PROJECT_ROOT
# PROJECT_ROOT holds 4_Training/ (models, train_test_files/cleaned) and 5_Z_scores_calculation/results.
set -euo pipefail

export SQEEGNORMS_ROOT="$1"
export MPLBACKEND=Agg
HERE="$(dirname "$0")"

python "$HERE/export_model_grid.py"
python "$HERE/sex_scale_shape_agreement.py"
python "$HERE/statistics_trajectories.py"
