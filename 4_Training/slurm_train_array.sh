#!/usr/bin/env bash
# Train one model per array task (121 models) on a SLURM cluster, then merge with merge_training_outputs.py.
# Usage: first, once:  python train_models.py --training_dir TRAINING_DIR --models_dir MODELS_DIR [--ica] --clean_only
#        then:         sbatch --array=0-120 slurm_train_array.sh TRAINING_DIR MODELS_DIR [--ica]
#SBATCH --job-name=train_model
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
set -euo pipefail

TRAINING_DIR="$1"
MODELS_DIR="$2"
ICA="${3:-}"
HERE="$(dirname "$0")"

REGIONS=(LeftFrontalLobe RightFrontalLobe MedianFrontalLobe LeftParietalLobe RightParietalLobe MedianParietalLobe
         LeftTemporalLobe RightTemporalLobe LeftOccipitalLobe RightOccipitalLobe MedianOccipitalLobe)
FEATS=(delta_dB theta_dB alpha_dB beta_dB gamma_dB PAF oneoverf oneoverfintercept
       theta_beta_ratio_log theta_alpha_ratio_log fast_slow_ratio_log)
M="$SLURM_ARRAY_TASK_ID"
MODEL="${REGIONS[$((M / 11))]}_${FEATS[$((M % 11))]}"

python "$HERE/train_models.py" --training_dir "$TRAINING_DIR" --models_dir "$MODELS_DIR" $ICA \
    --only_features "$MODEL" --ladder_tag "$MODEL" --num_cores 1

# after all tasks have finished:
#   python merge_training_outputs.py MODELS_DIR/PVC_formulaC[_ICA]
