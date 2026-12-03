#!/bin/bash
#SBATCH --job-name=uncertainty_llm_gpu
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err
#SBATCH --array=0-1
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

set -euo pipefail

cd "/gpfs/bwfor/home/tu/tu_tu/tu_zxdyz01/projects/Supervision_Calibration"
mkdir -p slurm_logs

# Uncomment or edit these lines if your cluster needs modules/conda.
# module load cuda
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate your_env_name

export TOKENIZERS_PARALLELISM=false

PYTHON=${PYTHON:-python}

echo "Job started at $(date)"
echo "Running on host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $($PYTHON --version)"
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
ENCODER_LIST=(llama8b_mean qwen8b_mean)
ENCODER=${ENCODER:-${ENCODER_LIST[$TASK_ID]}}

echo "Array task: $TASK_ID"
echo "Encoder: $ENCODER"

$PYTHON -u run_all_models_uncertainty.py --encoder "$ENCODER"

echo "Job finished at $(date)"
