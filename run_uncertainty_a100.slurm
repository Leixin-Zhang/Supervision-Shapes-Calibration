#!/bin/bash
#SBATCH --job-name=uncertainty_new_a100
#SBATCH -p gpu-single
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err
#SBATCH --array=0-3
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:A100:1

set -eo pipefail

cd "/gpfs/bwfor/home/tu/tu_tu/tu_zxdyz01/projects/Supervision_Calibration"
mkdir -p slurm_logs

module purge
module load devel/miniforge/24.9.2
module load devel/cuda/12.8

conda activate ~/envs/llm

export TOKENIZERS_PARALLELISM=false

HF_CACHE_ROOT="${HF_CACHE_ROOT:-${TMPDIR:-$HOME/.cache}/hf_cache}"
export HF_DATASETS_CACHE="$HF_CACHE_ROOT/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE_ROOT/hub"
export TRANSFORMERS_CACHE="$HUGGINGFACE_HUB_CACHE"
mkdir -p "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE"

PYTHON=${PYTHON:-python}

echo "Job started at $(date)"
echo "Running on host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $($PYTHON --version)"
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
ENCODER_LIST=(minilm mpnet bert bert_large)
ENCODER=${ENCODER:-${ENCODER_LIST[$TASK_ID]}}

echo "Array task: $TASK_ID"
echo "Encoder: $ENCODER"

$PYTHON -u run_all_models_uncertainty.py --encoder "$ENCODER"

echo "Job finished at $(date)"
