#!/bin/bash
#SBATCH --job-name=uncertainty_llm_gpu
#SBATCH -p gpu-single
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err
#SBATCH --array=0-7
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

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
ENCODER_LIST=(minilm mpnet bert bert_large roberta roberta_large llama8b_mean qwen8b_mean)
ENCODER=${ENCODER:-${ENCODER_LIST[$TASK_ID]}}

echo "Array task: $TASK_ID"
echo "Encoder: $ENCODER"
DATASET_ARG=${DATASET_ARG:-}
echo "Dataset arg: ${DATASET_ARG:-<all>}"

$PYTHON -u run_all_models_uncertainty.py --encoder "$ENCODER" $DATASET_ARG

echo "Job finished at $(date)"
