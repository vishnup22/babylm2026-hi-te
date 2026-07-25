#!/bin/bash
#SBATCH --job-name=babylm-eng-gpt2
#SBATCH --partition=gpu-week-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/english_%j.out
#SBATCH --error=logs/english_%j.err

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

eval "$($(which conda) shell.bash hook)"
conda activate telugu_llm

export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR=127.0.0.1

for SEED in 1 2; do
  export MASTER_PORT=$((29500 + SEED))

  DATASET=BabyLM-2026-Strict \
  EXPERIMENT_NAME="english-strict-100m-seed${SEED}" \
  SEED="$SEED" \
  USE_WANDB=1 WANDB_PROJECT_NAME=babylm_2026_gpt2 \
  bash scripts/pipeline/gpt2_train_model.sh
done
