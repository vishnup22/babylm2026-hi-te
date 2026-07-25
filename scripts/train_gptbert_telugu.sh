#!/bin/bash
#SBATCH --job-name=babylm-tel-gptbert
#SBATCH --partition=gpu-week-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/telugu_%j.out
#SBATCH --error=logs/telugu_%j.err

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

eval "$($(which conda) shell.bash hook)"
conda activate telugu_llm

export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR=127.0.0.1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export N_GPUS=4

for SEED in 1 2; do
  export MASTER_PORT=$((29500 + SEED))

  DATASET=translated-babylm-telugu \
  NAME="telugu-gptbert-base-seed${SEED}" \
  SEED="$SEED" \
  bash scripts/pipeline/gptbert_train_model.sh
done
