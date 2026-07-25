#!/bin/bash
#SBATCH --job-name=babylm-hin-gpt2
#SBATCH --partition=gpu-week-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/hindi_%j.out
#SBATCH --error=logs/hindi_%j.err

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

eval "$($(which conda) shell.bash hook)"
conda activate telugu_llm

export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR=127.0.0.1

for SEED in 1 2; do
  export MASTER_PORT=$((29500 + SEED))

  DATASET=translated-babylm-hindi \
  EXPERIMENT_NAME="hindi-strict-100m-seed${SEED}" \
  SEED="$SEED" \
  bash scripts/pipeline/gpt2_train_model.sh
done
