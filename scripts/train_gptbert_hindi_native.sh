#!/bin/bash
#SBATCH --job-name=babylm-hin-native-gptbert
#SBATCH --partition=gpu-week-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/hindi_native_%j.out
#SBATCH --error=logs/hindi_native_%j.err

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

eval "$($(which conda) shell.bash hook)"
conda activate telugu_llm

export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29501
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GPU count
export N_GPUS=4
# HF download
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN before submitting}"

LANG_CODE=hindi \
SRC_FILE=hindi.txt \
LANG_ABBREV=hi \
bash scripts/pipeline/gptbert_native_run_all.sh
