#!/bin/bash
#SBATCH --job-name=eval-enghin
#SBATCH --partition=gpu-week-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/eval_enghin_%j.out
#SBATCH --error=logs/eval_enghin_%j.err

set -eo pipefail

eval "$($(which conda) shell.bash hook)"
conda activate telugu_llm

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p logs

python eng_hin.py \
    --evals en_perplexity_filtered hi_perplexity_filtered
