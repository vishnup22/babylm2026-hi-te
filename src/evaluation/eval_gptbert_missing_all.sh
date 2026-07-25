#!/bin/bash
#SBATCH --job-name=eval-gptbert-missing-all
#SBATCH --partition=gpu-week-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/eval_gptbert_missing_all_%j.out
#SBATCH --error=logs/eval_gptbert_missing_all_%j.err

# remaining evals

set -eo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p logs

eval "$($(which conda) shell.bash hook)"
conda activate telugu_llm

OUT=results_gptbert_missing_all.json
RUN="accelerate launch --num_processes 2 --num_machines 1 --mixed_precision no eval_gptbert_all.py --output $OUT"

$RUN --models en_hi_seed1  --langs hi     --evals perplexity mubench
$RUN --models mono_te                     --evals mubench
$RUN --models en_tel_seed2 --langs te     --evals perplexity sib200 mubench
$RUN --models en_hi_seed1  --langs en     --evals mubench
$RUN --models en_tel_seed2 --langs en     --evals mubench
