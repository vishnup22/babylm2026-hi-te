#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${DATASET:-translated-babylm-hindi}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-hindi-strict-100m}"
WORDS_PER_EPOCH="${WORDS_PER_EPOCH:-100000000}"
BATCH_SIZE="${BATCH_SIZE:-4}"

SEED_ARGS=()
[[ -n "${SEED:-}" ]] && SEED_ARGS=(--seed "$SEED")

EXTRA_ARGS=()
[[ "${USE_WANDB:-0}" == "1" ]] && EXTRA_ARGS+=(--use_wandb --wandb_project_name "${WANDB_PROJECT_NAME:-babylm_2026_gpt2}" --wandb_experiment_name "$EXPERIMENT_NAME")

accelerate launch \
  --config_file configs/models/gpt2-accelerate_4xa100_bf16.yaml \
  --num_processes 4 \
  src/models/gpt2/training.py \
  --dataset "$DATASET" \
  --words_per_epoch "$WORDS_PER_EPOCH" \
  --batch_size "$BATCH_SIZE" \
  --experiment_name "$EXPERIMENT_NAME" \
  "${SEED_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
