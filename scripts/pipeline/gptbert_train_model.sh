#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${DATASET:-translated-babylm-hindi}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
CONFIG_FILE="${CONFIG_FILE:-configs/models/gptbert-mono-base.json}"
N_GPUS="${N_GPUS:-3}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
NAME="${NAME:-hindi-gptbert-base}"
SEED="${SEED:-42}"

torchrun --nproc_per_node="$N_GPUS" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
  src/models/gptbert/train_multi_gpu.py \
  --train_path "data/processed/$DATASET/train" \
  --config_file "$CONFIG_FILE" \
  --tokenizer_path "tokenizers/$DATASET/tokenizer_base_${VOCAB_SIZE}.json" \
  --name "$NAME" \
  --output_dir model_checkpoints \
  --hybrid_denominator "$N_GPUS" \
  --hybrid_numerator "$((N_GPUS - 1))" \
  --global_batch_size 32768 \
  --local_batch_size 64 \
  --seq_length 128 \
  --max_steps 15625 \
  --save_every 1000 \
  --validate_every 0 \
  --seed "$SEED" \
  --no_validation \
  --wandb_disabled
