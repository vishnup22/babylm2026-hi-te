#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${DATASET:-translated-babylm-hindi}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"

python src/models/gptbert/train_tokenizer_local.py \
  --dataset "$DATASET" \
  --data_root data \
  --output "tokenizers/$DATASET/tokenizer_base_${VOCAB_SIZE}.json" \
  --vocab_size "$VOCAB_SIZE"
