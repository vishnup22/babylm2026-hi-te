#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${DATASET:-translated-babylm-hindi}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"

python src/models/gptbert/prepare_local_shards.py \
  --dataset "$DATASET" \
  --data_root data \
  --tokenizer "tokenizers/$DATASET/tokenizer_base_${VOCAB_SIZE}.json" \
  --output_base "data/processed/$DATASET"
