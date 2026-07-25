#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

LANG_CODE="${LANG_CODE:-hindi}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"

python src/models/gptbert_native/train_tokenizer_local.py \
  --dataset "native-babylm-$LANG_CODE" \
  --data_root data/raw \
  --output "tokenizers/native-babylm-$LANG_CODE/tokenizer_base_${VOCAB_SIZE}.json" \
  --vocab_size "$VOCAB_SIZE"
