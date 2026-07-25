#!/usr/bin/env bash
set -euo pipefail

PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$PIPELINE_DIR/gptbert_download_dataset.sh"
bash "$PIPELINE_DIR/gptbert_clean_dataset.sh"
bash "$PIPELINE_DIR/gptbert_train_tokenizer.sh"
bash "$PIPELINE_DIR/gptbert_prepare_shards.sh"
bash "$PIPELINE_DIR/gptbert_train_model.sh"
