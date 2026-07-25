#!/usr/bin/env bash
set -euo pipefail

PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$PIPELINE_DIR/gptbert_native_download_dataset.sh"
bash "$PIPELINE_DIR/gptbert_native_clean_dataset.sh"
bash "$PIPELINE_DIR/gptbert_native_train_tokenizer.sh"
bash "$PIPELINE_DIR/gptbert_native_prepare_shards.sh"
bash "$PIPELINE_DIR/gptbert_native_train_model.sh"
