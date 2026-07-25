#!/usr/bin/env bash
set -euo pipefail

PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$PIPELINE_DIR/gpt2_download_dataset.sh"
bash "$PIPELINE_DIR/gpt2_clean_dataset.sh"
bash "$PIPELINE_DIR/gpt2_train_tokenizer.sh"
bash "$PIPELINE_DIR/gpt2_train_model.sh"
