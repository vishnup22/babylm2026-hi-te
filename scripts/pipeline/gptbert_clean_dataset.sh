#!/usr/bin/env bash
set -euo pipefail

DATASET="${DATASET:-translated-babylm-hindi}"
echo "No cleaning needed here."
echo "Reusing cleaned text from data/$DATASET (see gpt2_download_dataset.sh / gpt2_clean_dataset.sh -- GPT-BERT mono/bilingual reuses the GPT-2 pipeline's cleaned text)"
