#!/usr/bin/env bash
set -euo pipefail

LANG_CODE="${LANG_CODE:-hindi}"
echo "No cleaning needed here."
echo "native.train.*.txt (pulipakav-1/hi-te, $LANG_CODE) is already deduplicated and byte-matched to the translated corpus -- see gptbert_native_download_dataset.sh"
