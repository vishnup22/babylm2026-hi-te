#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DATASET="${DATASET:-translated-babylm-hindi}"
DATASET_REPO="${DATASET_REPO:-pulipakav-1/$DATASET}"
DATA_DIR="data"

mkdir -p "$DATA_DIR"
echo "Downloading $DATASET_REPO -> $DATA_DIR/$DATASET"
huggingface-cli download "$DATASET_REPO" --repo-type dataset --local-dir "$DATA_DIR/$DATASET"
echo "Done."
