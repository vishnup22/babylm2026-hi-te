#!/bin/bash
#SBATCH --job-name=eng-tel-gpt2
#SBATCH --partition=gpu-week-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=logs/eng_tel_gpt2_%j.out
#SBATCH --error=logs/eng_tel_gpt2_%j.err

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

eval "$($(which conda) shell.bash hook)"
conda activate telugu_llm

GPT2_DIR="src/models/gpt2"
export PYTHONPATH="$ROOT/$GPT2_DIR${PYTHONPATH:+:$PYTHONPATH}"

# build dataset
if [[ ! -d "data/en_tel_equal" ]]; then
  echo "Building en_tel_equal dataset..."
  python "$GPT2_DIR/build_multilingual_dataset.py" en_tel_equal
fi

# train tokenizer
if [[ ! -f "tokenizers/en_tel_equal/tokenizer.json" ]]; then
  echo "Training tokenizer..."
  python "$GPT2_DIR/train_tokenizer.py" en_tel_equal --vocab_size 32768
fi

# build cache
CACHE_FILE="data/cached_train/train_gpt2_en_tel_equal_len512.pkl"
if [[ ! -f "$CACHE_FILE" ]]; then
  echo "Pre-building dataset cache (single process)..."
  python - <<'EOF'
import pickle
from pathlib import Path
from data_utils import FullBabyLMDataset

cfg = {"dataset": "en_tel_equal", "datapoint_length": 512}
cache_dir = Path("data/cached_train")
cache_dir.mkdir(parents=True, exist_ok=True)
filename = cache_dir / "train_gpt2_en_tel_equal_len512.pkl"
dset = FullBabyLMDataset(cfg)
with open(filename, "wb") as f:
    pickle.dump(dset, f)
print(f"Cache saved to {filename}")
EOF
fi

export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR=127.0.0.1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for SEED in 1 2; do
  export MASTER_PORT=$((29500 + SEED))

  accelerate launch \
    --config_file configs/models/gpt2-accelerate_4xa100_bf16.yaml \
    --num_processes 4 \
    "$GPT2_DIR/training.py" \
    --dataset "en_tel_equal" \
    --words_per_epoch 88500000 \
    --batch_size 16 \
    --seed "$SEED" \
    --experiment_name "eng-tel-gpt2-seed${SEED}"
done
