#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

LANG_CODE="${LANG_CODE:-hindi}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
CONFIG_FILE="${CONFIG_FILE:-configs/models/gptbert-native-base.json}"
N_GPUS="${N_GPUS:-3}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
SEED="${SEED:-1}"
# matches convert_gptbert_to_hf.py's expected ckpt_name pattern exactly (note the space
# before the seed number -- that script does f"{lang}-gptbert-base-seed {seed}_ema.bin")
NAME="${NAME:-${LANG_CODE}_native-gptbert-base-seed $SEED}"
OUTPUT_DIR="${OUTPUT_DIR:-model_checkpoints}"

# resume support
CHECKPOINT_FILENAME="${CHECKPOINT_FILENAME:-}"
RESUME="${RESUME:-0}"
if [[ -z "$CHECKPOINT_FILENAME" && ("$RESUME" == "1" || "${AUTO_RESUME:-0}" == "1") ]]; then
  default_ckpt="$OUTPUT_DIR/${NAME}_state_dict.bin"
  if [[ -f "$default_ckpt" ]]; then
    CHECKPOINT_FILENAME="$default_ckpt"
  fi
fi

RESUME_ARGS=()
if [[ -n "$CHECKPOINT_FILENAME" ]]; then
  echo "[resume] Using checkpoint: $CHECKPOINT_FILENAME" >&2
  RESUME_ARGS+=(--checkpoint_filename "$CHECKPOINT_FILENAME")
fi

torchrun --nproc_per_node="$N_GPUS" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
  src/models/gptbert_native/train_multi_gpu.py \
  --train_path "data/processed/native-babylm-$LANG_CODE/train" \
  --config_file "$CONFIG_FILE" \
  --tokenizer_path "tokenizers/native-babylm-$LANG_CODE/tokenizer_base_${VOCAB_SIZE}.json" \
  --name "$NAME" \
  --output_dir "$OUTPUT_DIR" \
  "${RESUME_ARGS[@]}" \
  --hybrid_denominator "$N_GPUS" \
  --hybrid_numerator "$((N_GPUS - 1))" \
  --global_batch_size 32768 \
  --local_batch_size "${LOCAL_BATCH_SIZE:-64}" \
  --seq_length 128 \
  --max_steps 15625 \
  --save_every 1000 \
  --validate_every 0 \
  --seed "$SEED" \
  --no_validation \
  --wandb_disabled
