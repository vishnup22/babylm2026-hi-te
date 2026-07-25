# Reproducibility

## Training a model

1. Pick the model from the roster in the top-level README (1-12).
2. Look up its config in `configs/experiments/<name>.yaml` for the dataset, data paths, and any
   language-specific parameters (N_GPUS, hybrid_denominator/numerator, checkpoint NAME).
3. Run the matching `scripts/train_<arch>_<variant>.sh` SLURM launcher, which calls the shared pipeline
   steps in `scripts/pipeline/` (download -> clean -> train_tokenizer -> prepare_shards -> train_model),
   backed by the shared code in `src/models/<arch>/`.

This repo is scoped to data prep, tokenization, training, and evaluation only — HF checkpoint conversion/upload
tooling is intentionally not included. Each experiment config's `hf_output_repo` field records where the
original run's checkpoint was published, for reference.

## Evaluating a model

All evaluation code that was actually used to produce `results/evaluation.md` is under
`src/evaluation/`. All scripts load model checkpoints from local disk (the paths training itself
writes to -- `model_checkpoints/`, `experiments/`, `tokenizers/`, `configs/` at the repo root),
not from the Hugging Face Hub:

- `eval_english_clean_ppl.py` / `eval_gptbert_all.py` / `eval_llama_missing.py` — perplexity (Test + OS-data)
- `eval_gptbert_bilingual_mblimp.py` — M-BLiMP for bilingual GPT-BERT models
- `eval_gptbert_mubench_balanced.py` — MuBench zero-shot log-likelihood
- `check_gpt2_tokenizer_density.py` — chars/token tokenizer-granularity check (see the perplexity caveats
  in `results/evaluation.md` for why this matters for Hindi/Telugu comparisons)
- `evaluation/multilingual/eng_hin.py`, `eng_tel.py` — the bilingual eval harness (BLiMP, SIB-200, MuBench,
  perplexity) for the eng-hin / eng-tel GPT-2 and GPT-BERT models, with raw output in
  `evaluation/multilingual/results_*.json` (also duplicated under `results/raw/`)

Corresponding SLURM wrappers (`eval_gptbert_*.sh`, including `eval_gptbert_hindi_native.sh` /
`eval_gptbert_telugu_native.sh`, `eval_llama_missing.sh`, `submit_gptbert_eval.sh`,
`multilingual/slurm_eng_hin.sh`, `multilingual/slurm_eng_tel.sh`) are in the same directory.

## Known caveats (carried over from results/evaluation.md)

- GPT-BERT and Llama Hindi/Telugu perplexity is deflated by tokenizer granularity (near-character-level
  tokenization on Indic scripts vs. ~4.9 chars/token on English for the same tokenizers) — not directly
  comparable to English perplexity or to Sarvam-2B's Hindi/Telugu perplexity.
- OS-data perplexity is computed on `Helsinki-NLP/opus-100`, filtered to remove exact-duplicate overlap
  with BabyLM's own `open_subtitles.train.txt` (see `eval_english_clean_ppl.py`).
- The native GPT-BERT models (Hindi/Telugu; `hindi_native`/`telugu_native` in
  `eval_gptbert_all.py`'s `MODEL_REGISTRY`) are evaluated on the same translated-BabyLM
  Test/OS-data/SIB-200/MuBench/M-BLiMP benchmarks as every other model, not a held-out split of
  their own native CC-100 training corpus -- native training used `no_validation=true`
  (`valid_fraction 0`), so no such split exists. `results/evaluation.md` has no rows for them yet
  (no run has been submitted); use `eval_gptbert_hindi_native.sh` / `eval_gptbert_telugu_native.sh`
  to produce them.
