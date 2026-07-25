# babylm2026-hi-te

Research code accompanying a study of whether machine translation can bridge the training-data gap for
low-resource languages, using Hindi and Telugu as a case study. The English 100M-word BabyLM 2026 corpus
was translated into Hindi and Telugu with IndicTrans2, and small language models (GPT-2 and GPT-BERT)
were trained and evaluated on the result — monolingually, bilingually with English, and (for comparison)
on natively-written, non-translated Hindi/Telugu text.

This paper is currently under peer review; the manuscript itself is not included here.

## Models trained

| # | Architecture | Variant | Language(s) | Trainer | HF repo |
|---|---|---|---|---|---|
| 1 | GPT-2 | mono | English | `models/gpt2` | `pulipakav-1/gpt2-english-babylm2026` |
| 2 | GPT-2 | mono | Hindi | `models/gpt2` | `pulipakav-1/gpt2-hindi-babylm2026` |
| 3 | GPT-2 | mono | Telugu | `models/gpt2` | `pulipakav-1/gpt2-telugu-babylm2026` |
| 4 | GPT-2 | bilingual | English-Hindi | `models/gpt2` | `pulipakav-1/gpt2-hin-eng_babylm2026` |
| 5 | GPT-2 | bilingual | English-Telugu | `models/gpt2` | `pulipakav-1/gpt2-tel-eng_babylm2026` |
| 6 | GPT-BERT | mono | English | `models/gptbert` (Accelerate) | `pulipakav-1/english-gptbert_babylm2026` |
| 7 | GPT-BERT | mono | Hindi | `models/gptbert` (Accelerate) | `pulipakav-1/hindi-gptbert_babylm2026` |
| 8 | GPT-BERT | mono | Telugu | `models/gptbert` (Accelerate) | `pulipakav-1/telugu-gptbert_babylm2026` |
| 9 | GPT-BERT | bilingual | English-Hindi | `models/gptbert` (Accelerate) | `pulipakav-1/en-hi-gptbert-seed1` |
| 10 | GPT-BERT | bilingual | English-Telugu | `models/gptbert` (Accelerate) | `pulipakav-1/en-tel-gptbert-seed2` |
| 11 | GPT-BERT | mono, native (CC-100) | Hindi | `models/gptbert_native` (DDP) | `pulipakav-1/NT-gptbert-hindi` |
| 12 | GPT-BERT | mono, native (CC-100) | Telugu | `models/gptbert_native` (DDP) | `pulipakav-1/NT-gptbert-telugu` |

Rows 1-10 train on the IndicTrans2-translated data (`docs/translation.md`). Rows 11-12 train on native,
non-translated CC-100 text as a comparison point, and use a different trainer implementation — the
original GPT-BERT DDP trainer, not the Accelerate-based rewrite used for rows 1-10.

Sarvam-2B and Llama 3.2 1B are evaluated throughout as external, pretrained baselines — they were **not**
trained here.

Within each architecture, the monolingual variants (English/Hindi/Telugu) share the same training and
model code, differing only in dataset and a couple of data-prep parameters — so results across languages
reflect the data, not implementation differences.

## Documentation

- [`docs/data.md`](docs/data.md) — every dataset used, training and evaluation.
- [`docs/translation.md`](docs/translation.md) — the IndicTrans2 translation methodology and dataset statistics.
- [`docs/results.md`](docs/results.md) — headline findings; full tables in `results/evaluation.md`.
- [`docs/reproducibility.md`](docs/reproducibility.md) — how to train and evaluate a model from this codebase.

## Repository contents

- `configs/` — model/training hyperparameter configs, and one YAML per trained model recording what
  actually differs between runs of the same architecture.
- `results/` — full evaluation tables (`evaluation.md`) and raw per-eval JSON output.
- `scripts/` — training/evaluation launchers and shared per-architecture pipeline steps.
- `src/data/` — shared native-Indic data-preparation utilities.
- `src/models/` — training code per architecture (`gpt2/`, `gptbert/`, `gptbert_native/`).
- `src/evaluation/` — every evaluation script used to produce `results/evaluation.md`: perplexity, BLiMP,
  M-BLiMP, SIB-200, MuBench, tokenizer density, and the bilingual evaluation harness.

Scope is intentionally limited to data preparation, tokenization, training, and evaluation. HF
checkpoint-conversion/upload tooling is not included.
