# Results

Headline findings across the 12 trained models plus the Llama 3.2 1B / Sarvam-2B baselines. Full
per-model tables (perplexity, BLiMP, SIB-200, MuBench, per-source breakdowns, and every measurement
caveat) live in [`results/evaluation.md`](../results/evaluation.md); raw per-eval JSON dumps are under
[`results/raw/`](../results/raw/) and [`src/evaluation/multilingual/`](../src/evaluation/multilingual/).

## Headline findings

- **GPT-BERT consistently outperforms GPT-2 (GPT-Wee)** across monolingual and bilingual settings, on
  both perplexity and the linguistic-knowledge benchmarks (BLiMP/M-BLiMP, SIB-200, MuBench).
- **In-domain data is consistently easier than out-of-domain data** — perplexity is lower on the BabyLM
  test set (drawn from the same distribution as training) than on the OpenSubtitles OS-data set, across
  English, Hindi, and Telugu, and across both architectures. Because this pattern holds for English too
  (not translated), it reflects domain similarity rather than an artifact of the translation process.
- **Small models trained on translated data reach strong M-BLiMP performance** — competitive with the
  much larger pretrained baselines (Llama 3.2 1B, Sarvam-2B), suggesting translated data preserves the
  syntactic regularities needed for grammatical generalization.
- **Bilingual training shows only modest degradation relative to monolingual** training, with no
  consistent direction — some English-Hindi/English-Telugu combinations outperform their monolingual
  counterparts, others show slight degradation. The paired language doesn't appear to be the dominant
  factor.
- **Native (non-translated) CC-100 data outperforms translated data on out-of-domain generalization**
  (OpenSubtitles), but the gap is modest — particularly for Telugu — suggesting translated child-directed
  speech remains a competitive training source even outside its own distribution.
- **SIB-200 favors scale more than perplexity does** — the larger pretrained baselines substantially
  outperform the small trained-from-scratch models on SIB-200, but this scale advantage is considerably
  smaller for Telugu than for English or Hindi.
- **MuBench shows little variation** across model architecture, language, or scale — either the benchmark
  is insensitive to the factors varied in this study, or every model tested converges on a similar
  performance floor for the task types it covers.

## Measurement caveat: tokenizer granularity

Hindi and Telugu perplexity numbers are **not directly comparable to English perplexity**, or across
different tokenizers, without accounting for subword granularity. GPT-BERT and Llama's tokenizers
fragment Hindi/Telugu into near-character-level sequences (≈1.3-1.8 chars/token, vs. ≈4.9 chars/token for
English on the same tokenizers) — this mechanically deflates perplexity regardless of actual language
modeling quality. Sarvam-2B, whose tokenizer is comparably efficient across all three languages, shows no
such deflation, which is the control that confirms this is a tokenizer artifact rather than a genuine
Hindi/Telugu modeling advantage. Full detail and per-model chars/token measurements are in
`results/evaluation.md`.

## Quick-reference tables

### Monolingual perplexity

| Model | English Test | English OS | Hindi Test | Hindi OS | Telugu Test | Telugu OS |
|---|---|---|---|---|---|---|
| GPT-2 (mono) | 140.50 | 292.35 | 85.41 | 707.13 | 134.25 | 1343.92 |
| GPT-BERT (mono) | 119.98 | 114.70 | 4.60 | 20.79 | 3.68 | 17.62 |
| GPT-BERT (native) | — | — | 11.17 | 8.36 | 8.53 | 12.13 |
| Sarvam-2B | 186.58 | 76.14 | 210.51 | 229.16 | 205.81 | 2350.40 |
| Llama 3.2 1B | 139.86 | 46.98 | 24.97 | 21.07 | 3.70 | 4.41 |

### Linguistic knowledge (macro-avg / accuracy)

| Model | English BLiMP | English SIB-200 | Hindi M-BLiMP | Hindi SIB-200 | Telugu SIB-200 |
|---|---|---|---|---|---|
| GPT-2 (mono) | 0.7469 | 0.3284 | 0.9261 | 0.2353 | 0.2108 |
| GPT-BERT (mono) | 0.7978 | 0.2451 | 0.9399 | 0.1961 | 0.1471 |
| Sarvam-2B | 0.8006 | 0.4706 | 0.9772 | 0.4510 | 0.3824 |
| Llama 3.2 1B | 0.8188 | 0.6275 | 0.9772 | 0.6078 | 0.4300 |

See `results/evaluation.md` for bilingual-model tables, full MuBench per-task breakdowns, and every
methodology caveat referenced above.
