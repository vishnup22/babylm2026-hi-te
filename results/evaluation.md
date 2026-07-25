# BabyLM 2026 — Evaluation Results

> **Status:** Complete for the 10 IndicTrans2-translated-data models (rows 1-10 in the top-level README) plus the Llama 3.2 1B / Sarvam-2B baselines. The native GPT-BERT models (rows 11-12) have eval code (`eval_gptbert_all.py`'s `hindi_native`/`telugu_native`) but no run has been submitted yet, so this file has no rows for them.

---

## Monolingual Models

### English

**Models evaluated on BabyLM-Test (perplexity), BabyLM-BLIMP-Filtered (BLiMP), Davlan/sib200 `eng_Latn` (SIB-200), aialt/MuBench `_en` (MuBench).**

#### Perplexity

| Model | Test | OS-data |
|-------|------|---------|
| GPT-2 (mono) | 140.50 | 292.35 |
| GPT-BERT (mono) | 119.98 | 114.70 |
| Sarvam-2B | 186.58 | 76.14 |
| Llama 3.2 1B | 139.86 | 46.98 |

> OS-data: perplexity on the English side of `Helsinki-NLP/opus-100` (`en-hi` config, full split, streamed), **filtered to remove the ~24.9% of lines that exactly duplicate BabyLM's own `open_subtitles.train.txt`** (see `eval_english_clean_ppl.py`) — 0% overlap remaining, matching the near-zero overlap already present on the Hindi/Telugu side. Original (unfiltered) OS-data numbers were: GPT-2 (mono) 306.06, GPT-BERT (mono) 100.06, Sarvam-2B 89.50, Llama 3.2 1B 52.18.
> GPT-BERT (mono) Test/OS-data are the corrected causal-mode perplexity, replacing the earlier PLL-based pseudo-perplexity (old PLL Test was 4.8953 from a prior run; the new unified script's PLL Test came out as 21.93 — the two PLL numbers disagree, worth double-checking separately, but neither is used here since causal is now the reported metric).
> Removing the leaked lines *lowered* OS-data perplexity for every model except GPT-BERT (mono), which rose (100.06 → 114.70). For the other three, the leaked lines happened to be short in-domain OpenSubtitles dialogue (easy regardless of memorization) while the rest of OPUS-100 is a mixed-domain corpus (subtitles, dictionaries, religious text, UI strings) that's harder for models trained mostly on conversational English — so the drop reflects a domain-composition artifact, not contamination. GPT-BERT (mono) going the other direction is the one case consistent with genuine memorization of the leaked lines.

#### BLiMP (macro avg, 67 tasks)

| Model | Score |
|-------|-------|
| GPT-2 (mono) | 0.7469 |
| GPT-BERT (mono) | 0.7978 |
| Sarvam-2B | 0.8006 |
| Llama 3.2 1B | 0.8188 |

#### SIB-200 (`eng_Latn`)

| Model | Accuracy |
|-------|----------|
| GPT-2 (mono) | 0.3284 |
| GPT-BERT (mono) | 0.2451 |
| Sarvam-2B | 0.4706 |
| Llama 3.2 1B | 0.6275 |

#### MuBench — English (zero-shot, length-normalised log-likelihood)

| Model | ARC-C | ARC-E | BMLAMA | GPQA | HellaSwag | MMLU | MMLU-Pro | MNLI | SNLI | StoryCloze | TruthfulQA | WinoGrande | Avg |
|-------|-------|-------|--------|------|-----------|------|----------|------|------|------------|------------|------------|-----|
| GPT-2 (mono) | 0.2311 | 0.2548 | 0.1037 | 0.2366 | 0.2508 | 0.2273 | 0.1113 | 0.3242 | 0.3145 | 0.5248 | 0.2330 | 0.5021 | 0.2762 |
| GPT-BERT (mono) | — | — | — | — | — | — | — | — | — | — | — | — | 0.2823 |
| Sarvam-2B | 0.2242 | 0.2726 | 0.1125 | 0.2299 | 0.2517 | 0.2288 | 0.1149 | 0.3590 | 0.3567 | 0.5433 | 0.2024 | 0.5029 | 0.2833 |
| Llama 3.2 1B | — | — | — | — | — | — | — | — | — | — | — | — | 0.2786 |

---

### Hindi

**Models evaluated on pulipakav-1/translated-babylm-hindi (perplexity), jumelet/multiblimp `hin` (M-BLiMP), Davlan/sib200 `hin_Deva` (SIB-200), aialt/MuBench `_hi` (MuBench).**

#### Perplexity

| Model | Test | OS-data |
|-------|------|---------|
| GPT-2 (mono) | 85.41 | 707.13 |
| GPT-BERT (mono) | 4.60 | 20.79 |
| Sarvam-2B | 210.51 | 229.16 |
| Llama 3.2 1B | 24.97 | 21.07 |

> OS-data: perplexity on the Hindi side of `Helsinki-NLP/opus-100` (`en-hi` config, full split, streamed).
> GPT-BERT (mono) Test/OS-data are the corrected causal-mode perplexity (see `eval_gptbert_all.py`), replacing the earlier PLL-based pseudo-perplexity (PLL Test was 1.32 — not comparable to the other rows, kept out of this table).
> **Caveat — GPT-BERT/Llama Hindi perplexity is deflated by tokenizer granularity, not directly comparable to their English perplexity or to Sarvam's Hindi perplexity.** Measured chars/token on matched sentences: GPT-BERT ≈1.55, Llama ≈1.78 for Hindi vs. ≈4.9 for English on the same tokenizers — close to per-character tokenization, which makes next-token prediction mechanically easier and deflates perplexity regardless of actual language modeling quality. Sarvam-2B's tokenizer is comparably efficient across languages (≈3.35 chars/token for Hindi) and shows no such deflation (210.51 Hindi vs. 186.58 English) — a useful control confirming this is a tokenizer artifact, not a Hindi-modeling advantage. See the same caveat under Telugu below (more severe there) and the paper's Limitations section.

#### M-BLiMP (`hin`, 1,447 pairs)

| Model | Accuracy |
|-------|----------|
| GPT-2 (mono) | 0.9261 |
| GPT-BERT (mono) | 0.9399 |
| Sarvam-2B | 0.9772 |
| Llama 3.2 1B | 0.9772 |

#### SIB-200 (`hin_Deva`)

| Model | Accuracy |
|-------|----------|
| GPT-2 (mono) | 0.2353 |
| GPT-BERT (mono) | 0.1961 |
| Sarvam-2B | 0.4510 |
| Llama 3.2 1B | 0.6078 |

#### MuBench — Hindi (zero-shot, length-normalised log-likelihood)

| Model | ARC-C | ARC-E | BMLAMA | GPQA | HellaSwag | MMLU | MMLU-Pro | MNLI | SNLI | StoryCloze | TruthfulQA | WinoGrande | Avg |
|-------|-------|-------|--------|------|-----------|------|----------|------|------|------------|------------|------------|-----|
| GPT-2 (mono) | 0.2655 | 0.2632 | 0.1089 | 0.2433 | 0.2593 | 0.2532 | 0.1068 | 0.3244 | 0.3145 | 0.4706 | 0.1854 | 0.5045 | 0.2750 |
| GPT-BERT (mono) | — | — | — | — | — | — | — | — | — | — | — | — | 0.2809 |
| Sarvam-2B | 0.2569 | 0.2467 | 0.1114 | 0.2567 | 0.2521 | 0.2377 | 0.1169 | 0.3525 | 0.3290 | 0.5364 | 0.2194 | 0.5087 | 0.2854 |
| Llama 3.2 1B | — | — | — | — | — | — | — | — | — | — | — | — | 0.2796 |

---

### Telugu

**Models evaluated on pulipakav-1/translated-babylm-telugu (perplexity), Davlan/sib200 `tel_Telu` (SIB-200), aialt/MuBench `_te` (MuBench). No M-BLiMP — Telugu not available in jumelet/multiblimp.**

#### Perplexity

| Model | Test | OS-data |
|-------|------|---------|
| GPT-2 (mono) | 134.25 | 1343.92 |
| GPT-BERT (mono) | 3.68 | 17.62 |
| Sarvam-2B | 205.81 | 2350.40 |
| Llama 3.2 1B | 3.70 | 4.41 |

> OS-data: perplexity on the Telugu side of `Helsinki-NLP/opus-100` (`en-te` config, full split, streamed).
> GPT-BERT (mono) Test/OS-data are the corrected causal-mode perplexity, computed after fixing a broken checkpoint upload (stray `module.` prefix on every weight name + wrong `model_type` in config.json caused the model to silently load with random weights, previously producing `nan`/vocab-size perplexity — see the earlier fix to `pulipakav-1/telugu-gptbert_babylm2026`).
> **Caveat — same tokenizer-granularity artifact as Hindi (see above), more severe here.** Measured chars/token on matched sentences: GPT-BERT ≈1.30, Llama ≈0.57 (worse than one char per token — raw UTF-8 byte-level fallback, no real Telugu merges learned) for Telugu vs. ≈4.9 for English on the same tokenizers. This is why Llama's Telugu perplexity (3.70) is even lower than its Hindi perplexity (24.97) despite Telugu not being a "better modeled" language — its tokenizer fragments Telugu more severely than Hindi. Sarvam-2B's tokenizer stays efficient for Telugu (≈3.54 chars/token) and its Telugu perplexity (205.81) sits in the same range as English (186.58), confirming the deflation is tokenizer-driven, not model-driven.

#### SIB-200 (`tel_Telu`)

| Model | Accuracy |
|-------|----------|
| GPT-2 (mono) | 0.2108 |
| GPT-BERT (mono) | 0.1471 |
| Sarvam-2B | 0.3824 |
| Llama 3.2 1B | 0.43 |

#### MuBench — Telugu (zero-shot, length-normalised log-likelihood)

| Model | ARC-C | ARC-E | BMLAMA | GPQA | HellaSwag | MMLU | MMLU-Pro | MNLI | SNLI | StoryCloze | TruthfulQA | WinoGrande | Avg |
|-------|-------|-------|--------|------|-----------|------|----------|------|------|------------|------------|------------|-----|
| GPT-2 (mono) | 0.2698 | 0.2565 | 0.1100 | 0.2634 | 0.2472 | 0.2441 | 0.1117 | 0.3167 | 0.3289 | 0.5178 | 0.2449 | 0.4872 | 0.2832 |
| GPT-BERT (mono) | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Sarvam-2B | 0.2268 | 0.2573 | 0.1074 | 0.2277 | 0.2472 | 0.2356 | 0.1179 | 0.3167 | 0.3289 | 0.5333 | 0.2245 | 0.4979 | 0.2768 |
| Llama 3.2 1B | — | — | — | — | — | — | — | — | — | — | — | — | 0.277 |



## Multilingual (Bilingual) Models

### English evals (all bilingual models)

#### Perplexity

| Model | Full test | Filtered (training sources only) | OS-data |
|-------|-----------|----------------------------------|---------|
| GPT-2 (eng-hin) | 381.98 | 233.69 | 448.11 |
| GPT-2 (eng-tel) | 327.79 | 199.26 | 365.27 |
| GPT-BERT (eng-hin) | — | 82.55 | 188.63 |
| GPT-BERT (eng-tel) | — | 84.49 | 187.90 |
| Llama 3.2 1B | — | 60.45 | 46.98 |

> Full test: `pulipakav-1/translated-babylm-english` (all sources).
> Filtered: [`BabyLM-community/BabyLM-Test`](https://huggingface.co/datasets/BabyLM-community/BabyLM-Test) — `bnc_spoken.test`, `open_subtitles.test`, `simple_wiki.test`, `switchboard.test` (matches bilingual training distribution).
> OS-data: perplexity on the English side of `Helsinki-NLP/opus-100` `en-hi` (full split, streamed), **filtered to remove the ~24.9% overlap with BabyLM's own `open_subtitles.train.txt`** (0% overlap remaining) -- see `eval_english_clean_ppl.py`. This also standardizes all English OS-data numbers (mono, eng-hin, eng-tel) onto the same `en-hi` English side; the eng-tel row previously used `en-te`'s English side instead, which is a different (if overlapping) sample of sentences, so the eng-tel OS-data change reflects **both** the overlap fix and this consistency fix, not overlap removal alone. Original numbers: GPT-2 (eng-hin) 459.80, GPT-2 (eng-tel) 377.26 (from `en-te`), GPT-BERT (eng-hin) 192.50, GPT-BERT (eng-tel) 191.50 (from `en-te`), Llama 3.2 1B 52.18.
> GPT-BERT rows use the corrected causal-mode perplexity (`eval_gptbert_all.py`). "Full test" not computed (that's the translated-babylm-english dataset, not run for these models); instead evaluated on unfiltered `BabyLM-Test` (all 6 sources, untranslated) — eng-hin = 146.60, eng-tel = 111.93 — a different metric not directly comparable to the GPT-2 rows' "Full test" column.
> Llama 3.2 1B isn't pair-specific (single general model, not bilingual-trained) — included here for baseline comparison. "Full test" not computed for the same reason as GPT-BERT.

#### BLiMP (macro avg, 67 tasks)

| Model | Score |
|-------|-------|
| GPT-2 (eng-hin) | 0.7070 |
| GPT-2 (eng-tel) | 0.7136 |
| GPT-BERT (eng-hin) | 0.7868 |
| GPT-BERT (eng-tel) | 0.7991 |
| Llama 3.2 1B | 0.8188 |

#### SIB-200 (`eng_Latn`)

| Model | Accuracy |
|-------|----------|
| GPT-2 (eng-hin) | 0.2647 |
| GPT-2 (eng-tel) | 0.2794 |
| GPT-BERT (eng-hin) | 0.2500 |
| GPT-BERT (eng-tel) | 0.2500 |
| Llama 3.2 1B | 0.6275 |

#### MuBench — English (zero-shot, length-normalised log-likelihood)

| Model | ARC-C | ARC-E | BMLAMA | GPQA | HellaSwag | MMLU | MMLU-Pro | MNLI | SNLI | StoryCloze | TruthfulQA | WinoGrande | Avg |
|-------|-------|-------|--------|------|-----------|------|----------|------|------|------------|------------|------------|-----|
| GPT-2 (eng-hin) | 0.2577 | 0.2488 | 0.1047 | 0.2232 | 0.2563 | 0.2492 | 0.1118 | 0.3590 | 0.3567 | 0.5240 | 0.2024 | 0.4988 | 0.2827 |
| GPT-2 (eng-tel) | 0.2448 | 0.2488 | 0.1032 | 0.2545 | 0.2437 | 0.2443 | 0.1081 | 0.3246 | 0.3145 | 0.5333 | 0.2449 | 0.4988 | 0.2803 |
| Llama 3.2 1B | — | — | — | — | — | — | — | — | — | — | — | — | 0.2786 |

---

### Hindi evals (eng-hin models only)

#### Perplexity

| Model | Full test | Filtered (training sources only) | OS-data |
|-------|-----------|----------------------------------|---------|
| GPT-2 (eng-hin) | 131.05 | 93.05 | 879.17 |
| GPT-BERT (eng-hin) | 8.37 | — | 30.6679 |

> Full test: `pulipakav-1/translated-babylm-hindi` (all sources).
> Filtered: `pulipakav-1/translated-babylm-hindi` — `childes.test.txt.train.hi.txt` + `gutenberg.test.txt.train.hi.txt`. Not computed for GPT-BERT (`eval_gptbert_all.py` only computes a filtered split for English).
> OS-data: perplexity on the Hindi side of `Helsinki-NLP/opus-100` (`en-hi` config, full split, streamed).
> **Caveat:** GPT-BERT (eng-hin)'s Hindi perplexity is deflated by the same tokenizer-granularity artifact as the monolingual Hindi table above (its tokenizer measured ≈1.55 chars/token on Hindi vs. ≈4.9 on English) — not directly comparable to the GPT-2 row or to the English column.

#### M-BLiMP (`hin`, 1,447 pairs)

| Model | Accuracy |
|-------|----------|
| GPT-2 (eng-hin) | 0.9150 |
| GPT-BERT (eng-hin) | 0.9136 |

#### SIB-200 (`hin_Deva`)

| Model | Accuracy |
|-------|----------|
| GPT-2 (eng-hin) | 0.1324 |
| GPT-BERT (eng-hin) | 0.2304 |

#### MuBench — Hindi (zero-shot, length-normalised log-likelihood)

| Model | ARC-C | ARC-E | BMLAMA | GPQA | HellaSwag | MMLU | MMLU-Pro | MNLI | SNLI | StoryCloze | TruthfulQA | WinoGrande | Avg |
|-------|-------|-------|--------|------|-----------|------|----------|------|------|------------|------------|------------|-----|
| GPT-2 (eng-hin) | 0.2431 | 0.2357 | 0.1064 | 0.2455 | 0.2490 | 0.2624 | 0.1108 | 0.3167 | 0.3289 | 0.4628 | 0.2126 | 0.5012 | 0.2729 |

---

### Telugu evals (eng-tel models only)

#### Perplexity

| Model | Full test | Filtered (training sources only) | OS-data |
|-------|-----------|----------------------------------|---------|
| GPT-2 (eng-tel) | 258.52 | 270.56 | 3937.21 |
| GPT-BERT (eng-tel) | 4.2463 | — | 19.1011 |

> Full test: `pulipakav-1/translated-babylm-telugu` (all sources).
> Filtered: `pulipakav-1/translated-babylm-telugu` — `childes.test.txt.train.te.txt` + `gutenberg.test.txt.train.te.txt`. Not computed for GPT-BERT (`eval_gptbert_all.py` only computes a filtered split for English).
> OS-data: perplexity on the Telugu side of `Helsinki-NLP/opus-100` (`en-te` config, full split, streamed).
> **Caveat:** GPT-BERT (eng-tel)'s Telugu perplexity is deflated by the same tokenizer-granularity artifact as the monolingual Telugu table above (its tokenizer measured ≈1.30 chars/token on Telugu vs. ≈4.9 on English) — not directly comparable to the GPT-2 row or to the English column.

#### SIB-200 (`tel_Telu`)

| Model | Accuracy |
|-------|----------|
| GPT-2 (eng-tel) | 0.2304 |
| GPT-BERT (eng-tel) | 0.1961 |

#### MuBench — Telugu (zero-shot, length-normalised log-likelihood)

| Model | ARC-C | ARC-E | BMLAMA | GPQA | HellaSwag | MMLU | MMLU-Pro | MNLI | SNLI | StoryCloze | TruthfulQA | WinoGrande | Avg |
|-------|-------|-------|--------|------|-----------|------|----------|------|------|------------|------------|------------|-----|
| GPT-2 (eng-tel) | 0.2337 | 0.2480 | 0.1004 | 0.2522 | 0.2549 | 0.2446 | 0.1063 | 0.3167 | 0.3289 | 0.4799 | 0.2466 | 0.5054 | 0.2765 |

---

## OpenSubtitles Corpus Statistics

Word/byte counts for the target-language side of `Helsinki-NLP/opus-100` (full `train` split, streamed, UTF-8), used as the parallel-corpus word-to-byte ratio baseline against the IndicTrans2-translated BabyLM training data (see `docs/translation.md`).

| Language | Words | Bytes | Ratio (word:byte) |
|----------|-------|-------|--------------------|
| Hindi (`en-hi`) | 7,295,887 | 87,313,577 | 1:11.97 |
| Telugu (`en-te`) | 263,812 | 4,533,526 | 1:17.18 |

> Translated BabyLM training data word/byte counts and ratios: see `docs/translation.md`.
