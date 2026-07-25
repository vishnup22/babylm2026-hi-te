# Data

Every dataset this codebase trains or evaluates on. See
[`configs/data/datasets.yaml`](../configs/data/datasets.yaml) for the exact HF repo IDs, and
[`translation.md`](translation.md) for how the Hindi/Telugu translated data was produced.

## Training data

### English (original)

[`BabyLM-community/BabyLM-2026-Strict`](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict)
— the BabyLM 2026 Strict-track corpus, 100M words across six sub-corpora:

| Source | Description |
|---|---|
| `bnc_spoken` | British National Corpus, spoken portion |
| `childes` | Child-directed speech (CHILDES database) |
| `gutenberg` | Project Gutenberg children's stories |
| `open_subtitles` | Movie/TV subtitles |
| `simple_wiki` | Simple English Wikipedia |
| `switchboard` | Telephone conversation transcripts |

### Hindi / Telugu (translated)

`pulipakav-1/translated-babylm-hindi`, `pulipakav-1/translated-babylm-telugu` — the full BabyLM corpus
above, translated sentence-by-sentence into Hindi and Telugu independently (see
[`translation.md`](translation.md)). Used for the 3 monolingual and 4 bilingual translated-data models.

### Hindi / Telugu (native, non-translated)

`pulipakav-1/hi-te` (`hindi.txt` / `telugu.txt`) — naturally-written Hindi and Telugu text drawn from
[CC-100](https://data.statmt.org/cc-100/), a web-crawl corpus. Byte-trimmed to match the size of the
corresponding translated training corpus, so the two conditions (translated vs. native) are a controlled
comparison rather than differing in scale. Used only by the two native GPT-BERT models
(`src/models/gptbert_native/`).

### Bilingual training mix

The 4 bilingual models (`eng-hin`, `eng-tel`, GPT-2 and GPT-BERT) don't train on 100% translated text —
they combine translated `childes` + `gutenberg` with the *original English* `bnc_spoken`,
`open_subtitles`, `simple_wiki`, and `switchboard`, approximating naturalistic Indic-English bilingual
exposure (native/heritage language at home, English in education/media). See
`src/models/gpt2/build_multilingual_dataset.py` and `src/models/gptbert/preprocess_multilingual.py`.

## Evaluation data

| Benchmark | Repo | Languages | Measures |
|---|---|---|---|
| Perplexity (Test) | `BabyLM-community/BabyLM-Test`, `translated-babylm-{hindi,telugu}` | en, hi, te | in-domain language modeling |
| Perplexity (OS-data) | `Helsinki-NLP/opus-100` (`en-hi`, `en-te`) | en, hi, te | out-of-domain generalization |
| BLiMP | `BabyLM-community/BabyLM-BLIMP-Filtered` | en only | grammatical minimal-pair acceptability |
| M-BLiMP | `jumelet/multiblimp` (`hin`) | hi only | grammatical minimal-pair acceptability (Telugu unavailable) |
| SIB-200 | `Davlan/sib200` | en, hi, te | topic classification |
| MuBench | `aialt/MuBench` | en, hi, te | zero-shot multi-task (ARC, HellaSwag, MMLU, MNLI, SNLI, StoryCloze, TruthfulQA, WinoGrande, BMLAMA, GPQA) |

OS-data perplexity is filtered to remove exact-duplicate lines that overlap with BabyLM's own
`open_subtitles.train.txt`, so it measures generalization to genuinely unseen data rather than partially
re-testing on memorized training lines — see `src/evaluation/eval_english_clean_ppl.py` and the caveats
in `results/evaluation.md`.

## Tokenizers

Trained fresh per model family, not reused across languages:

| Model family | Vocab size | Trained on |
|---|---|---|
| GPT-2 mono | 16384 | the model's own training language |
| GPT-2 bilingual | 32768 | the combined bilingual training mix |
| GPT-BERT mono | 16384 | the model's own training language |
| GPT-BERT bilingual | 32768 | the combined bilingual training mix |
| GPT-BERT native | 16384 | the native CC-100 corpus (not reused from the translated-data tokenizer) |
