# Translation Methodology

How the Hindi and Telugu training/evaluation data were produced from the English BabyLM corpus.

## Source

English 100M-word BabyLM 2026 Strict-track corpus
([`BabyLM-community/BabyLM-2026-Strict`](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict),
dev split [`BabyLM-dev`](https://huggingface.co/datasets/BabyLM-community/BabyLM-dev), test split
[`BabyLM-Test`](https://huggingface.co/datasets/BabyLM-community/BabyLM-Test)), covering six sub-corpora:
`bnc_spoken`, `childes`, `gutenberg`, `open_subtitles`, `simple_wiki`, `switchboard`. All three splits
(train, dev/val, test) were translated.

## Model

[IndicTrans2](https://github.com/AI4Bharat/IndicTrans2)
([`ai4bharat/indictrans2-en-indic-1B`](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B)), a
1B-parameter open-source NMT model covering all 22 scheduled Indian languages.

- Direction: `eng_Latn` → `hin_Deva` and `eng_Latn` → `tel_Telu`, run independently.
- Pre/post-processing: IndicTransToolkit's `IndicProcessor`.
- Decoding: beam search, beam size 5, max sequence length 256 tokens.
- Batch size: 64 (Hindi), 32 (Telugu).
- `transformers==4.40.0` — later versions break IndicTrans2's `past_key_values` handling.
- The model is loaded directly per-GPU rather than DDP-wrapped — `accelerator.prepare()` breaks
  `.generate()` for this seq2seq model.
- Telugu translation additionally applies a sentence-length filter that drops empty/too-short lines
  before batching.
- Jobs checkpoint after every chunk and resume automatically on restart.

Because Hindi and Telugu are both translated from the same English source lines, the two languages are
parallel to each other and to the English original at the sentence level — this is what makes monolingual
and bilingual results directly comparable across all three languages.

## Quality checks

- **Parallel-corpus sanity check.** Word-to-byte ratio of the translation was compared against a real
  (non-machine-translated) parallel corpus extracted from OpenSubtitles
  ([`Helsinki-NLP/opus-100`](https://huggingface.co/datasets/Helsinki-NLP/opus-100)), as a check that
  translation wasn't introducing systematic length/verbosity artifacts:

  | Language | Translated corpus ratio | Real parallel-corpus ratio |
  |---|---|---|
  | Hindi | 1:11.68 | 1:11.97 |
  | Telugu | 1:18.58 | 1:17.18 |

  The close match indicates the translated data doesn't diverge structurally from naturally-occurring
  parallel text.
- **Human review.** A native speaker of both Hindi and Telugu manually reviewed a sample of translated
  sentences from each language and confirmed translation quality.

## Dataset statistics

### Hindi (`translated-babylm-hindi`)

| Split | Sentences | Words | Bytes |
|---|---|---|---|
| Train | 11,579,880 | 118,309,059 | 1,393,482,920 |
| Val | 1,153,113 | 11,882,662 | 146,347,181 |
| Test | 1,097,453 | 11,106,875 | 130,956,946 |
| **Total** | **13,830,446** | **141,298,596** | **1,670,787,047** |

### Telugu (`translated-babylm-telugu`)

| Split | Sentences | Words | Bytes |
|---|---|---|---|
| Train | 11,579,880 | 79,179,423 | 1,482,914,710 |
| Val | 1,153,113 | 8,227,178 | 153,974,404 |
| Test | 1,096,313 | 7,455,904 | 139,585,901 |
| **Total** | **13,829,306** | **94,862,505** | **1,776,475,015** |

Telugu word counts are consistently lower than Hindi for the same sentences — expected, since Telugu is
agglutinative and packs more morphemes per word than Hindi.

### Per-source breakdown (train split)

| Source | Sentences | Hindi Words | Telugu Words |
|---|---|---|---|
| `bnc_spoken` | 797,548 | 8,568,128 | 5,637,643 |
| `childes` | 5,638,779 | 38,080,105 | 25,095,648 |
| `gutenberg` | 661,689 | 26,928,762 | 17,387,618 |
| `open_subtitles` | 3,808,717 | 27,181,937 | 18,275,525 |
| `simple_wiki` | 642,588 | 17,270,682 | 12,585,806 |
| `switchboard` | 30,559 | 279,445 | 197,183 |

## Where the code lives

The translation pipeline itself (not training/eval) is maintained as a separate toolkit outside this
repo's scope — this repo consumes its output (the `translated-babylm-hindi` / `translated-babylm-telugu`
HF dataset repos) as an input, the same way it consumes any other upstream dataset. See
[`configs/data/datasets.yaml`](../configs/data/datasets.yaml) for the exact dataset repos this codebase
reads from.
