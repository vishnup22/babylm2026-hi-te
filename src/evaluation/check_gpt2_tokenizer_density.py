"""Measure GPT-Wee (GPT-2) tokenizer chars/token density for English/Hindi/Telugu, using the
same matched test sentences already used to measure GPT-BERT/Llama/Sarvam density -- so results
are directly comparable.

Reuses local_gpt2.py's GPT2_MODELS/TOKENIZERS_ROOT (the same local tokenizer locations every
other eval script in this repo loads from), so this stays correct if those paths ever change.

Usage:
    python check_gpt2_tokenizer_density.py
"""

import sys
from pathlib import Path

from transformers import PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from local_gpt2 import GPT2_MODELS, TOKENIZERS_ROOT

# Same sentences
SENTENCES = {
    "en": "The quick brown fox jumps over the lazy dog while the children play happily in the park.",
    "hi": "तेज़ भूरी लोमड़ी आलसी कुत्ते के ऊपर से कूदती है जबकि बच्चे पार्क में खुशी से खेलते हैं।",
    "te": "వేగవంతమైన గోధుమరంగు నక్క సోమరి కుక్క మీదుగా దూకుతుంది, పిల్లలు పార్కులో సంతోషంగా ఆడుకుంటారు.",
}

# Label mapping
MODELS = {
    "GPT-Wee mono-en": ("mono_en", "en"),
    "GPT-Wee mono-hi": ("mono_hi", "hi"),
    "GPT-Wee mono-te": ("mono_te", "te"),
    "GPT-Wee eng-hin (en)": ("eng_hin", "en"),
    "GPT-Wee eng-hin (hi)": ("eng_hin", "hi"),
    "GPT-Wee eng-tel (en)": ("eng_tel", "en"),
    "GPT-Wee eng-tel (te)": ("eng_tel", "te"),
}


def find_tokenizer_file(model_key):
    """Prefer non-config files. tokenizer_config.json holds metadata, not the
    vocab/merges the tokenizer itself needs, so it's skipped when a real tokenizer.json
    is also present."""
    search_dir = TOKENIZERS_ROOT / GPT2_MODELS[model_key]["dataset"]
    candidates = list(search_dir.glob("tokenizer*.json"))
    real = [c for c in candidates if c.name != "tokenizer_config.json"]
    chosen = real[0] if real else (candidates[0] if candidates else None)
    return str(chosen) if chosen else None


def density(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    return len(text), len(ids), len(text) / max(len(ids), 1)


def main():
    print(f"{'Model':28s} {'lang':5s} {'chars':>6s} {'tokens':>7s} {'chars/token':>12s}")
    print("-" * 64)
    for label, (model_key, lang) in MODELS.items():
        tok_path = find_tokenizer_file(model_key)
        if tok_path is None:
            print(f"{label:28s} {lang:5s}  NOT FOUND under {TOKENIZERS_ROOT / GPT2_MODELS[model_key]['dataset']}")
            continue
        try:
            tok = PreTrainedTokenizerFast(tokenizer_file=tok_path)
            chars, n_tok, cpt = density(tok, SENTENCES[lang])
            print(f"{label:28s} {lang:5s} {chars:6d} {n_tok:7d} {cpt:12.3f}   ({tok_path})")
        except Exception as e:
            print(f"{label:28s} {lang:5s}  ERROR loading {tok_path}: {e}")


if __name__ == "__main__":
    main()
