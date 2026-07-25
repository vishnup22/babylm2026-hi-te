"""Local (on-disk) loading for the GPT-2 models trained in this repo -- no Hugging Face Hub access.

Each entry's `experiment_template` matches the `--experiment_name` passed by the corresponding
scripts/train_gpt2_*.sh launcher; `dataset` matches the `--dataset` folder name whose tokenizer/config
train_tokenizer.py wrote to tokenizers/<dataset>/ and configs/<dataset>/config.json.
src/models/gpt2/training.py writes checkpoints to
<experiments_root>/<experiment_name>/checkpoints/epoch_*/latest_student.pt (a raw state_dict, not an
HF-format save) -- the most recently modified epoch_* directory is used as "the" checkpoint.

Override the root directories with the GPT2_EXPERIMENTS_ROOT / GPT2_TOKENIZERS_ROOT / GPT2_CONFIGS_ROOT
env vars if checkpoints/tokenizers/configs live somewhere other than the repo root's
experiments/, tokenizers/, configs/. Defaults are anchored to this file's location (repo root),
not the process's cwd, since several eval_gptbert_*.sh wrappers `cd` into src/evaluation/ rather
than the repo root before invoking python. (Repo root is parents[2] because this file sits at
src/evaluation/local_gpt2.py.)

GPT2_MODELS' experiment_template/dataset values must be kept in sync with the corresponding
scripts/train_gpt2_{english,hindi,telugu,eng_hin,eng_tel}.sh launchers -- they are not derived
from those scripts automatically.
"""

import os
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

_REPO_ROOT = Path(__file__).resolve().parents[2]  # Repo root

EXPERIMENTS_ROOT = Path(os.environ.get("GPT2_EXPERIMENTS_ROOT", str(_REPO_ROOT / "experiments")))
TOKENIZERS_ROOT = Path(os.environ.get("GPT2_TOKENIZERS_ROOT", str(_REPO_ROOT / "tokenizers")))
CONFIGS_ROOT = Path(os.environ.get("GPT2_CONFIGS_ROOT", str(_REPO_ROOT / "configs")))

# Matches scripts
GPT2_MODELS = {
    "mono_en": {"experiment_template": "english-strict-100m-seed{seed}", "dataset": "BabyLM-2026-Strict"},
    "mono_hi": {"experiment_template": "hindi-strict-100m-seed{seed}", "dataset": "translated-babylm-hindi"},
    "mono_te": {"experiment_template": "telugu-strict-100m-seed{seed}", "dataset": "translated-babylm-telugu"},
    "eng_hin": {"experiment_template": "eng-hin-gpt2-seed{seed}", "dataset": "en_hi_equal"},
    "eng_tel": {"experiment_template": "eng-tel-gpt2-seed{seed}", "dataset": "en_tel_equal"},
}


def _latest_checkpoint_dir(checkpoint_dir: Path) -> Path:
    epoch_dirs = [d for d in checkpoint_dir.glob("epoch_*") if (d / "latest_student.pt").exists()]
    if not epoch_dirs:
        raise FileNotFoundError(
            f"No epoch_*/latest_student.pt checkpoints found under {checkpoint_dir}. "
            f"Set GPT2_EXPERIMENTS_ROOT if checkpoints live elsewhere."
        )
    return max(epoch_dirs, key=lambda d: (d / "latest_student.pt").stat().st_mtime)


def load_local_gpt2(model_key: str, seed: int = 1, device: str = "cpu"):
    """Load one of this repo's trained GPT-2 models (mono_en/mono_hi/mono_te/eng_hin/eng_tel)
    from its local checkpoint. Returns (model, tokenizer)."""
    spec = GPT2_MODELS[model_key]
    experiment_name = spec["experiment_template"].format(seed=seed)
    checkpoint_dir = EXPERIMENTS_ROOT / experiment_name / "checkpoints"
    epoch_dir = _latest_checkpoint_dir(checkpoint_dir)

    config = GPT2Config.from_pretrained(str(CONFIGS_ROOT / spec["dataset"]))
    model = GPT2LMHeadModel(config)
    state_dict = torch.load(epoch_dir / "latest_student.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.eval().to(device)

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZERS_ROOT / spec["dataset"]))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer
