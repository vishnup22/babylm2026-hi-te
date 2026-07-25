# data_utils.py
# -------------------
# Data utils

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

import math
import random
import os
from pathlib import Path
from tqdm import tqdm
import pickle

import pandas as pd


def source_name_from_path(path: Path) -> str:
    name = path.name
    if '.train.' in name:
        return name.split('.train.')[0]
    if '.train' in name:
        return name.split('.train')[0]
    return path.stem


def resolve_dataset_dir(dataset_name: str, data_root: Path = Path('data')) -> Path:
    """Use the dataset root if files are there, otherwise fall back to a train/ subfolder."""
    base_dir = data_root / dataset_name
    train_dir = base_dir / 'train'

    base_has_files = any(base_dir.glob('*.train*.txt')) or any(base_dir.glob('*.train*.parquet'))
    train_has_files = any(train_dir.glob('*.train*.txt')) or any(train_dir.glob('*.train*.parquet'))

    if base_has_files:
        return base_dir
    if train_has_files:
        return train_dir
    return base_dir


def load_texts_from_dir(data_dir: Path) -> list[tuple[str, str]]:
    """Load all training texts from a dataset directory.
    Returns list of (source_name, text) pairs.
    Handles both .txt and .parquet files."""
    texts = []

    for f in sorted(data_dir.glob('*.train*.txt')):
        source = source_name_from_path(f)
        text = f.read_text(encoding='utf-8')
        texts.append((source, text))

    for f in sorted(data_dir.glob('*.train*.parquet')):
        source = source_name_from_path(f)
        df = pd.read_parquet(f)
        text = '\n'.join(df['text'].tolist())
        texts.append((source, text))

    return texts


class FullBabyLMDataset(Dataset):
    """Tokenizes each source file once and splits it into fixed-length chunks.

    Chunks are tokenized with add_special_tokens=False and sized to
    cfg["datapoint_length"] - 2, reserving room for the bos/eos tokens that
    __getitem__ adds at read time -- so the final [bos] + chunk + [eos] sequence
    lands exactly at datapoint_length, not over it.
    """

    def __init__(self, cfg):
        dataset_name = cfg['dataset']

        # Load tokenizer
        self.processor = AutoTokenizer.from_pretrained(f"./tokenizers/{dataset_name}")
        self.model_bos = self.processor.bos_token_id
        self.model_eos = self.processor.eos_token_id

        # Tokenize sources
        self.data = []
        data_dir = resolve_dataset_dir(dataset_name)
        texts = load_texts_from_dir(data_dir)

        for source_name, all_text in texts:
            print(f'Opened {source_name} ({len(all_text):,} chars)')

            tokenized_dataset = self.processor(text=[all_text], add_special_tokens=False)['input_ids'][0]
            print(f'Tokenized {source_name}; {len(tokenized_dataset):,} tokens total')

            # Chunk text
            chunk_size = cfg["datapoint_length"] - 2
            num_chunks = math.ceil(len(tokenized_dataset) / chunk_size)
            for curr_chunk in tqdm(range(num_chunks)):
                start = curr_chunk * chunk_size
                end = (curr_chunk+1) * chunk_size
                chunk_tokens = tokenized_dataset[start:end]
                self.data.append(chunk_tokens)
            print(f"Chunked {source_name}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.LongTensor([self.model_bos] + self.data[idx] + [self.model_eos])

## General utilities ##
def load_babylm_data(cfg):
    dataset_name = cfg['dataset']
    cache_dir = Path('data/cached_train')
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = cache_dir / f'train_gpt2_{dataset_name}_len{cfg["datapoint_length"]}.pkl'

    if filename.exists():
        with open(filename, 'rb') as f:
            full_babylm_dset = pickle.load(f)
    else:
        full_babylm_dset = FullBabyLMDataset(cfg)
        with open(filename, 'wb') as f:
            pickle.dump(full_babylm_dset, f)

    collate_fn = get_collate_fn(full_babylm_dset.model_eos)
    dataloader = DataLoader(full_babylm_dset, batch_size=cfg["batch_size"],
                            shuffle=True, collate_fn=collate_fn)
    return dataloader

def get_collate_fn(model_eos):
    def collate_fn(batch):
        tokens = pad_sequence([item for item in batch], padding_value=model_eos, batch_first=True)
        input_tokens = tokens[:, :-1]
        target_tokens = tokens[:, 1:]
        target_mask = input_tokens != model_eos
        target_mask[:, 0] = 1

        return input_tokens, target_tokens, target_mask
    return collate_fn
    
