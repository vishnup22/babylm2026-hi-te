# coding=utf-8
import os
import pickle
import random
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils.data import Dataset

# ===== Masking helpers =====
class SpanMaskingStrategy:
    def __init__(self, n_special_tokens, random_p, keep_p, vocab_size, mask_token_id):
        self.n_special_tokens = n_special_tokens
        self.random_p = random_p
        self.keep_p = keep_p
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.max_span_length = 3

    def __call__(self, tokens, counts=None):
        length = tokens.numel()
        if length == 0:
            return torch.tensor([], dtype=torch.float), tokens.clone()

        span_lengths = torch.randint(1, self.max_span_length + 1, size=(length,), dtype=torch.long)
        cumsum = torch.cumsum(span_lengths, dim=0)
        total_length = cumsum[-1].item()
        indices = torch.zeros(total_length, dtype=torch.long)
        indices[cumsum - span_lengths] = torch.arange(length, dtype=torch.long)
        indices = torch.cummax(indices, dim=0)[0]
        indices = indices[:length]

        max_index = indices[-1].item()
        span_random_numbers_1, span_random_numbers_2 = torch.rand([(max_index + 1) * 2]).chunk(2)
        mask_ratios = span_random_numbers_1[indices]

        if counts is not None:
            counts = counts.float()
            counts[tokens < self.n_special_tokens] = float('-inf')
            counts_p = torch.nn.functional.softmax(counts, dim=0)
            mask_ratios = mask_ratios * counts_p

        mask_ratios[tokens < self.n_special_tokens] = float('inf')
        replacement_p = span_random_numbers_2[indices]
        random_mask = replacement_p < self.random_p

        replacement_tokens = tokens.clone()
        if random_mask.sum().item() > 0:
            replacement_tokens[random_mask] = torch.randint(
                low=self.n_special_tokens,
                high=self.vocab_size,
                size=(random_mask.sum().item(),),
                dtype=torch.long
            )
        replacement_tokens[replacement_p > (self.random_p + self.keep_p)] = self.mask_token_id

        return mask_ratios, replacement_tokens


class RandomIndex:
    def __init__(self, n_segments):
        self.n_segments = n_segments
        self.indices = torch.randperm(n_segments) if n_segments > 0 else torch.tensor([], dtype=torch.long)
        self.index = 0

    def get_random_index(self):
        if self.n_segments == 0:
            raise IndexError("RandomIndex has zero segments")
        if self.index >= self.n_segments:
            self.indices = torch.randperm(self.n_segments)
            self.index = 0
        idx = int(self.indices[self.index].item())
        self.index += 1
        return idx


# ===== Shard indexing =====
def load_shard(shard_file):
    """Load a shard tensor from disk.

    torch.load may return either a single 1D tensor for the whole shard or a
    list of per-document tensors, depending on how the shard was written;
    every caller of this function has to handle both cases.
    """
    if not os.path.exists(shard_file):
        raise FileNotFoundError(f"Shard file not found: {shard_file}")
    # Either type
    return torch.load(shard_file, weights_only=False)


def _build_segment_index_for_shard(shard_file, seq_length):
    """Build (doc_idx, start, end) segments for one shard.

    A shard may hold a single 1D tensor (treated as one document with
    doc_idx 0) or a list of document tensors; both are handled here.
    """
    segments = []
    data = load_shard(shard_file)
    # Either format
    if isinstance(data, torch.Tensor):
        documents = [data]
    else:
        documents = data
    for doc_idx, doc in enumerate(documents):
        # Flatten 1D
        if not isinstance(doc, torch.Tensor):
            try:
                doc = torch.tensor(doc, dtype=torch.long)
            except Exception:
                # Skip unconvertible
                continue
        if doc.dim() == 0:
            doc = doc.unsqueeze(0)
        if doc.dim() > 1:
            doc = doc.view(-1)
        doc_len = doc.numel()
        if doc_len == 0:
            continue
        step = max(1, seq_length - 2)
        for offset in range(0, doc_len, step):
            start = offset
            end = min(offset + step, doc_len)
            segments.append((doc_idx, start, end))
    return segments


def build_or_load_indices(shard_dir, seq_length, cache_file=None, rank=None, world_size=None):
    """Build (or load from cache) the list of shard segment indices.

    When cache_file isn't supplied, its name incorporates rank and
    world_size so that concurrent ranks under distributed training don't
    race on the same cache file or load back indices built for a different
    shard partition.
    """
    # Per-rank cache
    if cache_file is None:
        suffix = ""
        if rank is not None and world_size is not None:
            suffix = f"_r{rank}-of-{world_size}"
        cache_file = os.path.join(shard_dir, f"shard_indices_seq{seq_length}{suffix}.pkl")

    if os.path.exists(cache_file):
        try:
            with open(cache_file, "rb") as f:
                data = pickle.load(f)
            shard_files = [os.path.join(shard_dir, os.path.basename(f)) for f in data["shard_files"]]
            return data["shard_indices"], shard_files
        except Exception:
            print(f"Warning: failed to load cache {cache_file}, rebuilding indices")

    shard_files = sorted([os.path.join(shard_dir, f) for f in os.listdir(shard_dir) if f.endswith(".bin")])
    if rank is not None and world_size is not None:
        shard_files = shard_files[rank::world_size]

    shard_indices = []
    for shard_idx, shard_file in enumerate(tqdm(shard_files, desc="Building segment indices")):
        try:
            segments = _build_segment_index_for_shard(shard_file, seq_length)
            for doc_idx, start, end in segments:
                shard_indices.append((shard_idx, doc_idx, start, end))
        except Exception as e:
            print(f"Warning: failed processing shard {shard_file}: {e}")
            continue

    if len(shard_indices) == 0:
        print(f"Warning: no segments found in {shard_dir}. Adding dummy shard and segment.")
        if len(shard_files) == 0:
            dummy_file = os.path.join(shard_dir, "dummy.bin")
            torch.save(torch.tensor([0], dtype=torch.long), dummy_file)
            shard_files.append(dummy_file)
        shard_indices.append((0, 0, 0, 1))

    try:
        tmp_cache = cache_file + ".tmp"
        with open(tmp_cache, "wb") as f:
            pickle.dump({"shard_indices": shard_indices, "shard_files": shard_files}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_cache, cache_file)
    except Exception as e:
        print(f"Warning: could not write cache file {cache_file}: {e}")

    return shard_indices, shard_files


# ===== Sanity check =====
def show_random_item(self, tokenizer):
    if len(self) == 0:
        print("Dataset empty: no item to show.")
        return
    try:
        index = random.randint(0, len(self) - 1)
        input_ids, target_ids, attention_mask, real_mask_p = self[index]
        print("Random item sample:")
        print("Input ids:", input_ids[:10])
        print("Target ids:", target_ids[:10])
        print("Attention mask shape:", attention_mask.shape)
        print("Mask ratio:", real_mask_p)
    except Exception as e:
        print(f"Failed to show random item: {e}")


# ===== Base dataset =====
class BaseDataset(Dataset):
    """Loads segment indices for a shard directory and asynchronously preloads shard tensors.

    Exposes a `global_step` attribute and a default no-op `set_global_step`
    so that subclasses like MaskedDataset can implement step-dependent
    behavior such as annealing the masking ratio over training, even though
    BaseDataset itself doesn't use the step.
    """
    def __init__(self, shard_dir, seq_length, tokenizer, args, rank=None, world_size=None):
        self.seq_length = int(seq_length)
        self.args = args
        self.rank = rank
        self.world_size = world_size
        # Masking curriculum
        self.global_step = 0

        self.shard_indices, self.shard_files = build_or_load_indices(shard_dir, seq_length, None, rank, world_size)

        self._loaded_shard = None
        self._loaded_shard_idx = None
        self._loaded_shards = [None] * len(self.shard_files)
        self.counts = [None] * len(self.shard_indices)
        self.mask_counts = [None] * len(self.shard_indices)
        self.random_index = RandomIndex(len(self.shard_indices))

        # Preload shards
        self._preload_shards_async()

    def set_global_step(self, step: int):
        """No-op default; overridden by datasets (e.g. MaskedDataset) that need
        step-dependent behavior. Kept here because training loops call
        set_global_step on every dataset regardless of type."""
        try:
            self.global_step = int(step)
        except Exception:
            self.global_step = 0

    def _preload_shards_async(self, max_workers=4):
        """Load all shards in parallel using threads with tqdm progress."""
        def load_shard_safe(idx):
            try:
                self._loaded_shards[idx] = load_shard(self.shard_files[idx])
            except Exception as e:
                print(f"Failed to load shard {self.shard_files[idx]}: {e}")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(tqdm(executor.map(load_shard_safe, range(len(self.shard_files))),
                      total=len(self.shard_files),
                      desc="Preloading shards"))

    def _load_segment(self, index):
        """Return the token segment for a given index.

        If the shard is a single tensor rather than a list of documents, it
        is treated as one document, so doc_idx must be 0. If the requested
        start offset is beyond the document's length, an empty tensor is
        returned and the caller (e.g. __getitem__) is responsible for
        handling it, typically by falling back to a minimal sequence.
        """
        shard_idx, doc_idx, start, end = self.shard_indices[index]

        # Prefer preloaded
        if self._loaded_shards[shard_idx] is not None:
            shard = self._loaded_shards[shard_idx]
        else:
            if self._loaded_shard_idx != shard_idx:
                shard = load_shard(self.shard_files[shard_idx])
                self._loaded_shard = shard
                self._loaded_shard_idx = shard_idx
            else:
                shard = self._loaded_shard

        # Single doc
        if isinstance(shard, torch.Tensor):
            doc = shard
        else:
            # Doc list
            doc = shard[doc_idx]
            if not isinstance(doc, torch.Tensor):
                try:
                    doc = torch.tensor(doc, dtype=torch.long)
                except Exception:
                    return torch.tensor([], dtype=torch.long)

        if doc.dim() == 0:
            doc = doc.unsqueeze(0)
        if doc.dim() > 1:
            doc = doc.view(-1)

        # Return empty
        if start >= doc.numel():
            return torch.tensor([], dtype=torch.long)

        segment = doc[start:end].long()
        return segment


# ===== MaskedDataset =====
class MaskedDataset(BaseDataset):
    """Masked-language-model dataset built on BaseDataset's shard segments.

    Special-token ids (<mask>, <s>, <pad>) are looked up defensively: if the
    tokenizer doesn't define one of them, a hardcoded fallback id is used
    instead so construction never fails outright, and pad_index is further
    clamped into the valid vocab range in case the lookup itself returns an
    out-of-vocab id. The masking ratio is annealed over training via
    `global_step`, interpolating from `mask_p_start` to `mask_p_end` over
    `max_steps`.
    """
    def __init__(self, shard_dir, tokenizer, args, seq_length, rank=None, world_size=None):
        super().__init__(shard_dir, seq_length, tokenizer, args, rank, world_size)
        self.n_special_tokens = getattr(args, "n_special_tokens", 16)
        self.vocab_size = int(getattr(args, "vocab_size", tokenizer.get_vocab_size() if hasattr(tokenizer, "get_vocab_size") else 32000))
        # Defensive lookup
        self.mask_index = tokenizer.token_to_id("<mask>") if tokenizer.token_to_id("<mask>") is not None else min(self.vocab_size - 1, 3)
        self.cls_index = tokenizer.token_to_id("<s>") if tokenizer.token_to_id("<s>") is not None else 1
        self.pad_index = tokenizer.token_to_id("<pad>") if tokenizer.token_to_id("<pad>") is not None else 0

        # Clamp range
        if not (0 <= self.pad_index < self.vocab_size):
            self.pad_index = 0

        self.masking_strategy = SpanMaskingStrategy(
            self.n_special_tokens, getattr(args, "mask_random_p", 0.1), getattr(args, "mask_keep_p", 0.1), self.vocab_size, self.mask_index
        )

        # Mask schedule
        self.global_step = 0

    def set_global_step(self, step):
        self.global_step = int(step)

    def __len__(self):
        return len(self.shard_indices)

    def __getitem__(self, index):
        """Return (input_ids, target_ids, attention_mask, real_mask_p) for one segment.

        Empty segments (start offset beyond the document) fall back to a
        CLS-only sequence. mask_counts is incremented only at positions
        actually chosen for masking (target_ids != -100), and is fed back
        into the masking strategy on the next call so it can bias away from
        tokens that have already been masked often.

        The returned attention mask is inverted relative to how it's built:
        an internal `att` matrix has True marking positions with full
        attention, but the returned mask negates it (True = position should
        be masked OUT), because that's the convention MaskedSoftmax and the
        attention module expect.
        """
        tokens = self._load_segment(index)

        # CLS-only fallback
        if tokens.numel() == 0:
            tokens = torch.tensor([self.cls_index], dtype=torch.long)

        # Clamp vocab
        seq_available = min(self.seq_length - 1, tokens.numel())  # Reserve CLS
        tokens = tokens[:seq_available].clamp(0, self.vocab_size - 1)

        # counts
        if self.counts[index] is None:
            self.counts[index] = torch.zeros_like(tokens)
        if self.mask_counts[index] is None:
            self.mask_counts[index] = torch.zeros_like(tokens)
        self.counts[index][:seq_available] += 1

        # Masking strategy
        mask_ratios, replacement_tokens = self.masking_strategy(tokens, self.mask_counts[index][:seq_available])
        # Dynamic mask_p
        mask_p_start = getattr(self.args, "mask_p_start", 0.3)
        mask_p_end = getattr(self.args, "mask_p_end", 0.15)
        max_steps = max(1, int(getattr(self.args, "max_steps", 1)))
        mask_p = mask_p_start + (mask_p_end - mask_p_start) * (self.global_step / max_steps)
        topk = max(1, int(mask_ratios.numel() * mask_p + torch.rand(1).item()))
        mask_threshold = torch.topk(mask_ratios, topk, largest=False).values.max().item()
        mask = mask_ratios <= mask_threshold
        target_ids_core = torch.where(mask, tokens, torch.tensor(-100, dtype=torch.long))
        input_ids_core = torch.where(mask, replacement_tokens, tokens)
        real_mask_p = float(mask.sum().item()) / max(1, mask.numel())

        # Update counts
        self.mask_counts[index][:seq_available][target_ids_core != -100] += 1

        # Build sequences
        input_ids_full = torch.cat([torch.tensor([self.cls_index], dtype=torch.long), input_ids_core], dim=0)
        target_ids_full = torch.cat([torch.tensor([-100], dtype=torch.long), target_ids_core], dim=0)

        # Pad sequence
        pad_len = self.seq_length - input_ids_full.numel()
        if pad_len > 0:
            input_ids_full = torch.cat([input_ids_full, torch.full((pad_len,), self.pad_index, dtype=torch.long)], dim=0)
            target_ids_full = torch.cat([target_ids_full, torch.full((pad_len,), -100, dtype=torch.long)], dim=0)
        else:
            # Already sized
            input_ids_full = input_ids_full[: self.seq_length]
            target_ids_full = target_ids_full[: self.seq_length]

        # Clamp vocab
        input_ids_full = input_ids_full.clamp(0, self.vocab_size - 1)

        # Attention mask
        # Square mask
        valid_len = (input_ids_full != self.pad_index).sum().item()
        # Zero matrix
        att = torch.zeros((self.seq_length, self.seq_length), dtype=torch.bool)
        if valid_len > 0:
            att[:valid_len, :valid_len] = 1  # Valid region
        # Invert mask
        # Invert att
        mask_out = ~att

        return input_ids_full, target_ids_full, mask_out, torch.tensor(real_mask_p, dtype=torch.float)

    def apply_mask(self, input_ids, mask_ratios, replacement_ids):
        """Legacy standalone masking helper, retained for API compatibility;
        __getitem__ implements masking inline and does not call this."""
        # Unused fallback
        mask_p = getattr(self, "global_step", 0)
        topk = max(1, int(mask_ratios.numel() * mask_p + torch.rand(1).item()))
        mask_threshold = torch.topk(mask_ratios, topk, largest=False).values.max().item()
        mask = mask_ratios <= mask_threshold
        target_ids = torch.where(mask, input_ids, -100)
        input_ids = torch.where(mask, replacement_ids, input_ids)
        real_mask_p = mask.float().mean().item() if mask.numel() > 0 else 0.0
        return input_ids, target_ids, real_mask_p


# ===== CausalDataset =====
class CausalDataset(BaseDataset):
    def __init__(self, shard_dir, tokenizer, args, seq_length, rank=None, world_size=None):
        super().__init__(shard_dir, seq_length, tokenizer, args, rank, world_size)
        self.n_special_tokens = getattr(args, "n_special_tokens", 16)
        self.vocab_size = int(getattr(args, "vocab_size", tokenizer.get_vocab_size() if hasattr(tokenizer, "get_vocab_size") else 32000))
        self.cls_index = tokenizer.token_to_id("<s>") if tokenizer.token_to_id("<s>") is not None else 1
        self.pad_index = tokenizer.token_to_id("<pad>") if tokenizer.token_to_id("<pad>") is not None else 0

        if not (0 <= self.pad_index < self.vocab_size):
            self.pad_index = 0

    def __len__(self):
        return len(self.shard_indices)

    def __getitem__(self, index):
        """Return (input_ids, target_ids, attention_mask, mask_p=0.0) for one
        segment, framed as next-token prediction.

        input_ids = [CLS] + tokens (padded); target_ids = tokens + [-100]
        (padded) — target_ids is input_ids shifted left by one position, so
        the target at position i is the token that should be predicted after
        seeing input up to position i.

        The attention mask follows the same inverted convention as
        MaskedDataset: True marks positions to mask OUT, not positions that
        are attended to; within the valid prefix it's lower-triangular
        (causal).
        """
        tokens = self._load_segment(index)

        if tokens.numel() == 0:
            tokens = torch.tensor([], dtype=torch.long)

        # Reserve CLS
        seq_available = min(self.seq_length - 1, tokens.numel())
        tokens = tokens[:seq_available].clamp(0, self.vocab_size - 1)

        if self.counts[index] is None:
            self.counts[index] = torch.zeros_like(tokens)
        if tokens.numel() > 0:
            self.counts[index][: tokens.numel()] += 1

        # Shifted target
        # Post-pad length
        input_ids_full = torch.cat([torch.tensor([self.cls_index], dtype=torch.long), tokens], dim=0)
        target_ids_full = torch.cat([tokens, torch.tensor([-100], dtype=torch.long)], dim=0)

        # Pad sequence
        pad_len = self.seq_length - input_ids_full.numel()
        if pad_len > 0:
            input_ids_full = torch.cat([input_ids_full, torch.full((pad_len,), self.pad_index, dtype=torch.long)], dim=0)
            target_ids_full = torch.cat([target_ids_full, torch.full((pad_len,), -100, dtype=torch.long)], dim=0)
        else:
            input_ids_full = input_ids_full[: self.seq_length]
            target_ids_full = target_ids_full[: self.seq_length]

        # Clamp vocab
        input_ids_full = input_ids_full.clamp(0, self.vocab_size - 1)

        # Causal mask
        valid_len = (input_ids_full != self.pad_index).sum().item()
        att = torch.zeros((self.seq_length, self.seq_length), dtype=torch.bool)
        if valid_len > 0:
            # Valid region
            att[:valid_len, :valid_len] = torch.tril(torch.ones((valid_len, valid_len), dtype=torch.bool))
        # Invert mask
        mask_out = ~att

        return input_ids_full, target_ids_full, mask_out, torch.tensor(0.0, dtype=torch.float)


# ===== ValidationDataset =====
class ValidationDataset(MaskedDataset):
    def __init__(self, shard_dir, tokenizer, args, rank=None, world_size=None, seed=42):
        super().__init__(shard_dir, tokenizer, args, args.seq_length, rank, world_size)
        rng = random.Random(rank if rank is not None else seed)
        rng.shuffle(self.shard_indices)


# ===== Attach helper =====
MaskedDataset.show_random_item = show_random_item
CausalDataset.show_random_item = show_random_item
ValidationDataset.show_random_item = show_random_item

__all__ = ["MaskedDataset", "CausalDataset", "ValidationDataset"]


