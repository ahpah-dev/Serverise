"""Zero-waste First-Fit Decreasing (FFD) sequence packing and binary shard caching."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


@dataclass
class PackedShardStats:
    shard_dir: str
    num_examples: int
    num_packed_bins: int
    max_seq_len: int
    total_real_tokens: int
    total_capacity_tokens: int
    packing_efficiency_pct: float
    avg_examples_per_bin: float
    padded_flops_saved_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def pack_sequences_ffd(
    tokenized_examples: Iterable[list[int]],
    max_seq_len: int,
    pad_token_id: int = 0,
    eos_token_id: int | None = None,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], PackedShardStats]:
    """
    Pack variable-length token sequences into dense fixed-capacity bins via First-Fit Decreasing.

    Returns:
      - bins_tokens: list of token_id lists of length `max_seq_len`
      - bins_labels: list of target label lists (`-100` on pad / cross-document boundaries)
      - bins_doc_ids: list of document segment IDs per token (`0` for pad, `1..k` per packed example)
      - stats: PackedShardStats summary
    """
    sequences: list[list[int]] = []
    for seq in tokenized_examples:
        if not seq:
            continue
        s = list(seq[:max_seq_len])
        if eos_token_id is not None and s[-1] != eos_token_id and len(s) < max_seq_len:
            s.append(eos_token_id)
        if len(s) >= 2:
            sequences.append(s)

    # Sort descending for optimal FFD packing density
    sequences.sort(key=len, reverse=True)

    bins: list[list[list[int]]] = []
    bin_remaining: list[int] = []

    for seq in sequences:
        need = len(seq)
        placed = False
        for idx, rem in enumerate(bin_remaining):
            if rem >= need:
                bins[idx].append(seq)
                bin_remaining[idx] = rem - need
                placed = True
                break
        if not placed:
            bins.append([seq])
            bin_remaining.append(max_seq_len - need)

    bins_tokens: list[list[int]] = []
    bins_labels: list[list[int]] = []
    bins_doc_ids: list[list[int]] = []
    total_real = 0

    for b in bins:
        toks: list[int] = []
        lbls: list[int] = []
        docs: list[int] = []
        for doc_idx, seq in enumerate(b, start=1):
            total_real += len(seq)
            toks.extend(seq)
            # First token of each packed document has no prior context inside this doc -> -100 on next-token shift
            # Standard causal shift happens in trainer: targets = labels[1:], so mark first token of doc as -100
            doc_lbl = [-100] + seq[1:]
            lbls.extend(doc_lbl)
            docs.extend([doc_idx] * len(seq))

        pad_len = max_seq_len - len(toks)
        if pad_len > 0:
            toks.extend([pad_token_id] * pad_len)
            lbls.extend([-100] * pad_len)
            docs.extend([0] * pad_len)

        bins_tokens.append(toks)
        bins_labels.append(lbls)
        bins_doc_ids.append(docs)

    num_bins = max(1, len(bins_tokens))
    num_ex = len(sequences)
    cap = num_bins * max_seq_len
    efficiency = (total_real / cap * 100.0) if cap > 0 else 0.0
    naive_cap = max(1, num_ex * max_seq_len)
    naive_efficiency = total_real / naive_cap * 100.0
    flops_saved = max(0.0, (1.0 - (num_bins / max(1, num_ex))) * 100.0)

    stats = PackedShardStats(
        shard_dir="",
        num_examples=num_ex,
        num_packed_bins=len(bins_tokens),
        max_seq_len=max_seq_len,
        total_real_tokens=total_real,
        total_capacity_tokens=cap if len(bins_tokens) > 0 else 0,
        packing_efficiency_pct=round(efficiency, 2),
        avg_examples_per_bin=round(num_ex / num_bins, 2) if len(bins_tokens) > 0 else 0.0,
        padded_flops_saved_pct=round(max(flops_saved, efficiency - naive_efficiency), 2),
    )
    return bins_tokens, bins_labels, bins_doc_ids, stats


def save_packed_shard(
    shard_dir: Path,
    bins_tokens: list[list[int]],
    bins_labels: list[list[int]],
    bins_doc_ids: list[list[int]],
    stats: PackedShardStats,
) -> PackedShardStats:
    shard_dir.mkdir(parents=True, exist_ok=True)
    tok_arr = np.asarray(bins_tokens, dtype=np.int32)
    lbl_arr = np.asarray(bins_labels, dtype=np.int32)
    doc_arr = np.asarray(bins_doc_ids, dtype=np.int16)

    np.save(shard_dir / "tokens.npy", tok_arr)
    np.save(shard_dir / "labels.npy", lbl_arr)
    np.save(shard_dir / "doc_ids.npy", doc_arr)

    stats.shard_dir = str(shard_dir)
    (shard_dir / "manifest.json").write_text(json.dumps(stats.to_dict(), indent=2), encoding="utf-8")
    return stats


def build_packed_attention_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """
    Build a 4D additive causal attention mask [B, 1, S, S] preventing cross-document attention leaks
    inside packed sequences while maintaining causal masking.
    """
    bsz, seq_len = doc_ids.shape
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=doc_ids.device))
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    non_pad = doc_ids.unsqueeze(2) > 0
    allowed = causal.unsqueeze(0) & same_doc & non_pad
    # Ensure pad tokens can attend to themselves to prevent NaN in softmax
    eye = torch.eye(seq_len, dtype=torch.bool, device=doc_ids.device).unsqueeze(0)
    allowed = allowed | (eye & (~non_pad))
    mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32, device=doc_ids.device)
    mask.masked_fill_(~allowed.unsqueeze(1), float("-inf"))
    return mask


class PackedShardDataset:
    """Zero-copy memory-mapped reader for packed binary training shards."""

    def __init__(self, shard_dir: str | Path) -> None:
        self.shard_dir = Path(shard_dir)
        self.tokens = np.load(self.shard_dir / "tokens.npy", mmap_mode="r")
        self.labels = np.load(self.shard_dir / "labels.npy", mmap_mode="r")
        self.doc_ids = np.load(self.shard_dir / "doc_ids.npy", mmap_mode="r")
        self.manifest = json.loads((self.shard_dir / "manifest.json").read_text(encoding="utf-8"))

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def get_batch(self, indices: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = np.asarray(indices, dtype=np.int64)
        x = torch.from_numpy(np.array(self.tokens[idx], dtype=np.int64)).to(device, non_blocking=True)
        y = torch.from_numpy(np.array(self.labels[idx], dtype=np.int64)).to(device, non_blocking=True)
        d = torch.from_numpy(np.array(self.doc_ids[idx], dtype=np.int64)).to(device, non_blocking=True)
        return x, y, d
