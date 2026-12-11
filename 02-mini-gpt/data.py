"""
Dataset utilities: turn a 1-D stream of token ids into (input, target) blocks for
next-token prediction, and wrap them in shuffled, batched DataLoaders.

The token streams are produced once by prepare_data.py from the Assignment 1 corpus.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


class TokenBlockDataset(Dataset):
    """Non-overlapping blocks of `seq_len` tokens taken from one long token stream.

    Block i reads stream[i*T : i*T + T + 1] and splits it into
        x = stream[i*T     : i*T + T]       model input
        y = stream[i*T + 1 : i*T + T + 1]   targets: the same tokens shifted left by one
    so y[t] is the token that follows x[t]. There are (N - 1) // T blocks, which
    guarantees that the last target token exists.
    """

    def __init__(self, tokens: torch.Tensor, seq_len: int):
        if tokens.dim() != 1:
            raise ValueError("expected a 1-D token stream")
        self.tokens = tokens
        self.seq_len = seq_len
        self.n_blocks = (len(tokens) - 1) // seq_len
        if self.n_blocks <= 0:
            raise ValueError(f"stream of {len(tokens)} tokens is too short for seq_len={seq_len}")

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = i * self.seq_len
        chunk = self.tokens[start : start + self.seq_len + 1].long()   # stored as int32 on disk
        return chunk[:-1], chunk[1:]


def load_tokens(data_dir: Path, split: str) -> torch.Tensor:
    """Load the `train` or `val` token stream written by prepare_data.py."""
    return torch.load(Path(data_dir) / f"{split}_tokens.pt", weights_only=True)


def make_loader(tokens: torch.Tensor, seq_len: int, batch_size: int, train: bool,
                seed: int = 42) -> DataLoader:
    """Batch the blocks of a token stream.

    train=True: reshuffle every epoch with a seeded generator (so every experiment sees the
    same batch order) and drop the last incomplete batch so all batches have equal size.
    train=False: fixed order, keep every block, for evaluation.
    """
    dataset = TokenBlockDataset(tokens, seq_len)
    if train:
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True,
                          generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
