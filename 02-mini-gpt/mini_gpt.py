"""
Mini-GPT: a small decoder-only transformer language model, written from scratch in PyTorch.

Architecture (pre-LayerNorm, GPT-2 style):

    token ids ──► token embedding + learned positional embedding ──► dropout
              ──► n_layer x Block:   x = x + Attention(LayerNorm(x))
                                     x = x + MLP(LayerNorm(x))
              ──► final LayerNorm ──► linear head (weights tied to the token embedding)
              ──► logits over the vocabulary, one distribution per position

The attention is causal: position t can only attend to positions <= t, so the logits at
position t are a prediction of token t+1 that never sees the answer.

This module also provides the loss used everywhere (next_token_loss) and checkpoint
save/load helpers.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257   # GPT-2 BPE vocabulary, same tokenizer as Assignment 1
    block_size: int = 128     # maximum context length (= training sequence length)
    n_layer: int = 2          # number of transformer blocks
    n_head: int = 4           # attention heads per block
    n_embd: int = 128         # embedding / hidden size
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a lower-triangular (causal) mask."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError(f"n_embd ({cfg.n_embd}) must be divisible by n_head ({cfg.n_head})")
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # A single linear layer produces queries, keys and values for all heads at once.
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # causal_mask[i, j] is True when position i may attend to position j (j <= i).
        # It is derived from the config, so it is not stored in checkpoints.
        causal_mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, cfg.block_size, cfg.block_size),
                             persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): every head attends independently.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product scores, scaled by 1/sqrt(head_dim) so the softmax does not
        # saturate as the head size grows. Shape: (B, n_head, T, T).
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Block attention to future positions before the softmax.
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))

        out = weights @ v                                   # (B, n_head, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # concatenate the heads
        return self.resid_dropout(self.proj(out))


class MLP(nn.Module):
    """Position-wise feed-forward network: expand 4x, GELU, project back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.act = nn.GELU()
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(self.act(self.fc(x))))


class Block(nn.Module):
    """One transformer block with pre-LayerNorm residual connections."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """Decoder-only transformer that maps token ids (B, T) to next-token logits (B, T, vocab)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # learned positional embeddings
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying (as in GPT-2): the output layer reuses the token embedding matrix.
        # With a 50,257-token vocabulary this matrix is most of the model, so tying halves it.
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # GPT-2 initialisation. PyTorch's default N(0, 1) embedding init makes the tied output
        # logits huge (initial loss ~88 instead of ln(50257) ~ 10.8), so use N(0, 0.02).
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        positions = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))                  # (B, T, vocab_size)

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        # parameters() yields each tensor once, so the tied embedding/head matrix is counted once.
        total = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            total -= self.tok_emb.weight.numel() + self.pos_emb.weight.numel()
        return total


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy between the predicted distribution at every position and the true next token."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction=reduction)


def save_checkpoint(path: Path, model: MiniGPT, optimizer: torch.optim.Optimizer | None = None,
                    **metadata) -> None:
    """Save weights, optimizer state, the model config (as a plain dict) and any extra metadata.

    Only tensors and plain Python types are stored, so the file can be opened with
    torch.load(..., weights_only=True).
    """
    payload = {"model_config": asdict(model.cfg), "model_state_dict": model.state_dict()}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    payload.update(metadata)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[MiniGPT, dict]:
    """Rebuild a MiniGPT from a checkpoint and move it to `device`.

    The file is always read onto the CPU first, so a checkpoint written on one device
    (e.g. Apple MPS) can be opened on any machine. Returns (model, raw checkpoint dict);
    the dict still holds the optimizer state and training history.
    """
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = MiniGPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device), ckpt
