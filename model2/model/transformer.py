"""
model/transformer.py
--------------------
Full Transformer Language Model implemented from scratch in PyTorch.

Components
----------
- TokenEmbedding     – learnable token embeddings
- PositionalEncoding – sinusoidal positional encoding
- MultiHeadAttention – scaled dot-product multi-head self-attention
- FeedForward        – position-wise FFN with GELU activation
- TransformerBlock   – one decoder block (self-attn + FFN + residuals)
- TransformerLM      – stacked decoder with causal mask, output head
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


# ---------------------------------------------------------------------------
# Token Embedding
# ---------------------------------------------------------------------------

class TokenEmbedding(nn.Module):
    """Learnable embedding layer scaled by √d_model (Vaswani et al., 2017)."""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.embed   = nn.Embedding(vocab_size, d_model, padding_idx=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, T)
        return self.embed(x) * math.sqrt(self.d_model)            # (B, T, D)


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_seq_len, d_model)                    # (T, D)
        pos = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)  # (T,1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)                                       # (1, T, D)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # (B, T, D)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Multi-Head Attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """
    Multi-head scaled dot-product attention with optional causal mask.

    Q, K, V are obtained by projecting the input with separate linear layers.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k     = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(p=dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, D) → (B, H, T, d_k)"""
        B, T, _ = x.shape
        x = x.view(B, T, self.n_heads, self.d_k)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, H, T, d_k) → (B, T, D)"""
        B, H, T, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(B, T, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        Q = self._split_heads(self.W_q(x))   # (B, H, T, d_k)
        K = self._split_heads(self.W_k(x))
        V = self._split_heads(self.W_v(x))

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B,H,T,T)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        context = torch.matmul(attn_weights, V)       # (B, H, T, d_k)
        return self.W_o(self._merge_heads(context))   # (B, T, D)


# ---------------------------------------------------------------------------
# Feed-Forward Network
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    """Position-wise two-layer FFN with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Transformer Block (Decoder Only)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """
    Single causal (decoder) transformer block:
      x → LayerNorm → MultiHeadAttention → residual
        → LayerNorm → FeedForward        → residual
    Pre-LN variant for training stability.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ff   = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask=mask)
        x = x + self.ff(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Transformer Language Model
# ---------------------------------------------------------------------------

class TransformerLM(nn.Module):
    """
    Causal (decoder-only) Transformer Language Model.

    Input  : token ids of shape (B, T)
    Output : logits     of shape (B, T, V)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.token_emb = TokenEmbedding(cfg.vocab_size, cfg.d_model)
        self.pos_enc   = PositionalEncoding(cfg.d_model, cfg.max_seq_len, cfg.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.ln_f  = nn.LayerNorm(cfg.d_model)                    # final layer norm
        self.head  = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying: output projection shares weights with embedding
        self.head.weight = self.token_emb.embed.weight

        self._init_weights()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    # ------------------------------------------------------------------
    # Causal mask
    # ------------------------------------------------------------------

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """Lower-triangular mask of shape (1, 1, T, T)."""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)   # broadcast over (B, H)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,                          # (B, T)
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:                            # (B, T, V)
        B, T = x.shape
        if mask is None:
            mask = self._causal_mask(T, x.device)

        emb = self.token_emb(x)                  # (B, T, D)
        emb = self.pos_enc(emb)                  # (B, T, D)

        h = emb
        for block in self.blocks:
            h = block(h, mask=mask)

        h      = self.ln_f(h)                    # (B, T, D)
        logits = self.head(h)                    # (B, T, V)
        return logits

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
