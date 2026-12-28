from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def sinusoidal_embedding(values: torch.Tensor, dimension: int) -> torch.Tensor:
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(10_000) * torch.arange(half, device=values.device) / max(half - 1, 1)
    )
    angles = values.float().unsqueeze(-1) * frequencies
    embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return F.pad(embedding, (0, dimension - embedding.shape[-1]))


class MaskedCrossAttention(nn.Module):
    def __init__(self, dimension: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dimension % heads:
            raise ValueError("embedding dimension must be divisible by head count")
        self.heads = heads
        self.head_dim = dimension // heads
        self.scale = self.head_dim**-0.5
        self.query = nn.Linear(dimension, dimension)
        self.key = nn.Linear(dimension, dimension)
        self.value = nn.Linear(dimension, dimension)
        self.output = nn.Linear(dimension, dimension)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self, queries: torch.Tensor, condition: torch.Tensor, allowed: torch.Tensor,
        *, allow_empty: bool = False,
    ) -> torch.Tensor:
        q = self._split(self.query(queries))
        k = self._split(self.key(condition))
        v = self._split(self.value(condition))
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask = allowed[:, None, :, :]
        has_context = mask.any(dim=-1)
        if not allow_empty and (~has_context).any():
            raise ValueError("every query needs at least one allowed conditioning token")
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        weights = self.dropout(logits.softmax(dim=-1))
        attended = torch.matmul(weights, v).transpose(1, 2).contiguous()
        attended = attended.reshape(queries.shape[0], queries.shape[1], -1)
        result = self.output(attended)
        # Mask after projection so the output bias cannot leak into empty queries.
        return result.masked_fill(~has_context[:, 0, :, None], 0) if allow_empty else result


class DenoiserBlock(nn.Module):
    def __init__(self, dimension: int, heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dimension)
        self.self_attention = nn.MultiheadAttention(
            dimension, heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(dimension)
        self.cross_attention = MaskedCrossAttention(dimension, heads, dropout)
        self.ff_norm = nn.LayerNorm(dimension)
        self.feedforward = nn.Sequential(
            nn.Linear(dimension, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dimension),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        history_length: int,
        condition: torch.Tensor,
        condition_allowed: torch.Tensor,
        token_padding_mask: torch.Tensor | None = None,
        condition_required: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized = self.self_norm(tokens)
        attended, _ = self.self_attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=token_padding_mask,
            need_weights=False,
        )
        tokens = tokens + attended
        future = tokens[:, history_length:]
        if condition_required is not None:
            required = condition_required
            if required.shape != condition_allowed.shape[:2] or required.dtype != torch.bool:
                raise ValueError("condition requirement must be bool [batch,future_queries]")
            if token_padding_mask is not None:
                required = required & ~token_padding_mask[:, history_length:]
            if ((~condition_allowed.any(-1)) & required).any():
                raise ValueError("valid future queries need conditioning context")
            update = self.cross_attention(self.cross_norm(future), condition, condition_allowed,
                                          allow_empty=True)
        elif token_padding_mask is not None:
            # Fully observed tokens need no padding mask.
            if ((~condition_allowed.any(-1)) & ~token_padding_mask[:, history_length:]).any():
                raise ValueError("valid future queries need conditioning context")
            update = self.cross_attention(self.cross_norm(future), condition, condition_allowed,
                                          allow_empty=True)
        else:
            update = self.cross_attention(self.cross_norm(future), condition, condition_allowed)
        future = future + update
        tokens = torch.cat((tokens[:, :history_length], future), dim=1)
        return tokens + self.feedforward(self.ff_norm(tokens))
