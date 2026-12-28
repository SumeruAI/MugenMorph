"""Ordered motion history for autoregressive sampling."""
from __future__ import annotations

import torch
from torch import nn


class OrderedHistoryCompressor(nn.Module):
    """Compress older history in order while preserving recent tokens at full resolution."""

    def __init__(self, width: int, recent_tokens: int, stride: int):
        super().__init__()
        self.recent_tokens = recent_tokens
        self.stride = stride
        self.reduce = nn.Conv1d(width, width, stride, stride=stride)

    def forward(self, history: torch.Tensor, valid: torch.Tensor | None = None):
        recent = self.recent_tokens
        older_count = history.shape[1] - recent
        if older_count < 0 or older_count % self.stride:
            raise ValueError("history must contain whole ordered memory blocks")
        # Positions are original token ages, not compressed-array indices.
        positions = torch.arange(-recent, 0, device=history.device, dtype=history.dtype)
        if valid is not None:
            from .history_validity import validate_history_valid
            validate_history_valid(valid, history)
            history = history.masked_fill(~valid[..., None], 0)
        if not older_count:
            return (history, positions) if valid is None else (history, positions, valid)
        memory = self.reduce(history[:, :older_count].transpose(1, 2)).transpose(1, 2)
        ages = (torch.arange(memory.shape[1], device=history.device, dtype=history.dtype)
                * self.stride - history.shape[1] + (self.stride - 1) / 2)
        output = torch.cat((memory, history[:, -recent:]), 1)
        positions = torch.cat((ages, positions))
        if valid is None:
            return output, positions
        compressed_valid = torch.cat((valid[:, :older_count].reshape(len(valid), -1, self.stride).any(-1), valid[:, -recent:]), 1)
        return output.masked_fill(~compressed_valid[..., None], 0), positions, compressed_valid
