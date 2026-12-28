from __future__ import annotations

import math

import torch


def build_interval_overlap_attention_mask(
    *,
    query_spans: torch.Tensor,
    condition_spans: torch.Tensor,
    condition_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match half-open query/condition intervals by positive-width overlap.

    Query spans have shape [queries, 2] or [batch, queries, 2]. Condition spans
    have shape [batch, conditions, 2]. Touching endpoints alone do not overlap.
    """

    if query_spans.ndim == 2:
        query_spans = query_spans.unsqueeze(0)
    if condition_spans.ndim == 2:
        condition_spans = condition_spans.unsqueeze(0)
    if query_spans.ndim != 3 or query_spans.shape[-1] != 2:
        raise ValueError("query spans must be [queries,2] or [batch,queries,2]")
    if condition_spans.ndim != 3 or condition_spans.shape[-1] != 2:
        raise ValueError("condition spans must be [batch,conditions,2]")
    batch = max(query_spans.shape[0], condition_spans.shape[0])
    queries = query_spans.expand(batch, -1, -1)
    conditions = condition_spans.expand(batch, -1, -1)
    allowed = (
        (queries[:, :, None, 0] < conditions[:, None, :, 1])
        & (conditions[:, None, :, 0] < queries[:, :, None, 1])
    )
    if condition_padding_mask is not None:
        allowed &= ~condition_padding_mask.expand(batch, -1)[:, None, :]
    return allowed


def build_temporal_cross_attention_mask(
    *,
    latent_frame_indices: torch.Tensor,
    audio_frame_indices: torch.Tensor,
    text_spans: torch.Tensor,
    audio_window_xi: float = 1.0,
    audio_padding_mask: torch.Tensor | None = None,
    text_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return an allowed-attention mask for audio followed by text tokens.

    Both ends of each text span are inclusive motion-frame indices.
    A True entry in [batch, latent tokens, audio + text] permits attention.
    """

    if latent_frame_indices.ndim == 1:
        latent_frame_indices = latent_frame_indices.unsqueeze(0)
    if audio_frame_indices.ndim == 1:
        audio_frame_indices = audio_frame_indices.unsqueeze(0)
    if text_spans.ndim == 2:
        text_spans = text_spans.unsqueeze(0)
    batch = max(latent_frame_indices.shape[0], audio_frame_indices.shape[0], text_spans.shape[0])
    latent_frame_indices = latent_frame_indices.expand(batch, -1)
    audio_frame_indices = audio_frame_indices.expand(batch, -1)
    text_spans = text_spans.expand(batch, -1, -1)

    latent_count = latent_frame_indices.shape[1]
    audio_count = audio_frame_indices.shape[1]
    radius = max(0, math.ceil(audio_window_xi * audio_count / latent_count))

    distance = (latent_frame_indices[..., None] - audio_frame_indices[:, None, :]).abs()
    nearest = distance.argmin(dim=-1)
    audio_indices = torch.arange(audio_count, device=distance.device)
    audio_allowed = (audio_indices[None, None, :] - nearest[..., None]).abs() <= radius

    starts = text_spans[:, None, :, 0]
    ends = text_spans[:, None, :, 1]
    frames = latent_frame_indices[..., None]
    text_allowed = (starts <= frames) & (frames <= ends) & (ends >= starts)

    if audio_padding_mask is not None:
        audio_allowed &= ~audio_padding_mask.expand(batch, -1)[:, None, :]
    if text_padding_mask is not None:
        text_allowed &= ~text_padding_mask.expand(batch, -1)[:, None, :]
    return torch.cat((audio_allowed, text_allowed), dim=-1)
