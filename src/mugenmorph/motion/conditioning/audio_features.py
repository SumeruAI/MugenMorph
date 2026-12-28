from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch


@torch.no_grad()
def extract_hubert_large_30fps(
    model: torch.nn.Module,
    waveform: np.ndarray,
    frames: int,
    device: str | torch.device,
    *,
    chunk_seconds: float = 20.0,
    context_seconds: float = 1.0,
    use_fp16: bool = False,
) -> np.ndarray:
    """Extract 1,024 HuBERT features per frame and align them to 30 fps."""

    from scipy.interpolate import interp1d

    device = torch.device(device)
    samples = torch.as_tensor(np.asarray(waveform, dtype=np.float32).reshape(-1))
    if samples.numel() < 1 or frames < 1 or not torch.isfinite(samples).all():
        raise ValueError("waveform and frame count must be finite and nonempty")
    samples = (samples - samples.mean()) / (samples.var() + 1e-7).sqrt()
    core_samples = max(1, round(chunk_seconds * 16_000))
    context_samples = max(0, round(context_seconds * 16_000))
    hidden_parts = []
    hubert = getattr(model, "hubert", model)
    for core_start in range(0, samples.numel(), core_samples):
        core_end = min(samples.numel(), core_start + core_samples)
        extended_start = max(0, core_start - context_samples)
        extended_end = min(samples.numel(), core_end + context_samples)
        chunk = samples[extended_start:extended_end][None].to(device)
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_fp16 and device.type == "cuda"
            else nullcontext()
        )
        with autocast:
            hidden = hubert(chunk)[0][0].float()
        left = round(
            (core_start - extended_start) / (extended_end - extended_start) * len(hidden)
        )
        right = round(
            (core_end - extended_start) / (extended_end - extended_start) * len(hidden)
        )
        right = max(left + 1, min(len(hidden), right))
        hidden_parts.append(hidden[left:right].cpu())
    features = torch.cat(hidden_parts).numpy()
    if features.ndim != 2 or features.shape[1] != 1024:
        raise ValueError(f"unexpected HuBERT feature shape: {features.shape}")
    if len(features) != frames:
        if len(features) == 1:
            features = np.repeat(features, frames, axis=0)
        else:
            old_times = np.linspace(0.0, 1.0, len(features))
            new_times = np.linspace(0.0, 1.0, frames)
            features = interp1d(old_times, features, axis=0)(new_times)
    features = np.asarray(features, dtype=np.float32)
    if features.shape != (frames, 1024) or not np.isfinite(features).all():
        raise ValueError(f"invalid resampled HuBERT features: {features.shape}")
    return features
