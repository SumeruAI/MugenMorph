from __future__ import annotations

import numpy as np


def _moving_average(values: np.ndarray, width: int) -> np.ndarray:
    width = max(1, int(width))
    left = width // 2
    right = width - 1 - left
    padded = np.pad(values, (left, right), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def _sample_frames(
    waveform: np.ndarray,
    sample_rate: int,
    frame_times: np.ndarray,
    window_samples: int,
) -> np.ndarray:
    half = window_samples // 2
    padded = np.pad(waveform, (half, half), mode="constant")
    centers = np.rint(frame_times * sample_rate).astype(np.int64) + half
    offsets = np.arange(-half, window_samples - half)
    indices = np.clip(centers[:, None] + offsets[None, :], 0, len(padded) - 1)
    return padded[indices]


def extract_prosody(
    waveform: np.ndarray,
    sample_rate: int,
    frame_times: np.ndarray,
    *,
    fmin: float = 50.0,
    fmax: float = 500.0,
    energy_window_ms: float = 40.0,
    local_window_frames: int = 15,
    pause_relative_threshold: float = 0.1,
    include_hybrid_silence: bool = False,
    complete_waveform: np.ndarray | None = None,
    source_start_seconds: float = 0.0,
) -> np.ndarray:
    """Align seven prosody features to the requested motion frames.

    Interpolate pitch from a 100 Hz track. When requested, append a pause
    indicator computed over the full recording as the eighth channel.
    """

    import torch
    import torchaudio

    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    frame_times = np.asarray(frame_times, dtype=np.float64).reshape(-1)
    if sample_rate <= 0 or not len(waveform) or not len(frame_times):
        raise ValueError("waveform, sample rate, and frame times must be non-empty")
    if np.any(np.diff(frame_times) < 0):
        raise ValueError("frame times must be monotonic")

    window_samples = max(32, round(sample_rate * energy_window_ms / 1000))
    frames = _sample_frames(waveform, sample_rate, frame_times, window_samples)
    energy = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)).astype(np.float32)

    pitch_rate = 100.0
    pitch = torchaudio.functional.detect_pitch_frequency(
        torch.from_numpy(waveform)[None],
        sample_rate,
        frame_time=1.0 / pitch_rate,
        win_length=30,
        freq_low=int(fmin),
        freq_high=int(min(fmax, sample_rate / 2 - 1)),
    )[0].numpy()
    pitch_times = np.arange(len(pitch), dtype=np.float64) / pitch_rate
    f0 = np.interp(frame_times, pitch_times, pitch, left=0, right=0)
    log_f0 = np.where(f0 > 0, np.log(np.maximum(f0, 1e-6)), 0).astype(np.float32)
    delta_log_f0 = np.diff(log_f0, prepend=log_f0[:1])
    delta_energy = np.diff(energy, prepend=energy[:1])
    local_energy = _moving_average(energy, local_window_frames).astype(np.float32)
    harmonicity = energy / np.maximum(local_energy, 1e-6)
    speech_rate = _moving_average(np.abs(delta_energy), local_window_frames).astype(np.float32)
    voiced_energy = energy[energy > 0]
    reference = np.median(voiced_energy) if len(voiced_energy) else 0.0
    pause = (energy < pause_relative_threshold * max(reference, 1e-6)).astype(np.float32)
    output = np.stack(
        (log_f0, energy, delta_log_f0, delta_energy, harmonicity, speech_rate, pause),
        axis=-1,
    ).astype(np.float32)
    if output.shape != (len(frame_times), 7) or not np.isfinite(output).all():
        raise ValueError("invalid prosody features")
    if include_hybrid_silence:
        from .silence import hybrid_silence_record, sample_hybrid_silence
        states, metadata = hybrid_silence_record(
            waveform if complete_waveform is None else complete_waveform, sample_rate
        )
        extra = sample_hybrid_silence(states, frame_times+source_start_seconds,
                                      metadata["duration_seconds"])
        output = np.concatenate((output, extra[:, None]), axis=1)
    return output
