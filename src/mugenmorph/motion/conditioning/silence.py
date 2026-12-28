"""Estimate pauses from speech energy and the recording noise floor."""
import numpy as np


def hybrid_silence_record(waveform: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, dict]:
    """Detect pauses across the complete recording."""
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    db = frame_rms_dbfs(waveform, sample_rate, fps=100)
    l95 = float(np.percentile(db, 95))
    peak = float(np.abs(waveform).max())
    requested = float(np.clip(-25-l95, 0, 30))
    gain = min(requested, max(0., -1-20*np.log10(max(peak, 1e-6))))
    metadata = noise_aware_threshold(db, gain)
    metadata.update({"l95_dbfs": l95,
                     "gain_db": gain, "requested_gain_db": requested,
                     "duration_seconds": len(waveform)/sample_rate,
                     "energy_hop_ms": 10, "energy_window_ms": 40,
                     "enter_ms": 100, "exit_ms": 20, "hysteresis_db": 3})
    return absolute_pause(db+gain, threshold_dbfs=metadata["threshold_dbfs"],
                          enter_frames=10, exit_frames=2), metadata


def sample_hybrid_silence(states: np.ndarray, frame_times: np.ndarray,
                          duration_seconds: float) -> np.ndarray:
    """Sample the pause mask with one frame of rounding tolerance at 30 fps."""
    times = np.asarray(frame_times, dtype=float).reshape(-1)
    if not len(states) or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("invalid silence timeline")
    if len(times) and times.max() > duration_seconds+1/30+1e-6:
        raise ValueError("motion/prosody overruns complete source audio by more than one frame")
    indices = np.clip(np.rint(times*100).astype(int), 0, len(states)-1)
    return states[indices].astype(np.float32)


def noise_aware_threshold(dbfs: np.ndarray, gain_db: float = 0.0) -> dict:
    """Estimate a pause threshold from quiet frames in the recording.

    Use the 80th percentile of frames at least 20 dB below the 95th percentile
    to reduce the influence of digital silence. Fall back to −55 dBFS if too
    few frames qualify or the dynamic range is too small.
    """
    values = np.asarray(dbfs, dtype=float).reshape(-1)
    if not len(values) or not np.isfinite(values).all() or not np.isfinite(gain_db):
        raise ValueError("expected finite full-record energy and gain")
    q20, q95 = np.percentile(values, [20, 95])
    low = values[values <= q95-20]
    reliable = bool(q95-q20 >= 15 and len(low)/len(values) >= .05)
    noise = float(np.percentile(low, 80)) if len(low) else float(q20)
    threshold = max(-55., min(noise+gain_db+6, q95+gain_db-20)) if reliable else -55.
    return {"noise_q20_dbfs": float(q20), "dynamic_range_db": float(q95-q20),
            "noise_upper_floor_dbfs": noise, "low_population_fraction": len(low)/len(values),
            "noise_estimate_usable": reliable, "threshold_dbfs": float(threshold)}


def frame_rms_dbfs(waveform: np.ndarray, sample_rate: int, fps: float = 30.0,
                   window_ms: float = 40.0) -> np.ndarray:
    waveform = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError("expected finite nonempty waveform")
    if sample_rate <= 0 or fps <= 0 or window_ms <= 0:
        raise ValueError("rates and window must be positive")
    width = max(1, round(sample_rate * window_ms / 1000))
    centers = np.rint(np.arange(int(np.ceil(len(waveform) * fps / sample_rate)))
                      * sample_rate / fps).astype(int)
    indices = centers[:, None] + np.arange(width)[None] - width // 2
    frames = waveform[np.clip(indices, 0, len(waveform) - 1)]
    return 20 * np.log10(np.maximum(np.sqrt(np.mean(frames ** 2, axis=1)), 1e-6))


def absolute_pause(dbfs: np.ndarray, threshold_dbfs: float = -55.0,
                   hysteresis_db: float = 3.0, enter_frames: int = 3,
                   exit_frames: int = 1) -> np.ndarray:
    """Detect pauses with separate entry and exit thresholds.

    Initialize from the first frame, then change state only after the required
    number of consecutive frames crosses the relevant threshold.
    """
    dbfs = np.asarray(dbfs, dtype=float).reshape(-1)
    if not len(dbfs) or not np.isfinite(dbfs).all():
        raise ValueError("expected finite nonempty energy")
    if hysteresis_db < 0 or enter_frames < 1 or exit_frames < 1:
        raise ValueError("invalid hysteresis or confirmation duration")
    state = bool(dbfs[0] < threshold_dbfs)
    count = 0
    result = np.zeros(len(dbfs), dtype=np.int8)
    for i, energy in enumerate(dbfs):
        evidence = energy > threshold_dbfs + hysteresis_db if state else energy < threshold_dbfs
        count = count + 1 if evidence else 0
        if count >= (exit_frames if state else enter_frames):
            state = not state
            count = 0
        result[i] = state
    return result
