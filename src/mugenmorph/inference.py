"""Generate portrait motion from a complete speech recording."""
import numpy as np

from .seeds import draw_seed
from .settings import FPS, SAMPLE_RATE, WINDOW_FRAMES, WINDOW_SAMPLES

_WEIGHTS = np.exp(-0.5 * (np.arange(-1, 2, dtype=np.float32) / 0.65) ** 2)
_WEIGHTS /= _WEIGHTS.sum()


def smooth_motion(motion):
    if len(motion) == 1:
        return motion.copy()
    padded = np.pad(motion, ((1, 1), (0, 0)), mode="edge")
    return _WEIGHTS[0] * padded[:-2] + _WEIGHTS[1] * padded[1:-1] + _WEIGHTS[2] * padded[2:]


def sample_window(engine, state, features, count):
    padded = np.zeros((WINDOW_FRAMES, 1032), dtype=np.float32)
    padded[:count] = features
    return engine.step(state, padded, count)


def generate_video_motion(engine, audio, preset, *, seed=None):
    if seed is None:
        seed = draw_seed()
        print(f"Motion seed: {seed}", flush=True)
    state = engine.new_state(seed, preset.name)
    frames = max(1, round(len(audio) * FPS / SAMPLE_RATE))
    if len(audio) < WINDOW_SAMPLES:
        features = engine.features(np.resize(audio, WINDOW_SAMPLES), WINDOW_FRAMES)
        return smooth_motion(sample_window(engine, state, features, WINDOW_FRAMES)[:frames])
    features = engine.features(audio, frames)
    blocks = []
    for lo in range(0, frames, WINDOW_FRAMES):
        block = features[lo:lo + WINDOW_FRAMES]
        blocks.append(sample_window(engine, state, block, len(block)))
    return smooth_motion(np.concatenate(blocks))
