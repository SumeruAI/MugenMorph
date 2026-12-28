import subprocess

import numpy as np

from .settings import MAX_SECONDS, SAMPLE_RATE


def read_pcm(path):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
               "-ac", "1", "-ar", str(SAMPLE_RATE), "-t", str(MAX_SECONDS + 1),
               "-f", "s16le", "pipe:1"]
    pcm = np.frombuffer(subprocess.check_output(command), dtype="<i2")
    if not 0 < len(pcm) <= MAX_SECONDS * SAMPLE_RATE:
        raise ValueError(f"Audio must contain 0–{MAX_SECONDS} seconds of speech")
    return pcm


def waveform(pcm):
    return pcm.astype(np.float32) / 32768.0
