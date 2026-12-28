from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16000
FPS = 30
WINDOW_FRAMES = 48
WINDOW_SAMPLES = WINDOW_FRAMES * SAMPLE_RATE // FPS
MAX_SECONDS = 300


@dataclass(frozen=True)
class Settings:
    root: Path
    device: str = "cuda:0"
    fps: int = FPS
    sample_rate: int = SAMPLE_RATE
    primitive_frames: int = WINDOW_FRAMES
    flow_steps: int = 4
    audio_window_xi: float = 1.0

    @property
    def checkpoint(self):
        return self.root / "weights/model.pt"

    @property
    def hubert(self):
        return self.root / "weights/hubert"

    @property
    def face_stats(self):
        return self.root / "assets/models/face_stats.npz"

    def require_motion_assets(self):
        for path in (self.checkpoint, self.face_stats, self.root / "weights/emotions.npz",
                     self.hubert / "config.json", self.hubert / "pytorch_model.bin"):
            if not path.is_file():
                raise FileNotFoundError(f"Install the inference asset: {path}")
