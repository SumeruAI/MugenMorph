from pathlib import Path
import subprocess
from tempfile import TemporaryFile

import numpy as np
from PIL import Image
import torch

from .portrait_network.generator import Generator


class PortraitRenderer:
    def __init__(self, checkpoint, device):
        self.device = torch.device(device)
        self.model = Generator(motion_dim=40, scale=2)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.model.load_state_dict(saved, strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def encode(self, portrait):
        with Image.open(portrait) as image:
            pixels = np.array(image.convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0
        image = torch.from_numpy(pixels.transpose(2, 0, 1))[None].to(self.device) * 2 - 1
        identity, features = self.model.enc.enc_2r(image)
        return identity, features, self.model.enc.enc_r2t(identity)

    @torch.inference_mode()
    def _decode(self, encoded, delta):
        identity, features, alpha = encoded
        count = len(delta)
        delta = torch.from_numpy(np.array(delta, dtype=np.float32, copy=True)).to(self.device)
        frames = self.model.dec(identity.expand(count, -1), [alpha + delta],
                                [feature.expand(count, -1, -1, -1) for feature in features]).clamp(-1, 1)
        return frames.cpu().numpy()

    def render(self, encoded, motion, *, batch_size, directory):
        batches = (self._decode(encoded, motion[i:i + batch_size])
                   for i in range(0, len(motion), batch_size))
        yield from _normalize_clip(batches, directory)


def _to_rgb(frames, low, high):
    values = (frames - low) / max(high - low, 1e-8)
    return (values * 255).transpose(0, 2, 3, 1).astype(np.uint8)


def _normalize_clip(batches, directory):
    """Use one black and white point across all frames, channels and batches."""
    batches = iter(batches)
    low, high = 1.0, -1.0
    shapes = []
    with TemporaryFile(dir=directory) as cache:
        for frames in batches:
            low = min(low, float(frames.min()))
            high = max(high, float(frames.max()))
            frames.tofile(cache)
            shapes.append(frames.shape)
            # The decoder clamps to [-1, 1]. Once both limits occur, no
            # later frame can expand the range, so we can stream the rest.
            if low == -1.0 and high == 1.0:
                break

        cache.seek(0)
        for shape in shapes:
            frames = np.fromfile(cache, dtype=np.float32, count=np.prod(shape))
            yield _to_rgb(frames.reshape(shape), low, high)

    for frames in batches:
        yield _to_rgb(frames, low, high)


def encode_video(frames, audio, destination, *, seed):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.stem + ".partial.mp4")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "512x512",
               "-r", "30", "-i", "-", "-i", str(audio), "-map", "0:v", "-map", "1:a:0",
               "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "19",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-metadata", f"comment=MugenMorph seed={seed}",
               "-movflags", "+faststart", "-y", str(temp)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for batch in frames:
                process.stdin.write(batch.tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError("FFmpeg failed to encode the 2D video")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
