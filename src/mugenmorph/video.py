"""Animate a portrait from a speech recording and save an MP4 with audio."""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch

from .audio import read_pcm, waveform
from .engine import Engine
from .inference import generate_video_motion
from .portraits import PORTRAIT_SEED, digest, prepare_portrait, validate_neutral
from .presets import resolve
from .renderer import PortraitRenderer, encode_video
from .seeds import parse_seed, record_seed
from .settings import Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--audio", type=Path, required=True)
    portraits = parser.add_mutually_exclusive_group(required=True)
    portraits.add_argument("--portrait", type=Path, help="Original photo to prepare and cache")
    portraits.add_argument("--prepared-portrait", type=Path, help="Use a 512 × 512 neutral JPEG directly")
    parser.add_argument("--style", help="Emotion preset (default: neutral)")
    parser.add_argument("--seed", type=parse_seed, help="Use random (default) or a saved motion seed")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--motion-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.device.startswith("cuda"):
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
    preset = resolve(args.root, args.style)
    pcm = read_pcm(args.audio)
    if args.prepared_portrait is not None:
        portrait = args.prepared_portrait
        validate_neutral(portrait)
    else:
        portrait = prepare_portrait(args.root, args.portrait, args.device)

    seed = record_seed(
        args.output, args.seed, audio=str(args.audio), portrait=str(args.portrait or portrait),
        prepared_portrait=str(portrait), prepared_sha256=digest(portrait),
        preprocess_seed=PORTRAIT_SEED if args.portrait else None,
        style=preset.name, batch_size=args.batch_size,
    )
    engine = Engine(Settings(args.root, device=args.device))
    motion = generate_video_motion(engine, waveform(pcm), preset, seed=seed)
    if args.motion_output:
        args.motion_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.motion_output, motion, allow_pickle=False)
    del engine
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = False
        # Repeatable motion still needs deterministic convolutions during rendering.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    renderer = PortraitRenderer(args.root / "weights/portrait/renderer.pt", args.device)
    encoded = renderer.encode(portrait)
    frames = renderer.render(encoded, motion, batch_size=args.batch_size, directory=args.output.parent)
    encode_video(frames, args.audio, args.output, seed=seed)


if __name__ == "__main__":
    main()
