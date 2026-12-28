"""Resolve a raw photo to a reusable, verified neutral portrait."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image

PORTRAIT_SEED = 42
# Bump when framing or neutralization changes. Weight revisions come from the manifest.
RECIPE = "yunet-personalive-v1"
EXAMPLE = "assets/portraits/example.jpg"
EXAMPLE_NEUTRAL = "assets/portraits/example-neutral.jpg"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_neutral(path: Path) -> None:
    with Image.open(path) as image:
        if image.format != "JPEG" or image.mode != "RGB" or image.size != (512, 512):
            raise ValueError(f"Expected a 512 × 512 RGB neutral JPEG: {path}")
        image.load()


def _generate(root: Path, source: Path, destination: Path, device: str) -> None:
    # A separate process releases PersonaLive and its CUDA context before video inference.
    subprocess.run(
        [sys.executable, str(root / "scripts/download_assets.py"), "--ensure-portrait"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "mugenmorph.preprocess", "--root", str(root),
         "--input", str(source), "--output", str(destination), "--device", device],
        env={**os.environ, "USE_TF": "0"}, check=True,
    )


def _matches(path: Path, expected: str) -> bool:
    return path.is_file() and not path.is_symlink() and digest(path) == expected


def prepare_portrait(root: Path, source: Path, device: str) -> Path:
    """Cache by image bytes and preparation settings, independent of speech and motion."""
    source_id = digest(source)
    manifest = {}
    for line in (root / "ASSETS.sha256").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        manifest[name] = checksum

    bundled = root / EXAMPLE_NEUTRAL
    if source_id in (manifest[EXAMPLE], manifest[EXAMPLE_NEUTRAL]):
        if _matches(bundled, manifest[EXAMPLE_NEUTRAL]):
            print("Using the bundled neutral portrait.", flush=True)
            return bundled

    inputs = [RECIPE, str(PORTRAIT_SEED), source_id]
    for name in sorted(manifest):
        if name.startswith("weights/personalive/") or name in {
            "assets/portraits/neutral-driving.jpg", "weights/portrait/yunet.onnx",
        }:
            inputs.extend((name, manifest[name]))
    key = hashlib.sha256("\n".join(inputs).encode()).hexdigest()
    cache = root / ".cache/portraits"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    portrait = cache / f"{key}.jpg"
    checksum = portrait.with_suffix(".sha256")
    # Serialize first-use downloads and preparation, including concurrent requests.
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expected = checksum.read_bytes().strip() if checksum.is_file() else b""
        if expected and _matches(portrait, expected.decode("ascii", errors="replace")):
            print("Reusing cached neutral portrait.", flush=True)
            return portrait

        with Image.open(source) as image:
            image.verify()
        print(f"Preparing portrait with YuNet and PersonaLive (seed {PORTRAIT_SEED}).", flush=True)
        with TemporaryDirectory(dir=cache) as folder:
            result = Path(folder) / "neutral.jpg"
            _generate(root, source, result, device)
            validate_neutral(result)
            if digest(source) != source_id:
                raise ValueError("Portrait changed during preparation. Run again with the new photo.")
            stamp = result.with_suffix(".sha256")
            stamp.write_text(digest(result) + "\n", encoding="ascii")
            result.replace(portrait)
            stamp.replace(checksum)
    return portrait


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output file to preserve the original photo.")
    portrait = prepare_portrait(args.root, args.input, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(portrait, args.output)
    print(f"Saved neutral portrait to {args.output}")


if __name__ == "__main__":
    main()
