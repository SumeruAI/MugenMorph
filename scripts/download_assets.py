"""Install the files needed for video generation or new portrait preparation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "aftdf/MugenMorph"
MODEL_REVISION = "ef053b6f26a113ff98385530f59fa3bfe26027d1"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}"
PROJECT_FILES = {"weights/model.pt", "weights/emotions.npz"}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def transfer(response, partial, offset, size):
    if response.status_code == 206:
        if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
            raise ValueError(f"Invalid download range for {partial.name}")
    elif response.status_code == 200:
        offset = 0  # The source does not support resuming.
    else:
        raise ValueError(f"Unexpected HTTP status {response.status_code} for {partial.name}")
    with partial.open("ab" if offset else "wb") as stream:
        for chunk in response.iter_content(4 << 20):
            if stream.tell() + len(chunk) > size:
                raise ValueError(f"Unexpected size for {partial.name}")
            stream.write(chunk)


def fetch(name, item, expected):
    import requests

    project = name in PROJECT_FILES
    url = f"{MODEL_URL}/{name}" if project else item["url"]
    size = item["size"]
    target = ROOT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    if partial.is_symlink():
        raise ValueError(f"Unexpected symlink for {name}")

    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == size and checksum(partial) == expected:
            break
        if offset >= size:
            partial.unlink()
            offset = 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        print(f"Downloading {name} ({offset:,} / {size:,} bytes)", flush=True)
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as response:
                if response.status_code in (401, 403, 404):
                    raise ValueError(f"Cannot download {name} (HTTP {response.status_code}).")
                response.raise_for_status()
                transfer(response, partial, offset, size)
            if partial.stat().st_size == size:
                if checksum(partial) == expected:
                    break
                partial.unlink()
        except requests.RequestException:
            pass  # Never print temporary signed URLs.
        if attempt < 3:
            time.sleep(2 ** attempt)
    else:
        raise ValueError(f"Unable to download and verify {name}. Run setup again to resume.")
    partial.replace(target)


def fingerprint(path, expected, alternate):
    stat = path.stat()
    # Writes within one filesystem clock tick can have the same size and ctime.
    # Only cache a digest if the file was already stable before we verified it.
    if time.time_ns() - stat.st_ctime_ns < 2_000_000_000:
        return None
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, expected, alternate]


def install(full=False, portrait_only=False, verify_only=False):
    sources = json.loads((ROOT / "licenses/sources.json").read_text())
    entries = [line.split("  ", 1) for line in (ROOT / "ASSETS.sha256").read_text().splitlines()]
    cache = ROOT / ".cache/portrait-checks-v2.json"
    try:
        verified = json.loads(cache.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        verified = {}
    count = 0
    for expected, name in sorted(entries, key=lambda e: e[1] not in PROJECT_FILES):
        portrait = name.startswith("weights/personalive/") or name in {
            "assets/portraits/neutral-driving.jpg", "weights/portrait/yunet.onnx",
        }
        if not full and portrait != portrait_only:
            continue
        target = ROOT / name
        item = sources.get(name)
        alternate = item.get("offline_sha256") if item else None
        stamp = None
        if target.is_file():
            if portrait:
                stamp = fingerprint(target, expected, alternate)
                if portrait_only and not verify_only and stamp and verified.get(name) == stamp:
                    continue
            if checksum(target) not in (expected, alternate):
                raise ValueError(f"Unexpected SHA-256 for {name}. Move this file aside before retrying.")
        elif verify_only or not item:
            raise ValueError(f"Missing {name}")
        else:
            fetch(name, item, expected)
        if stamp:
            verified[name] = stamp
        elif portrait:
            verified.pop(name, None)
        count += 1
    if count and (portrait_only or full) and not verify_only:
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(verified))
    if count:
        print(f"Verified {count} assets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include neutral portrait preparation")
    parser.add_argument("--verify-only", action="store_true", help="Check local files offline")
    parser.add_argument("--ensure-portrait", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    install(full=args.full, portrait_only=args.ensure_portrait, verify_only=args.verify_only)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError) as error:
        sys.exit(str(error))
