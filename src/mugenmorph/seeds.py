"""Select one motion seed per video and keep an append-only record for replay."""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import secrets


def parse_seed(value: str) -> int | None:
    if value == "random":
        return None
    seed = int(value)
    if not 0 <= seed < 2**64 - 1:
        raise ValueError("Seed and seed + 1 must both fit in 64 bits")
    return seed


def draw_seed(used=()) -> int:
    # The motion engine uses adjacent seeds for body and face.
    while True:
        seed = secrets.randbelow(2**32 - 3) + 2
        if seed not in used and seed + 1 not in used:
            return seed


def record_seed(output: Path, requested: int | None, **settings) -> int:
    """Reserve and log the seed before sampling, including interrupted attempts."""
    output.parent.mkdir(parents=True, exist_ok=True)
    history = output.parent / "seeds.jsonl"
    with history.open("a+", encoding="utf-8") as log:
        # Writers sharing a directory must check and append under the same lock.
        fcntl.flock(log, fcntl.LOCK_EX)
        seed = requested
        if seed is None:
            log.seek(0)
            used = set()
            for line in log:
                previous = json.loads(line)["seed"]
                used.update((previous, previous + 1))
            seed = draw_seed(used)
        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "output": str(output),
            "seed": seed,
            "face_seed": seed + 1,
            "mode": "random" if requested is None else "replay",
            **settings,
        }
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        log.flush()
    print(f"Motion seed: {seed} (saved in {history})", flush=True)
    return seed
