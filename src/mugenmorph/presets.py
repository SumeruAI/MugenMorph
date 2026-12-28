"""Emotion presets for 2D video generation."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Preset:
    name: str
    label: str


@lru_cache(maxsize=4)
def catalog(root: Path):
    return json.loads((root / "assets/presets.json").read_text(encoding="utf-8"))


def resolve(root: Path, requested: str | None = None) -> Preset:
    menu = catalog(root)
    name = menu["default"] if requested is None else requested
    if not isinstance(name, str) or name not in menu["styles"]:
        raise ValueError("Choose a style from " + ", ".join(menu["styles"]))

    return Preset(name=name, label=menu["styles"][name]["label"])


def load_embeddings(root: Path, dimension: int) -> dict[str, np.ndarray]:
    """Load the complete set of fixed emotion vectors for this model."""
    names = catalog(root)["styles"]
    with np.load(root / "weights/emotions.npz", allow_pickle=False) as archive:
        if len(archive.files) != len(names) or set(archive.files) != set(names):
            raise ValueError("Emotion vectors do not match the preset catalog")
        vectors = {}
        for name in names:
            vector = archive[name]
            if (vector.shape != (dimension,) or vector.dtype != np.float32
                    or not np.isfinite(vector).all()):
                raise ValueError(f"Invalid emotion vector for {name}")
            vectors[name] = vector
    return vectors
