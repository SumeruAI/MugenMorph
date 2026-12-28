"""Check the public emotion menu without loading a GPU or model weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mugenmorph.presets import catalog, load_embeddings, resolve


ROOT = Path(__file__).resolve().parents[1]
EMOTIONS = ("neutral", "happy", "angry", "sad", "fear", "disgust", "surprise")


class PresetTests(unittest.TestCase):
    def test_menu(self):
        menu = catalog(ROOT)
        self.assertEqual(tuple(menu["styles"]), EMOTIONS)
        self.assertEqual(resolve(ROOT), resolve(ROOT, "neutral"))

    def test_preset_assets(self):
        files = {line[66:] for line in (ROOT / "ASSETS.sha256").read_text().splitlines()}
        self.assertIn("weights/emotions.npz", files)
        for name in EMOTIONS:
            self.assertEqual(resolve(ROOT, name).name, name)

    def test_vector_loading(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "assets").mkdir()
            (root / "weights").mkdir()
            (root / "assets/presets.json").write_bytes((ROOT / "assets/presets.json").read_bytes())
            path = root / "weights/emotions.npz"
            vectors = {name: np.full(256, i, dtype=np.float32) for i, name in enumerate(EMOTIONS)}
            np.savez(path, **vectors)
            loaded = load_embeddings(root, 256)
            for name in EMOTIONS:
                np.testing.assert_array_equal(loaded[name], vectors[name])

            for bad in (np.zeros(255, dtype=np.float32), np.zeros(256, dtype=np.float64),
                        np.full(256, np.nan, dtype=np.float32), np.array([None])):
                with self.subTest(dtype=bad.dtype, shape=bad.shape):
                    np.savez(path, **{**vectors, "neutral": bad})
                    with self.assertRaises(ValueError):
                        load_embeddings(root, 256)

            for keys in (EMOTIONS[:-1], (*EMOTIONS, "extra")):
                with self.subTest(keys=keys):
                    np.savez(path, **{key: vectors["neutral"] for key in keys})
                    with self.assertRaises(ValueError):
                        load_embeddings(root, 256)

    def test_style_only(self):
        styles = catalog(ROOT)["styles"]
        for name in EMOTIONS:
            with self.subTest(name=name):
                preset = resolve(ROOT, name)
                self.assertEqual(styles[name], {"label": preset.label})
                self.assertEqual(vars(preset), {"name": name, "label": preset.label})
        with self.assertRaises(TypeError):
            resolve(ROOT, "happy", strength=1)

    def test_invalid_selection(self):
        for style in ("", "unknown", "other/happy", "../"):
            with self.assertRaises(ValueError):
                resolve(ROOT, style)
