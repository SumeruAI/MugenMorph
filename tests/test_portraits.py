"""Offline checks for automatic portrait preparation and reuse."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from mugenmorph import portraits


ROOT = Path(__file__).resolve().parents[1]


class PortraitTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "ASSETS.sha256"
        shutil.copyfile(ROOT / "ASSETS.sha256", self.manifest)
        self.photo = self.root / "portrait.png"
        Image.new("RGB", (300, 400), "white").save(self.photo)

        def generate(root, source, destination, device):
            with Image.open(source) as photo:
                photo.resize((512, 512)).save(destination, "JPEG")

        worker = patch.object(portraits, "_generate", side_effect=generate)
        self.generate = worker.start()
        self.addCleanup(worker.stop)

    def prepare(self, source=None):
        return portraits.prepare_portrait(self.root, source or self.photo, "cpu")

    def test_example_works_without_models(self):
        bundled = self.root / portraits.EXAMPLE_NEUTRAL
        bundled.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / portraits.EXAMPLE_NEUTRAL, bundled)
        shutil.copyfile(ROOT / portraits.EXAMPLE, self.photo)
        self.assertEqual(self.prepare(), bundled)
        portraits.validate_neutral(bundled)
        self.generate.assert_not_called()

    def test_cache_uses_contents(self):
        first = self.prepare()
        copy = self.root / "renamed.png"
        shutil.copyfile(self.photo, copy)
        self.assertEqual(self.prepare(copy), first)
        self.generate.assert_called_once()
        Image.new("RGB", (300, 400), "red").save(self.photo)
        second = self.prepare()
        self.assertNotEqual(first, second)
        self.assertNotEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(self.prepare(copy), first)

    def test_cache_depends_only_on_preparation_assets_and_settings(self):
        first = self.prepare()

        def change_digest(asset):
            lines = self.manifest.read_text().splitlines()
            key = next(i for i, line in enumerate(lines) if line.endswith("  " + asset))
            lines[key] = "0" * 64 + "  " + asset
            self.manifest.write_text("\n".join(lines) + "\n")

        change_digest("assets/samples/speech.wav")
        self.assertEqual(first, self.prepare())
        change_digest("weights/portrait/yunet.onnx")
        updated = self.prepare()
        self.assertNotEqual(first, updated)
        with patch.object(portraits, "RECIPE", "another-recipe"):
            self.assertNotEqual(updated, self.prepare())
        self.assertEqual(portraits.PORTRAIT_SEED, 42)

    def test_invalid_or_missing_cache_rebuilds(self):
        first = self.prepare()
        original = first.read_bytes()
        first.write_bytes(b"truncated")
        self.assertEqual(self.prepare().read_bytes(), original)
        first.with_suffix(".sha256").unlink()
        self.assertEqual(self.prepare().read_bytes(), original)
        self.assertEqual(self.generate.call_count, 3)

    def test_invalid_preparation_is_not_published(self):
        def invalid(root, source, destination, device):
            Image.new("RGB", (180, 180)).save(destination, "JPEG")

        self.generate.side_effect = invalid
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(list((self.root / ".cache/portraits").rglob("*.jpg")))

    def test_concurrent_requests_share_one_preparation(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(self.prepare, [self.photo] * 3))
        self.assertEqual(len(set(results)), 1)
        self.generate.assert_called_once()
