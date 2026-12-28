"""Offline checks for the deployment manifest and resumable installer."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import requests

from mugenmorph.engine import ResourceError, _FACE_STATS_DIGESTS, _load_face_stats

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("download_assets", ROOT / "scripts/download_assets.py")
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)


def response(data, status=200, content_range=None):
    result = requests.Response()
    result.status_code = status
    result._content = data
    result._content_consumed = True
    if content_range:
        result.headers["Content-Range"] = content_range
    return result


class AssetTests(unittest.TestCase):
    def test_inference_statistics(self):
        path = ROOT / "assets/models/face_stats.npz"
        with np.load(path, allow_pickle=False) as stats:
            self.assertCountEqual(stats.files, ["mean", "std"])
            for values in stats.values():
                self.assertEqual(values.dtype, np.float32)
                self.assertEqual(values.shape, (40,))

        stats_id = next(iter(_FACE_STATS_DIGESTS))
        _load_face_stats(path, stats_id)
        with self.assertRaises(ResourceError):
            _load_face_stats(path, "unknown")
        changed = self.root / "face_stats.npz"
        changed.write_bytes(path.read_bytes() + b"x")
        with self.assertRaises(ResourceError):
            _load_face_stats(changed, stats_id)

    def test_manifest(self):
        sources = json.loads((ROOT / "licenses/sources.json").read_text())
        manifest = {name: digest for digest, name in (
            line.split("  ", 1) for line in (ROOT / "ASSETS.sha256").read_text().splitlines()
        )}
        self.assertEqual(set(sources), {name for name in manifest if name.startswith("weights/")})
        self.assertEqual({name for name, item in sources.items() if "url" not in item}, installer.PROJECT_FILES)
        for name, digest in manifest.items():
            self.assertRegex(digest, r"^[a-f0-9]{64}$")
            self.assertTrue((ROOT / name).resolve().is_relative_to(ROOT))
            if name not in sources:
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
            elif name not in installer.PROJECT_FILES:
                url = sources[name]["url"]
                self.assertTrue(url.startswith("https://"))
                if "huggingface.co" in url:
                    self.assertRegex(url, r"/resolve/[a-f0-9]{40}/")
        self.assertEqual(
            [name.split("/")[-1] for name in sources if "/unet/" in name],
            ["config.json"],
        )

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        patcher = patch.object(installer, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        (self.root / "licenses").mkdir()
        self.video = "weights/model.pt"
        self.portrait = "weights/portrait/yunet.onnx"
        self.digest = hashlib.sha256(b"abc").hexdigest()
        (self.root / "ASSETS.sha256").write_text(
            f"{self.digest}  {self.video}\n{self.digest}  {self.portrait}\n"
        )
        (self.root / "licenses/sources.json").write_text(json.dumps({
            self.video: {"size": 3},
            self.portrait: {"size": 3, "url": "https://example.org/model.pt"},
        }))

    @patch("requests.get")
    def test_resume_and_optional_portrait(self, get):
        local = self.root / self.video
        local.parent.mkdir()
        local.with_suffix(".pt.partial").write_bytes(b"a")
        get.side_effect = [response(b"bc", 206, "bytes 1-2/3"), response(b"abc")]
        installer.install()
        self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=1-")
        self.assertEqual(local.read_bytes(), b"abc")
        self.assertFalse((self.root / self.portrait).exists())
        installer.install(portrait_only=True)
        self.assertNotIn("Authorization", get.call_args.kwargs["headers"])
        installer.install(full=True, verify_only=True)
        installer.install(portrait_only=True)
        self.assertEqual(get.call_count, 2)
        (self.root / self.portrait).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            installer.install(portrait_only=True)
        self.assertEqual((self.root / self.portrait).read_bytes(), b"bad")

    @patch("requests.get")
    def test_public_download(self, get):
        get.return_value = response(b"abc")
        with patch.dict(os.environ, {"HF_TOKEN": "unused"}), patch("getpass.getpass") as prompt:
            installer.install()
        prompt.assert_not_called()
        get.assert_called_once()
        self.assertRegex(get.call_args.args[0], r"^https://huggingface\.co/aftdf/MugenMorph/resolve/[a-f0-9]{40}/weights/model\.pt$")
        self.assertNotIn("Authorization", get.call_args.kwargs["headers"])

    @patch("requests.get")
    def test_access_errors_do_not_prompt(self, get):
        with patch("sys.stdin.isatty", return_value=True), patch("getpass.getpass") as prompt:
            for status in (401, 403, 404):
                with self.subTest(status=status):
                    get.return_value = response(b"", status)
                    with self.assertRaisesRegex(ValueError, f"HTTP {status}"):
                        installer.install()
                    self.assertNotIn("Authorization", get.call_args.kwargs["headers"])
        prompt.assert_not_called()
        self.assertEqual(get.call_count, 3)

    def test_portrait_cache(self):
        target = self.root / self.portrait
        target.parent.mkdir(parents=True)
        target.write_bytes(b"abc")
        now = target.stat().st_ctime_ns
        with patch("time.time_ns", return_value=now):
            installer.install(portrait_only=True)
            target.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                installer.install(portrait_only=True)
        target.write_bytes(b"abc")
        with patch("time.time_ns", return_value=target.stat().st_ctime_ns + 3_000_000_000):
            installer.install(portrait_only=True)
            with patch.object(installer, "checksum", wraps=installer.checksum) as check:
                installer.install(portrait_only=True)
                check.assert_not_called()
                installer.install(portrait_only=True, verify_only=True)
                check.assert_called_once_with(target)

    def test_fallback_and_invalid_range(self):
        part = self.root / "asset.partial"
        part.write_bytes(b"a")
        with self.assertRaisesRegex(ValueError, "range"):
            installer.transfer(response(b"bc", 206, "bytes 0-1/3"), part, 1, 3)
        installer.transfer(response(b"abc"), part, 1, 3)
        self.assertEqual(part.read_bytes(), b"abc")

    def test_offline_verification_does_not_download(self):
        with patch("requests.get") as get, self.assertRaisesRegex(ValueError, "Missing"):
            installer.install(verify_only=True)
        get.assert_not_called()
