"""Check clip-wide brightness without a graphics device or model weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mugenmorph.renderer import _normalize_clip


class ClipBrightnessTests(unittest.TestCase):
    def test_shared_range_across_frames_channels_and_batches(self):
        frames = np.zeros((5, 3, 2, 2), dtype=np.float32)
        frames[0, 0, 0, 0] = -0.75
        frames[2, 1, 0, 0] = 0.25
        frames[-1, 2, 0, 0] = 0.5
        expected = ((frames + 0.75) / 1.25 * 255).transpose(0, 2, 3, 1).astype(np.uint8)
        with TemporaryDirectory() as folder:
            for size in (1, 2, 5):
                with self.subTest(size=size):
                    batches = [frames[i:i + size] for i in range(0, len(frames), size)]
                    rgb = np.concatenate(list(_normalize_clip(batches, folder)))
                    np.testing.assert_array_equal(rgb, expected)
                    self.assertEqual(list(Path(folder).iterdir()), [])

    def test_stream_when_both_limits_are_known(self):
        frames = np.zeros((4, 3, 2, 2), dtype=np.float32)
        frames[0, 0, 0, 0] = -1
        frames[1, 2, 1, 1] = 1
        consumed = []

        def batches():
            for i, frame in enumerate(np.split(frames, 4)):
                consumed.append(i)
                yield frame

        with TemporaryDirectory() as folder:
            result = _normalize_clip(batches(), folder)
            first = next(result)
            self.assertEqual(consumed, [0, 1])
            rgb = np.concatenate([first, *result])
            expected = ((frames + 1) * 127.5).transpose(0, 2, 3, 1).astype(np.uint8)
            np.testing.assert_array_equal(rgb, expected)

    def test_constant_clip(self):
        frames = np.ones((2, 3, 1, 1), dtype=np.float32)
        with TemporaryDirectory() as folder:
            rgb, = _normalize_clip([frames], folder)
            self.assertFalse(rgb.any())
