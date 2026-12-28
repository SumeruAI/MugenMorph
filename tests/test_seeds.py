"""Motion seed selection, replay and history without GPU inference."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mugenmorph.inference import generate_video_motion
from mugenmorph.seeds import parse_seed, record_seed
from mugenmorph.settings import WINDOW_SAMPLES


class SeedTests(unittest.TestCase):
    def test_random_and_explicit_seeds(self):
        self.assertIsNone(parse_seed("random"))
        self.assertEqual(parse_seed("0"), 0)
        self.assertEqual(parse_seed("12345"), 12345)
        for value in ("-1", str(2**64 - 1), "1.5"):
            with self.assertRaises(ValueError):
                parse_seed(value)

    def test_distinct_pairs_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "output" / "video.mp4"
            with patch("secrets.randbelow", side_effect=[10, 10, 9, 11, 40]):
                first = record_seed(output, None, style="happy")
                second = record_seed(output, None, style="happy")
                replay = record_seed(output, first, style="happy")
            self.assertEqual((first, second, replay), (12, 42, 12))
            lines = output.with_name("seeds.jsonl").read_text().splitlines()
            entries = [json.loads(row) for row in lines]
            self.assertEqual([row["seed"] for row in entries], [12, 42, 12])
            self.assertEqual([row["face_seed"] for row in entries], [13, 43, 13])
            self.assertEqual([row["mode"] for row in entries], ["random", "random", "replay"])
            self.assertTrue(all(row["style"] == "happy" for row in entries))

    def test_one_state_across_windows(self):
        engine = Mock()
        engine.features.return_value = np.zeros((96, 1032), dtype=np.float32)
        engine.step.return_value = np.zeros((48, 40), dtype=np.float32)
        audio = np.zeros(2 * WINDOW_SAMPLES, dtype=np.float32)
        preset = SimpleNamespace(name="neutral")
        with patch("mugenmorph.inference.draw_seed", return_value=317) as draw:
            generate_video_motion(engine, audio, preset)
            draw.assert_called_once_with()
            engine.new_state.assert_called_once_with(317, "neutral")
            self.assertEqual(engine.step.call_count, 2)
            for call in engine.step.call_args_list:
                self.assertIs(call.args[0], engine.new_state.return_value)
            generate_video_motion(engine, audio, preset, seed=0)
            engine.new_state.assert_called_with(0, "neutral")
            draw.assert_called_once_with()
