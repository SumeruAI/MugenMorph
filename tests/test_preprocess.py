"""Check portrait framing without downloading weights or starting a GPU."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from mugenmorph.preprocess import frame_portrait


class PortraitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "portrait.png"
        factory = patch("mugenmorph.preprocess.cv2.FaceDetectorYN")
        self.detector = factory.start().create.return_value
        self.addCleanup(factory.stop)

    def frame(self, image, detections):
        image.save(self.path)
        self.detector.detect.return_value = (None, detections)
        return np.asarray(frame_portrait(self.path, "yunet.onnx"))

    def test_detection_and_framing_use_different_resolutions(self):
        image = Image.new("RGB", (1597, 800), "black")
        # An exact 512-pixel crop on the original keeps the checkerboard sharp.
        pixels = np.array(image)
        pixels[144:656:2, 544:1056] = (255, 0, 0)
        w = round(1597 * 512 / 800)
        box = np.array([640, 239.808, 320, 320.384]) * [w / 1597, .64, w / 1597, .64]
        result = self.frame(Image.fromarray(pixels), [[1, 2, 400, 400, .7], [*box, .99]])
        self.assertEqual(self.detector.detect.call_args.args[0].shape, (512, w, 3))
        np.testing.assert_array_equal(result, pixels[144:656, 544:1056])

    def test_transparency_padding_and_original_background(self):
        image = Image.new("RGBA", (512, 512), (23, 57, 111, 255))
        image.putpixel((120, 120), (1, 2, 3, 0))
        result = self.frame(image, [[0, 0, 320.384, 320.384, .98]])
        self.assertEqual(result.shape, (512, 512, 3))
        self.assertTrue(np.all(result[:95] == 255))
        detected = self.detector.detect.call_args.args[0]
        self.assertEqual(detected[120, 120].tolist(), [255, 255, 255])
        self.assertEqual(detected[30, 30].tolist(), [111, 57, 23])
        self.assertEqual(result[250, 250].tolist(), [23, 57, 111])

    def test_no_face_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "No face detected"):
            self.frame(Image.new("RGB", (192, 300)), None)
        self.assertEqual(self.detector.detect.call_args.args[0].shape, (800, 512, 3))
