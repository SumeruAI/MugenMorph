"""Frame a portrait with YuNet and create a neutral JPEG with PersonaLive."""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps
import torch

from .portraits import PORTRAIT_SEED

SIZE = 512
FACE_RATIO = 0.62575
WHITE = (255, 255, 255)


def frame_portrait(path, model):
    """Detect at a fixed short side, then resample the original pixels once."""
    with Image.open(path) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", rgba.size, WHITE + (255,))
    background.alpha_composite(rgba)
    original = cv2.cvtColor(np.asarray(background), cv2.COLOR_RGBA2BGR)
    height, width = original.shape[:2]
    scale = SIZE / min(width, height)
    detection = original
    if scale != 1:
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        detection = cv2.resize(original, (round(width * scale), round(height * scale)),
                               interpolation=interpolation)
    dh, dw = detection.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(model), "", (dw, dh), 0.6, 0.3, 5000)
    _, faces = detector.detect(detection)
    if faces is None or not len(faces):
        raise ValueError("No face detected. Use a clear, front-facing portrait of one person.")

    # Map the highest-confidence box back using the rounded detection dimensions.
    x, y, w, h = map(float, max(faces, key=lambda face: face[-1])[:4])
    x, w = x * width / dw, w * width / dw
    y, h = y * height / dh, h * height / dh
    side = max(w, h) / FACE_RATIO
    left = x + w / 2 - side / 2
    top = y + h / 2 - side / 2
    factor = SIZE / side
    matrix = np.array([[factor, 0, -left * factor], [0, factor, -top * factor]])
    crop = cv2.warpAffine(original, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=WHITE)
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def _face_box(image, mesh):
    """Find the local face patch PersonaLive uses alongside the full square."""
    result = mesh.process(np.asarray(image))
    if not result.multi_face_landmarks:
        return None
    w, h = image.size
    landmarks = result.multi_face_landmarks[0].landmark
    xs, ys = zip(*((int(p.x * w), int(p.y * h)) for p in landmarks))
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    radius = max(right - left, bottom - top) * 1.1 / 2
    return (max(0, cx - radius), max(0, cy - radius),
            min(w - 1, cx + radius), min(h - 1, cy + radius))


def _driving_square(image, mesh):
    """Center the square on the face in the bundled neutral driving image."""
    w, h = image.size
    left, top, right, bottom = _face_box(image, mesh) or (0, 0, w, h)
    side = min(w, h)
    x = max(0, min(round((left + right - side) / 2), w - side))
    y = max(0, min(round((top + bottom - side) / 2), h - side))
    return image.crop((x, y, x + side, y + side))


def _face_patch(square, mesh):
    box = _face_box(square, mesh)
    patch = square.crop(tuple(map(int, box))) if box else square
    return patch.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def neutralize(root, input_path, output_path, device):
    from .personalive.pipeline import build_pipeline

    portrait = frame_portrait(input_path, root / "weights/portrait/yunet.onnx")
    with Image.open(root / "assets/portraits/neutral-driving.jpg") as image:
        driving = image.convert("RGB")
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as mesh:
        driving = _driving_square(driving, mesh)
        source_face = _face_patch(portrait, mesh)
        driving_face = _face_patch(driving, mesh)
    driving = driving.resize((SIZE, SIZE), Image.Resampling.LANCZOS)

    pipeline = build_pipeline(root / "weights/personalive", device)
    pipeline.set_progress_bar_config(disable=True)
    generator = torch.Generator(device=device).manual_seed(PORTRAIT_SEED)
    with torch.inference_mode():
        result = pipeline([driving] * 4, portrait, [driving_face] * 4, source_face, SIZE, SIZE, 4,
                          num_inference_steps=4, guidance_scale=1.0, generator=generator,
                          temporal_window_size=4, temporal_adaptive_step=4).videos
    video = torch.as_tensor(result)
    if video.ndim == 5:
        video = video[0]
    rgb = (video[:, 0].float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    # Pass the first frame straight to the renderer without a second face crop.
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("Could not encode the neutral portrait")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(jpeg.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    neutralize(args.root, args.input, args.output, args.device)


if __name__ == "__main__":
    main()
