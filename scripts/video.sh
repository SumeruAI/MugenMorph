#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
gpu=0
# --portrait takes the original photo. Use --prepared-portrait instead for a neutral JPEG.
# Replace random with a saved motion seed to replay a video.
seed=random
if (( $# )); then
    [[ $# == 2 && $1 == --gpu && $2 =~ ^[0-9]+$ ]] || { echo "Usage: $0 [--gpu ID]" >&2; exit 2; }
    gpu=$2
fi
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
exec env PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="$gpu" python -m mugenmorph.video --root "$PWD" \
    --audio assets/samples/speech.wav --portrait assets/portraits/example.jpg \
    --style neutral --seed "$seed" --batch-size 1 --device cuda:0 \
    --motion-output output/video-motion.npy --output output/video.mp4
