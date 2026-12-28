#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
gpu=0
if (( $# )); then
    [[ $# == 2 && $1 == --gpu && $2 =~ ^[0-9]+$ ]] || { echo "Usage: $0 [--gpu ID]" >&2; exit 2; }
    gpu=$2
fi
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
exec env PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="$gpu" USE_TF=0 python -m mugenmorph.portraits --root "$PWD" \
    --input assets/portraits/example.jpg --output output/neutral.jpg --device cuda:0
