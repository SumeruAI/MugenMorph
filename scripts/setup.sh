#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
umask 077

# Video generation uses the default assets. Add --full to include YuNet
# and PersonaLive now, or let video.sh fetch them for the first new photo.
args=()
install=1
for option in "$@"; do
    case "$option" in
        --full) args+=(--full) ;;
        --assets-only) install=0 ;;
        -h|--help)
            echo "Usage: $0 [--full] [--assets-only]"
            echo "  --full         Include PersonaLive and all portrait preparation models."
            echo "  --assets-only  Skip Python environment setup and package installation."
            exit 0 ;;
        *) echo "Usage: $0 [--full] [--assets-only]" >&2; exit 2 ;;
    esac
done

python=python3
if [[ -x .venv/bin/python ]]; then python=.venv/bin/python; fi
if (( install )); then
    command -v python3.11 >/dev/null || { echo 'Python 3.11 is required.' >&2; exit 1; }
    encoders=$(ffmpeg -hide_banner -encoders)
    for codec in libx264 aac; do
        grep -qw "$codec" <<< "$encoders" || { echo "FFmpeg needs $codec support." >&2; exit 1; }
    done
    python=.venv/bin/python
    if [[ ! -x $python ]]; then
        python3.11 -m venv .venv
        "$python" -m pip install pip==26.3.1 setuptools==84.2.1
    fi
    "$python" -m pip install torch==2.14.1 torchvision==0.29.2 torchaudio==2.11.1
    "$python" -m pip install -c constraints.txt -e '.[portrait]'
fi
# The downloader pins the project weights and reads upstream URLs from licenses/sources.json.
exec "$python" scripts/download_assets.py "${args[@]}"
