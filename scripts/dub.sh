#!/usr/bin/env bash
# Usage: scripts/dub.sh in.mp4 voice.wav subs.srt out.mp4
set -euo pipefail
cd "$(dirname "$0")/.."
python -m dubbing.cli --video "$1" --voice "$2" --srt "$3" --out "$4"
