#!/usr/bin/env bash
# Re-encode a Manim video for the book: H.264 tuned for flat animation,
# CRF 28, no audio, faststart. Manim's default output is 2-3 Mb/s for
# vector graphics; this gives files 5-15x smaller with no visible change
# (SSIM > 0.995 on the level-set videos).
# Usage: encode_mp4.sh input.mp4 output.mp4
set -euo pipefail
"${FFMPEG:-ffmpeg}" -loglevel error -y -i "$1" -c:v libx264 -preset slow -tune animation \
    -crf 28 -pix_fmt yuv420p -movflags +faststart -an "$2"
