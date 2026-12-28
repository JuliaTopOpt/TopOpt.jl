#!/usr/bin/env bash
# Regenerate the GIFs of the README and the documentation home page, and the landing-page video,
# from the book's videos.
# Each GIF is the book animation sped up, downscaled and palette-quantized; regenerate the book
# video first (its manim/<chapter>/render.sh) and then run this script.
# feature_mapping.gif is written by docs/book/manim/feature-mapping/render.sh.
# Usage: bash docs/src/assets/gifs/make_gifs.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIG="$HERE/../../../book/figures"

# make_gif <book video> <gif name> <speed-up> <fps> <width> <colours>
make_gif() {
    local src="$FIG/$1" out="$HERE/$2.gif" speed="$3" fps="$4" width="$5" colours="$6"
    ffmpeg -nostdin -loglevel error -y -i "$src" -vf \
        "setpts=PTS/$speed,fps=$fps,scale=$width:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=$colours:stats_mode=diff[p];[b][p]paletteuse=dither=none" \
        "$out"
    echo "wrote $out ($(du -k "$out" | cut -f1) kB)"
}

make_gif 01-problem/cantilever_evolution.mp4 simp_cantilever 1.1 12 900 64
make_gif 09-heat/volume_to_point_tree.mp4   heat_tree       2   8  640 64
make_gif 06-tobs/tobs_run.mp4                tobs_run        2   8  640 64
make_gif 12-levelset/front_propagation.mp4   levelset_front  1.5 8  640 64

# The hero video of the landing page (docs/landing/index.html): the same SIMP run as
# simp_cantilever.gif, as H.264 and VP9 video, with its first frame as the WebP poster.
LAND="$HERE/../../../landing/media"
SRC="$FIG/01-problem/cantilever_evolution.mp4"
VF="setpts=PTS/1.1,scale=900:-2:flags=lanczos"
ffmpeg -nostdin -loglevel error -y -i "$SRC" -vf "$VF" -c:v libx264 -preset slow -crf 28 \
    -pix_fmt yuv420p -movflags +faststart -an "$LAND/simp_cantilever.mp4"
ffmpeg -nostdin -loglevel error -y -i "$SRC" -vf "$VF" -c:v libvpx-vp9 -b:v 0 -crf 40 -an "$LAND/simp_cantilever.webm"
ffmpeg -nostdin -loglevel error -y -i "$LAND/simp_cantilever.mp4" -frames:v 1 -c:v libwebp -quality 85 "$LAND/simp_cantilever.webp"
echo "wrote $LAND/simp_cantilever.{mp4,webm,webp}"
