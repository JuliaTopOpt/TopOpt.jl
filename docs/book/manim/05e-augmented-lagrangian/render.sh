#!/usr/bin/env bash
# Re-render the static figures for docs/book/05e-augmented-lagrangian.qmd.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/05e-augmented-lagrangian"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-05e-augmented-lagrangian}"
MANIM_BIN="${MANIM:-manim}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

render_static() {
    local name="$1" scene="$2"
    local media="$MEDIA/static-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" -s --media_dir "$media" \
        -o "$scene" "$HERE/figures.py" "$scene"
    local png
    png="$(find "$media/images" -name "$scene.png" -print -quit)"
    cp "$png" "$OUT/$name.png"
}

render_anim() {
    local name="$1" scene="$2"
    local media="$MEDIA/anim-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o "$scene" "$HERE/figures.py" "$scene"
    local mp4
    mp4="$(find "$media" -path "*/videos/*/$scene.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    "$HERE/../encode_mp4.sh" "$mp4" "$OUT/$name.mp4"
    ffmpeg -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

render_static penalty_vs_auglag PenaltyVsAugLag
render_static rockafellar_penalty RockafellarPenalty
render_static sdp_logdet_barrier SDPLogDetBarrier
render_static shifted_target ShiftedTarget
render_static penalty_conditioning PenaltyConditioning
render_static phr_family PHRFamily
render_anim auglag_iterates AugLagAnimation

echo "Wrote figures to $OUT"
