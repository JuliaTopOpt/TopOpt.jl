#!/usr/bin/env bash
# Re-render the "Eigenfrequency Optimization" figures.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/eigenfrequency"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-eigenfrequency}"
MANIM_BIN="${MANIM:-manim}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The data in julia_out/ are committed; set RECOMPUTE=1 to recompute them
# (the modes and two short MMA runs, about a minute).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/summary.txt" ]; then
    $JULIA_CMD "$HERE/eigen_modes.jl" "$HERE/julia_out"
fi
# the clamped–clamped optimization history (about two minutes)
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/crossing_summary.txt" ]; then
    $JULIA_CMD "$HERE/eigen_crossing.jl" "$HERE/julia_out"
fi

render_anim() {
    local name="$1" scene="$2"
    local media="$MEDIA/anim-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o "$scene" "$HERE/figures.py" "$scene"
    local mp4
    mp4="$(find "$media" -path "*/videos/*/$scene.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    "$HERE/../encode_mp4.sh" "$mp4" "$OUT/$name.mp4"
    "${FFMPEG:-ffmpeg}" -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

render_static() {
    local name="$1" scene="$2"
    local media="$MEDIA/static-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" -s --media_dir "$media" \
        -o "$scene" "$HERE/figures.py" "$scene"
    local png
    png="$(find "$media/images" -name "$scene.png" -print -quit)"
    cp "$png" "$OUT/$name.png"
}

render_static eigen_modes EigenModes
render_static eigen_mass_law EigenMassLaw
render_anim two_mass_modes TwoMassModes
render_anim eigen_modes_oscillating EigenModesOscillating
render_static eigen_crossing EigenCrossing

echo "Wrote figures to $OUT"
