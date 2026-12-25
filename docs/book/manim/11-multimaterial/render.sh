#!/usr/bin/env bash
# Re-render the Chapter 27 (Multi-Material Design) figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/11-multimaterial"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-11-multimaterial}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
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
    local media="$MEDIA/anim-$name"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o "$scene" "$HERE/figures.py" "$scene"
    local mp4
    mp4="$(find "$media" -path "*/videos/figures/*/$scene.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    "$HERE/../encode_mp4.sh" "$mp4" "$OUT/$name.mp4"
    "$FFMPEG_BIN" -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

render_static stick_breaking StickBreaking
render_static material_interpolation MaterialInterpolation
render_static simplex_maps SimplexMaps
render_static simplex_stiffness SimplexStiffness
RESOLUTION=1600,641 render_static filter_preserves_simplex FilterPreservesSimplexStatic
"$HERE/../trim_png.sh" "$OUT/filter_preserves_simplex.png"
render_static simplex_filter_projection SimplexFilterProjection
render_static multimaterial_run MultiMaterialRun

echo "Wrote figures to $OUT"
