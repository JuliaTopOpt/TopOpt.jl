#!/usr/bin/env bash
# Re-render the Chapter 7 (Filters and Projections) figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/03-filters"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-03-filters}"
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
    cp "$mp4" "$OUT/$name.mp4"
    "$FFMPEG_BIN" -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

render_static checkerboard Checkerboard
render_static density_filter_kernel DensityFilterKernel
RESOLUTION=1600,536 render_static two_stage_operator TwoStageOperatorStatic
render_static density_vs_sensitivity DensityVsSensitivity
render_static projection_maps ProjectionMaps
render_anim projection_continuation ProjectionContinuation
render_static robust_morphology RobustMorphology
render_static mesh_dependence MeshDependence
render_static filter_footprints FilterFootprints
render_static filter_on_shapes FilterOnShapes
render_static filter_frequency FilterFrequency
render_static gradient_gate GradientGate
render_static plot_vs_analysis PlotVsAnalysis
render_static robust_projections RobustProjections

echo "Wrote figures to $OUT"
