#!/usr/bin/env bash
# Re-render the Chapter 17 (The Level-Set Method) figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/12-levelset"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-12-levelset}"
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

RESOLUTION=1600,1719 render_static levelset_methods_overview LevelSetMethodsOverviewStatic
render_static signed_distance_field SignedDistanceField
render_static levelset_shift LevelSetShift
render_static normal_velocity_transport NormalVelocityTransport
render_static cut_cell_heaviside CutCellHeaviside
render_static shape_derivative ShapeDerivative
render_anim levelset_surface LevelSetSurface
render_static reinit_drift ReinitDrift
render_anim front_propagation FrontPropagation
render_anim delta_bump DeltaBump
render_static strain_energy_boundary StrainEnergyBoundary

echo "Wrote figures to $OUT"
