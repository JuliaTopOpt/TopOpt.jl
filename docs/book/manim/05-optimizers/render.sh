#!/usr/bin/env bash
# Re-render the Chapter 10 (Optimizers: Problems and Optimality) static figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/05-optimizers"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-05-optimizers}"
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

render_static cones_duality ConesDuality
render_static kkt_geometry KKTGeometry
render_static duality_example DualityExample
render_static reformulations Reformulations

render_static uniform_energy_density UniformEnergyDensity
render_static cq_failures CQFailures
render_static duality_geometry DualityGeometry
render_static convex_nonconvex ConvexNonconvex
render_static optimizer_zoo OptimizerZoo
render_static standard_cones StandardCones
render_static scaling_runs ScalingRuns
render_static shadow_price ShadowPrice
render_anim duality_sweep DualitySweep
# shadow.json is produced by: python shadow_data.py (TopOpt.jl runs with the 88-line OC update via ../topopt_simp.py)
echo "Wrote figures to $OUT"
