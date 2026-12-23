#!/usr/bin/env bash
# Re-render the Chapter 10 (Optimizers: Gradient, SQP, and MMA) static figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/05b-gradient-sqp-mma"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-05b-gradient-sqp-mma}"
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

render_static gd_vs_newton GradientVsNewton
render_static sqp_geometry SQPGeometry
render_static mma_approximation MMAApproximation
render_static mma_asymptotes MMAAsymptotes
render_static trust_region_steps TrustRegionSteps
render_static trust_region_run TrustRegionRun

echo "Wrote figures to $OUT"
