#!/usr/bin/env bash
# Re-render the Chapter 11 (Optimizers: Gradient, SQP, and MMA) static figures.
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

render_static gd_vs_newton GradientVsNewton
render_static sqp_geometry SQPGeometry
render_static mma_approximation MMAApproximation
render_static mma_asymptotes MMAAsymptotes
render_static trust_region_steps TrustRegionSteps
render_static trust_region_run TrustRegionRun
render_static mma_history MMAHistory
render_static mma_variants MMAVariants
render_static mma_one_d MMAOneD
render_static line_search_wolfe LineSearchWolfe
render_static bfgs_rosenbrock BFGSRosenbrock
render_static affine_invariance AffineInvariance
render_static sqp_iterates SQPIterates
render_static oc_bisection OCBisection
render_anim mma_two_d MMATwoD
# data/*.csv come from data/runs1.jl (TopOpt.jl, run under the project environment)

echo "Wrote figures to $OUT"
