#!/usr/bin/env bash
# Re-render the linear solvers figures and animations.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/fea-solvers"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-fea-solvers}"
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

render_static sparse_cholesky SparseCholesky
render_static conjugate_gradient_geometry ConjugateGradientGeometry
# Data-driven figures read solver_data.json; regenerate it with `python solver_data.py`.
render_static krylov_subspace KrylovSubspace
render_static chebyshev_polynomials ChebyshevPolynomials
render_static smooth_error SmoothError
RESOLUTION=1600,1000 render_static v_cycle VCycleStatic
render_static rounding_disconnects RoundingDisconnects
render_static solver_scaling SolverScaling
render_anim fill_in_elimination FillInElimination
render_static measured_spectrum MeasuredSpectrum
render_static residual_vs_energy ResidualVsEnergy
render_static cg_iterations_mesh CGIterationsMesh

echo "Wrote figures to $OUT"
