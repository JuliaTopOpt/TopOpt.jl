#!/usr/bin/env bash
# Re-render the linear solvers static figures.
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

render_static sparse_cholesky SparseCholesky
render_static conjugate_gradient_geometry ConjugateGradientGeometry
render_static preconditioning_spectrum PreconditioningSpectrum

echo "Wrote figures to $OUT"
