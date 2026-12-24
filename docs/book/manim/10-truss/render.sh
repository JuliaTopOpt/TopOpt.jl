#!/usr/bin/env bash
# Re-render the Chapter 26 (Truss Optimization) static figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/10-truss"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-10-truss}"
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

render_static truss_ground_structure TrussGroundStructure
render_static truss_bar_model TrussBarModel
render_static truss_stress_relaxation TrussStressRelaxation
render_static truss_redundant_optimum TrussRedundantOptimum
render_static truss_refinement TrussRefinement
render_static truss_convexity TrussConvexity
render_static truss_mechanism TrussMechanism

render_static truss_threshold TrussThreshold

echo "Wrote figures to $OUT"
