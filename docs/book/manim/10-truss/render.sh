#!/usr/bin/env bash
# Re-render the Chapter 26 (Truss Optimization) static figures.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/10-truss"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-10-truss}"
MANIM_BIN="${MANIM:-manim}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The TopOpt.jl data in julia_out/ are committed; set RECOMPUTE=1 to recompute
# them (about a minute).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/threshold.json" ]; then
    $JULIA_CMD "$HERE/truss_topopt.jl" "$HERE/julia_out"
fi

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
