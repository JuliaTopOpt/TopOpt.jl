#!/usr/bin/env bash
# Re-render the Time-Dependent Problems figures.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/fea-dynamics"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-fea-dynamics}"
MANIM_BIN="${MANIM:-manim}"
RESOLUTION="1600,900"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"

mkdir -p "$OUT" "$MEDIA"

# The data in julia_out/ are committed; set RECOMPUTE=1 to recompute them with
# TopOpt.jl (about two minutes).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/beam.json" ]; then
    $JULIA_CMD "$HERE/dynamics_data.jl" "$HERE/julia_out"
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

render_static method_of_lines MethodOfLines
render_static newmark_schemes NewmarkSchemes
render_static heat_theta HeatTheta
render_static explicit_implicit ExplicitImplicit
render_static nl_dynamics NLDynamics

echo "Wrote figures to $OUT"
