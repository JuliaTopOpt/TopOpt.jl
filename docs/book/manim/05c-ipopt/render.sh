#!/usr/bin/env bash
# Re-render the static figures for docs/book/05c-ipopt.qmd.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/05c-ipopt"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-05c-ipopt}"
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

render_static interior_point_barrier InteriorPointBarrier
render_static newton_system_reduction NewtonSystemReduction
render_static filter_line_search FilterLineSearch
render_static complementarity_central_path ComplementarityCentralPath
render_static kkt_inertia KKTInertia
render_static filter_run FilterRun
render_static maratos_soc MaratosSOC

echo "Wrote figures to $OUT"
