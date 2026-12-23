#!/usr/bin/env bash
# Re-render the static figures for docs/book/06-tobs.qmd.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/06-tobs"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-06-tobs}"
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

render_static tobs_target_relaxation TOBSTargetRelaxation
render_static tobs_move_caps TOBSMoveCaps
render_static tobs_iteration_count TOBSIterationCount
render_static tobs_filtered_linear TOBSFilteredLinear

echo "Wrote figures to $OUT"
