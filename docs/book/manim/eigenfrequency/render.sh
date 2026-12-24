#!/usr/bin/env bash
# Re-render the "Eigenfrequency Optimization" figures.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/eigenfrequency"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-eigenfrequency}"
MANIM_BIN="${MANIM:-manim}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The data in julia_out/ are committed; set RECOMPUTE=1 to recompute them
# (the modes and two short MMA runs, about a minute).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/summary.txt" ]; then
    $JULIA_CMD "$HERE/eigen_modes.jl" "$HERE/julia_out"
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

render_static eigen_modes EigenModes
render_static eigen_mass_law EigenMassLaw

echo "Wrote figures to $OUT"
