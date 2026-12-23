#!/usr/bin/env bash
# Re-render the Chapter 12c (Level-Set Method: Nodal Parameterization) static figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/12c-nodal-map"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-12c-nodal-map}"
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

render_static nodal_quadrature_map NodalQuadratureMap
render_static bandwidth_sharp_limit BandwidthSharpLimit
render_static gauss_staircase GaussStaircase
render_static scale_and_projection ScaleAndProjection
render_static pullback_numbers PullbackNumbers
render_static coarea_strip CoareaStrip
render_static one_d_nodal_map OneDNodalMap
render_static extension_sketches ExtensionSketches

echo "Wrote figures to $OUT"
