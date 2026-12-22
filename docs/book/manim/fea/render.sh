#!/usr/bin/env bash
# Re-render the FEA formulation static figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/fea"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-fea}"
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

render_static isoparametric_quadrature IsoparametricQuadrature
render_static bar_assembly BarAssembly
render_static dirichlet_partition DirichletPartition
render_static compliance_energy ComplianceEnergy

echo "Wrote figures to $OUT"
