#!/usr/bin/env bash
# Re-render the figures of the "Feature Mapping" part.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/feature-mapping"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-feature-mapping}"
MANIM_BIN="${MANIM:-manim}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../tutorials}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The data in julia_out/ are committed; set RECOMPUTE=1 to recompute them.
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/coarse_quintic.txt" ]; then
    $JULIA_CMD "$HERE/capsule_map.jl" "$HERE/julia_out"
fi
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/component_rho.txt" ]; then
    $JULIA_CMD "$HERE/mmc_component.jl" "$HERE/julia_out"
fi
# The MMC/MMV runs and the four-representation comparison take a few minutes.
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/mmc_hist.txt" ]; then
    $JULIA_CMD "$HERE/mmc_run.jl" "$HERE/julia_out"
fi
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/compare.txt" ]; then
    $JULIA_CMD "$HERE/compare.jl" "$HERE/julia_out"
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

render_static capsule_map CapsuleMap
render_static mmc_component MMCComponent
render_static mmc_run MMCRun
render_static mmv_run MMVRun
render_static representation_compare RepresentationCompare

echo "Wrote figures to $OUT"
