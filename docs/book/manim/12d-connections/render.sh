#!/usr/bin/env bash
# Re-render the Chapter 12d (Level-Set Method: Connections and Limits) static figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/12d-connections"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-12d-connections}"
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

render_static representation_hierarchy RepresentationHierarchy
render_static diffuse_sharp_limit DiffuseSharpLimit
render_static shape_vs_nodal_step ShapeVsNodalStep
render_static nodal_image_set NodalImageSet
render_static trust_region_velocity TrustRegionVelocity
render_static tangential_vs_normal TangentialVsNormal
render_static metric_directions MetricDirections
render_static nodal_image_set NodalImageSet
render_static trust_region_velocity TrustRegionVelocity
render_static tangential_vs_normal TangentialVsNormal
render_static metric_directions MetricDirections

echo "Wrote figures to $OUT"
