#!/usr/bin/env bash
# Re-render the Chapter 25 (Heat Conduction) static figures.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/09-heat"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-09-heat}"
MANIM_BIN="${MANIM:-manim}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The SIMP runs (TopOpt.jl) are committed in julia_out/; set RECOMPUTE=1 to
# recompute them (a few minutes).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/heat_runs.json" ]; then
    $JULIA_CMD "$HERE/heat_runs.jl" "$HERE/julia_out"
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

render_anim() {
    local name="$1" scene="$2"
    local media="$MEDIA/anim-$name"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o "$scene" "$HERE/figures.py" "$scene"
    local mp4
    mp4="$(find "$media" -path "*/videos/figures/*/$scene.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    "$HERE/../encode_mp4.sh" "$mp4" "$OUT/$name.mp4"
    "${FFMPEG:-ffmpeg}" -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

render_static heat_boundary_problem HeatBoundaryProblem
render_static thermal_compliance_lift ThermalComplianceLift
render_static heat_benchmarks HeatBenchmarks
render_static design_dependent_convection DesignDependentConvection
render_static heat_plate_penalty HeatPlatePenalty
render_static heat_conductivity_bounds HeatConductivityBounds
render_anim volume_to_point_tree VolumeToPointTree

render_static heat_fin_convection HeatFinConvection

echo "Wrote figures to $OUT"
