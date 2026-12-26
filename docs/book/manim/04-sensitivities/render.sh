#!/usr/bin/env bash
# Re-render the Chapter 8 (Sensitivities) figures.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/04-sensitivities"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-04-sensitivities}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The TopOpt.jl data in julia_out/ are committed; set RECOMPUTE=1 to recompute
# them (about a minute).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/hutchinson.json" ]; then
    $JULIA_CMD "$HERE/sens_topopt.jl" "$HERE/julia_out"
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
    "$FFMPEG_BIN" -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

render_static sensitivity_routes SensitivityRoutesComputed
render_static adjoint_workflow AdjointWorkflow
render_static adjoint_meaning AdjointMeaning
render_static compliance_energy ComplianceEnergy
render_static selfweight_split SelfWeightSplit
render_static adjoint_graph AdjointGraph
render_static implicit_function ImplicitFunction
# gradcost.json holds TopOpt.jl timings from gradient_cost.jl (machine dependent,
# so not rerun here): $JULIA_CMD gradient_cost.jl .
render_static gradient_cost GradientCost
render_static lowrank_loads LowRankLoads
render_static gradient_check GradientCheck
render_static pseudodensities_pipeline PseudodensitiesPipeline
render_anim hutchinson_probes HutchinsonProbes

echo "Wrote figures to $OUT"
