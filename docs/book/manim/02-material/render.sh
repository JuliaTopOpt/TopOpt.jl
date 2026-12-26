#!/usr/bin/env bash
# Re-render the Chapter 6 Manim figures into docs/book/figures/02-material.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/02-material"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-02-material}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The weak-design sweep in julia_out/ comes from TopOpt.jl and is committed;
# set RECOMPUTE=1 to recompute it (about a minute).
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/weak.json" ]; then
    $JULIA_CMD "$HERE/weak_sweep.jl" "$HERE/julia_out"
fi

render_static() {
    local name="$1" scene="$2" file="${3:-figures.py}"
    local media="$MEDIA/static-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" -s --media_dir "$media" \
        -o "$scene" "$HERE/$file" "$scene"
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

render_static density_to_stiffness DensityToStiffness
render_static penalty_families PenaltyFamilies
render_static penalty_vs_projection PenaltyVsProjection
render_static stiffness_floor StiffnessFloor
render_anim continuation_simp ContinuationSIMP
render_static penalty_comparison PenaltyComparison
render_static stiffness_per_volume StiffnessPerVolume
render_static grayness Grayness
render_static hashin_shtrikman HashinShtrikman
render_static floor_orderings FloorOrderings
render_static sensitivity_factor SensitivityFactor
render_anim weak_modes WeakModes
render_static penalty_envelope PenaltyEnvelope
render_anim penalty_sweep PenaltySweep
render_static projected_penalty_trap ProjectedPenaltyTrap
render_static ramp_concavity_slice RampConcavitySlice extra_figures.py

echo "Wrote figures to $OUT"
