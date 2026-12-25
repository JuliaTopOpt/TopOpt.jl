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

# The computed data in julia_out/ come from TopOpt.jl (tobs_run.jl) and are
# committed; set RECOMPUTE=1 to recompute them. NonconvexTOBS is a dependency of
# the tutorials environment, not of the package, so the script runs there.
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../tutorials}"
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/run_x.txt" ]; then
    $JULIA_CMD "$HERE/tobs_run.jl" "$HERE/julia_out"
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

# merged into tobs_iteration_count (item 831): render_static tobs_target_relaxation TOBSTargetRelaxation
render_static tobs_move_caps TOBSMoveCaps
render_static tobs_iteration_count TOBSIterationCount
render_static tobs_filtered_linear TOBSFilteredLinear
render_static tobs_filter_choice TOBSFilterChoice
render_static tobs_knapsack TOBSKnapsack
render_static tobs_binary_cube TOBSBinaryCube
render_anim tobs_run TOBSRun


render_static tobs_loop TobsLoop
echo "Wrote figures to $OUT"
