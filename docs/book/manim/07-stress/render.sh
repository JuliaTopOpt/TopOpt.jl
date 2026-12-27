#!/usr/bin/env bash
# Re-render the Chapter 22 (Stress Constraints) static figures.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/07-stress"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-07-stress}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The TopOpt.jl stress fields in julia_out/ are committed; set RECOMPUTE=1 to
# recompute them (a few minutes; the L-bracket designs themselves come from
# lbracket_stress.jl).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/sens.json" ]; then
    $JULIA_CMD "$HERE/stress_fields.jl" "$HERE/julia_out"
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

render_static stress_relaxation StressRelaxation
render_static stress_aggregation StressAggregation
RESOLUTION=3200,2020 render_static stress_calibration StressCalibrationStatic
"$HERE/../trim_png.sh" "$OUT/stress_calibration.png" 80
render_anim stress_singular_optimum StressSingularOptimum
render_static stress_corner_convergence StressCornerConvergence
render_static von_mises_ellipse VonMisesEllipse
render_static stress_lbracket_julia StressLBracketJulia
render_static porous_cell_stress PorousCellStress
render_static gray_layer_line GrayLayerLine
render_static stress_sensitivity_fields StressSensitivityFields
render_static stress_gradient_paths StressGradientPaths

echo "Wrote figures to $OUT"
