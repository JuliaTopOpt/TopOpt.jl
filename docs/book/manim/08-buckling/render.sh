#!/usr/bin/env bash
# Re-render the Chapter 24 (Buckling Constraints) static figures.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/08-buckling"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-08-buckling}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The TopOpt.jl continuum-buckling data in julia_out/ are committed; set
# RECOMPUTE=1 to recompute them (about a minute).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/void.json" ]; then
    $JULIA_CMD "$HERE/buckling_topopt.jl" "$HERE/julia_out"
fi

render_static() {
    local name="$1" scene="$2" src="${3:-figures.py}"
    local media="$MEDIA/static-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" -s --media_dir "$media" \
        -o "$scene" "$HERE/$src" "$scene"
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

render_static stability_margin StabilityMargin
render_static geometric_stiffness GeometricStiffness
render_static sdp_vs_eigenvalue_aggregation SDPvsEigenvalueAggregation
RESOLUTION=3200,2374 render_static spurious_eigenmodes SpuriousEigenmodesStatic
"$HERE/../trim_png.sh" "$OUT/spurious_eigenmodes.png" 80

render_anim buckling_energy_landscape BucklingEnergyLandscape
render_static toggle_stability ToggleStability
render_static psd_cone PSDCone
render_static q4_column_check Q4ColumnCheck
render_static buckling_sdp_run BucklingSDPRun sdp_run.py
render_static eigenvalue_crossing EigenvalueCrossing
render_static lobpcg_ladder LOBPCGLadder
render_static spurious_void_modes SpuriousVoidModes
render_static load_displacement_paths LoadDisplacementPaths

render_static fiber_geometric_stiffness FiberGeometricStiffness
render_static bc_spectrum BCSpectrum

echo "Wrote figures to $OUT"
