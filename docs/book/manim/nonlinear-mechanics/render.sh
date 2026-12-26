#!/usr/bin/env bash
# Re-render the Nonlinear Mechanics chapter figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/nonlinear-mechanics"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-nonlinear-mechanics}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The data in julia_out/ are committed; set RECOMPUTE=1 to recompute them with
# TopOpt.jl (about a minute).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/truss.json" ]; then
    $JULIA_CMD "$HERE/nl_data.jl" "$HERE/julia_out"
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

render_anim compliance_vs_compliant_mechanism ComplianceVsCompliantMechanism
render_static nl_configurations NLConfigurations
render_static nl_rotation NLRotation
render_static nl_cantilever NLCantilever
render_static nl_material_models NLMaterialModels
render_static nl_truss_path NLTrussPath
render_static nl_solve_loop NLSolveLoop
render_anim nl_newton NLNewton
render_static nl_weak_form NLWeakForm

echo "Wrote figures to $OUT"
