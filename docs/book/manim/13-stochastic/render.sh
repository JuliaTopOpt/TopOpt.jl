#!/usr/bin/env bash
# Re-render the Chapter 28 (Stochastic and Reliability-Based Design) figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/13-stochastic"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-13-stochastic}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The TopOpt.jl load-scenario data in julia_out/ are committed; set RECOMPUTE=1
# to recompute them (about a minute).
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/estimators.json" ]; then
    $JULIA_CMD "$HERE/stoch_topopt.jl" "$HERE/julia_out"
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

render_static risk_measures RiskMeasures
render_static form_pma_geometry FormPmaGeometry
RESOLUTION=3200,3158 render_static exact_svd_compliance ExactSvdComplianceStatic
"$HERE/../trim_png.sh" "$OUT/exact_svd_compliance.png" 80
render_static estimator_choice EstimatorChoice
render_static load_rank_spectrum LoadRankSpectrum
render_static hutchinson_error HutchinsonError
render_static form_monte_carlo FormMonteCarlo
render_static mean_vs_cvar MeanVsCVaR
render_anim svd_rotate_stretch SVDRotateStretch

render_static uncertainty_taxonomy UncertaintyTaxonomy
render_static mean_std_pareto MeanStdPareto
RESOLUTION=1600,900 render_static hlrf_search HLRFSearchStatic

echo "Wrote figures to $OUT"
