#!/usr/bin/env bash
# Re-render the Reading a Result figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/14-reading"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-14-reading}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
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

# The static galleries below run TopOpt.jl SIMP (../topopt_simp.py) several times
# (a few minutes); results are cached by data14.py.
render_static mesh_gallery MeshGallery
render_static pitfalls_gallery PitfallsGallery
render_static start_dependence StartDependence
render_static density_histograms DensityHistograms
render_static real_history RealHistory
# Computed replacements for the former schematic animations and the
# local-minima gallery (data14b.py; TopOpt.jl runs in ../15-examples/runs).
render_static verification_dashboard VerificationDashboardComputed
render_static history_diagnostics HistoryDiagnosticsComputed
render_static local_minima LocalMinimaGallery

echo "Wrote figures to $OUT"
