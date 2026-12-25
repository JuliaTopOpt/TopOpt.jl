#!/usr/bin/env bash
# Re-render the static and animated figures for docs/book/05f-algorithms-practice.qmd.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/05f-algorithms-practice"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-05f-algorithms-practice}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

render_static() {
    local name="$1" scene="$2" file="${3:-figures.py}" res="${4:-$RESOLUTION}"
    local media="$MEDIA/static-$scene"
    "$MANIM_BIN" -qm -r "$res" -s --media_dir "$media" \
        -o "$scene" "$HERE/$file" "$scene"
    local png
    png="$(find "$media/images" -name "$scene.png" -print -quit)"
    cp "$png" "$OUT/$name.png"
}

render_anim() {
    local name="$1" scene="$2" file="${3:-figures.py}"
    local media="$MEDIA/anim-$name"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o "$scene" "$HERE/$file" "$scene"
    local mp4
    mp4="$(find "$media" -path "*/videos/${file%.py}/*/$scene.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    "$HERE/../encode_mp4.sh" "$mp4" "$OUT/$name.mp4"
    "$FFMPEG_BIN" -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

render_anim beso_ranking BESORanking beso_ranking.py
# Real BESO run (NumPy transcription of TopOpt.jl's loop; cached by beso_data.py).
render_anim beso_run BESORun
RESOLUTION=1600,1048 render_static geso_classes GESOClassesStatic
"$HERE/../trim_png.sh" "$OUT/geso_classes.png"
render_static stopped_too_early StoppedTooEarly
render_static history_diagnostics HistoryDiagnostics
# data/bin_*.txt come from ../05b-gradient-sqp-mma/data/runs1.jl (TopOpt.jl BESO, GESO, SIMP+MMA87)
render_static binary_comparison BinaryComparison
render_static beso_averaging BESOAveraging
render_static optimizer_flowchart OptimizerFlowchart flowchart.py 2400,1270

echo "Wrote figures to $OUT"
