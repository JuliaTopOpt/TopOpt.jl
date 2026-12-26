#!/usr/bin/env bash
# Re-render the figures of the history chapter.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/history"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-history}"
MANIM_BIN="${MANIM:-manim}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The data in julia_out/ are committed; set RECOMPUTE=1 to recompute them
# (a few minutes: 2000 optimality-criteria iterations on 2282 bars).
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/mbb.json" ]; then
    $JULIA_CMD "$HERE/gallery.jl" "$HERE/julia_out"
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

render_static history_timeline HistoryTimeline
render_static history_gallery HistoryGallery

echo "Wrote figures to $OUT"
