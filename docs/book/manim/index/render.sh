#!/usr/bin/env bash
# Re-render the preface figures. Override the Manim executable with MANIM=/path/to/manim.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/index"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-index}"
MANIM_BIN="${MANIM:-manim}"
mkdir -p "$OUT" "$MEDIA"
render_static() {
    local name="$1" scene="$2" media="$MEDIA/static-$2"
    "$MANIM_BIN" -qm -r 1600,900 -s --media_dir "$media" -o "$scene" "$HERE/figures.py" "$scene"
    cp "$(find "$media/images" -name "$scene.png" -print -quit)" "$OUT/$name.png"
}
render_static two_paradigms TwoParadigms
render_static two_language TwoLanguage
render_static topopt_loop TopOptLoop
# The dependency map uses its own, taller frame (set in deps.py).
"$MANIM_BIN" -qm -r 2400,2460 -s --media_dir "$MEDIA/deps" -o ChapterDependencies "$HERE/deps.py" ChapterDependencies
cp "$(find "$MEDIA/deps/images" -name ChapterDependencies.png -print -quit)" "$OUT/chapter_dependencies.png"
echo "Wrote figures to $OUT"
