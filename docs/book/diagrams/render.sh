#!/usr/bin/env bash
# Re-render the book's flowcharts from their Mermaid sources.
#
# The book does not embed live Mermaid cells: rendering chapters to ipynb (the
# review previews built in CI) would need headless Chrome for every diagram.
# Instead each diagram lives here as diagrams/<chapter>/<name>.mmd and is
# rendered once to figures/<chapter>/<name>.png, which the chapter includes as
# an ordinary image. Edit the .mmd file, then run this script (needs Quarto and
# a local Chrome/Chromium).
#
# Usage: diagrams/render.sh [path/to/diagram.mmd ...]   (default: all)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIG="$HERE/../figures"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if [ "$#" -eq 0 ]; then
    mapfile -t files < <(find "$HERE" -name '*.mmd' | sort)
else
    files=("$@")
fi

for mmd in "${files[@]}"; do
    mmd="$(cd "$(dirname "$mmd")" && pwd)/$(basename "$mmd")"
    chapter="$(basename "$(dirname "$mmd")")"
    name="$(basename "$mmd" .mmd)"
    dir="$WORK/$chapter-$name"
    mkdir -p "$dir" "$FIG/$chapter"
    {
        printf -- '---\nformat:\n  html:\n    mermaid-format: png\nfig-dpi: 200\n---\n\n```{mermaid}\n'
        # Extra padding: the screenshot is cropped tight to the diagram box.
        printf '%%%%{init: {"flowchart": {"diagramPadding": 40}}}%%%%\n'
        cat "$mmd"
        printf '```\n'
    } > "$dir/d.qmd"
    (cd "$dir" && quarto render d.qmd --quiet >/dev/null 2>&1)
    cp "$(find "$dir/d_files" -name '*.png' -print -quit)" "$FIG/$chapter/$name.png"
    echo "wrote figures/$chapter/$name.png"
done
