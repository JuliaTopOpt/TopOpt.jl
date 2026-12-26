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
        # House style (manim/book_style.py): Noto Sans, slate panels, the book palette.
        # Give fontFamily as a single name: a comma list makes the PNG labels fall back to monospace.
        # Extra padding: the screenshot is cropped tight to the diagram box.
        printf '%%%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Noto Sans", "primaryColor": "#F8FAFC", "primaryBorderColor": "#64748B", "fontSize": "18px", "primaryTextColor": "#0F172A", "secondaryColor": "#EFF6FF", "tertiaryColor": "#FFF7ED", "lineColor": "#64748B", "textColor": "#0F172A", "clusterBkg": "#F8FAFC", "clusterBorder": "#CBD5E1", "edgeLabelBackground": "#ffffff"}, "flowchart": {"diagramPadding": 40, "wrappingWidth": 320}}}%%%%\n'
        cat "$mmd"
        printf '```\n'
    } > "$dir/d.qmd"
    (cd "$dir" && quarto render d.qmd --quiet >/dev/null 2>&1)
    cp "$(find "$dir/d_files" -name '*.png' -print -quit)" "$FIG/$chapter/$name.png"
    echo "wrote figures/$chapter/$name.png"
    # Diagrams with `click ... href` lines also get a linked SVG for the HTML book.
    if grep -q '^ *click ' "$mmd"; then
        sdir="$WORK/$chapter-$name-svg"
        mkdir -p "$sdir"
        {
            printf -- '---\nformat:\n  html:\n    mermaid-format: svg\n---\n\n```{mermaid}\n'
            printf '%%%%{init: {"securityLevel": "loose", "htmlLabels": false, "theme": "base", "themeVariables": {"fontFamily": "Noto Sans", "primaryColor": "#F8FAFC", "primaryBorderColor": "#64748B", "fontSize": "18px", "primaryTextColor": "#0F172A", "secondaryColor": "#EFF6FF", "tertiaryColor": "#FFF7ED", "lineColor": "#64748B", "textColor": "#0F172A", "clusterBkg": "#F8FAFC", "clusterBorder": "#CBD5E1", "edgeLabelBackground": "#ffffff"}, "flowchart": {"diagramPadding": 20, "htmlLabels": false, "wrappingWidth": 320}}}%%%%\n'
            cat "$mmd"
            printf '```\n'
        } > "$sdir/d.qmd"
        (cd "$sdir" && quarto render d.qmd --quiet >/dev/null 2>&1)
        python3 "$HERE/extract_svg.py" "$sdir/d.html" "$FIG/$chapter/$name.svg"
        echo "wrote figures/$chapter/$name.svg"
    fi
done
