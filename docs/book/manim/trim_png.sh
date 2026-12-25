#!/usr/bin/env bash
# Trim the empty canvas around a rendered static figure and add a uniform margin.
# Storyboard figures (book_style.Storyboard) are laid out at a size that rarely
# matches the -r resolution; trimming keeps them from shrinking in the page.
# usage: trim_png.sh <file.png> [margin_px]
set -euo pipefail
png="$1"; margin="${2:-40}"
magick "$png" -fuzz 1% -trim +repage -bordercolor white -border "$margin" "$png"
