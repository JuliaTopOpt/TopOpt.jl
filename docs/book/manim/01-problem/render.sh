#!/usr/bin/env bash
# Re-render the Chapter 5 (The Standard Problem) figures.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/01-problem"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-01-problem}"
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

render_static representations Representations
render_static sizing_shape_topology SizingShapeTopology
render_static standard_problem_tradeoff StandardProblemTradeoff
RESOLUTION=1600,900 render_static nested_vs_simultaneous NestedVsSimultaneousStatic
render_static fixed_regions_masks FixedRegionsMasks
render_static benchmarks_cantilever_mbb BenchmarksCantileverMBB
render_static benchmarks_lbeam_tiebeam BenchmarksLBeamTieBeam
render_anim cantilever_evolution CantileverEvolution
render_anim two_spring_sweep TwoSpringSweep
render_static benchmark_gallery BenchmarkGallery
render_static forward_backward_loop ForwardBackwardLoop
render_static enumeration Enumeration
render_static microstructures Microstructures
render_static wellposedness WellPosedness

echo "Wrote figures to $OUT"
