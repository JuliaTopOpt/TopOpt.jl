#!/usr/bin/env bash
# Re-render the figures of the "Feature Mapping" part.
# Override the Manim executable with MANIM=/path/to/manim and the Julia command
# with JULIA="julia --project=/path/to/env" if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/feature-mapping"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-feature-mapping}"
MANIM_BIN="${MANIM:-manim}"
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../tutorials}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

# The data in julia_out/ are committed; set RECOMPUTE=1 to recompute them.
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/coarse_quintic.txt" ]; then
    $JULIA_CMD "$HERE/capsule_map.jl" "$HERE/julia_out"
fi
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/component_rho.txt" ]; then
    $JULIA_CMD "$HERE/mmc_component.jl" "$HERE/julia_out"
fi
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/pipeline.txt" ]; then
    $JULIA_CMD "$HERE/pipeline.jl" "$HERE/julia_out"
fi
# The MMC/MMV runs and the four-representation comparison take a few minutes.
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/mmc_hist.txt" ]; then
    $JULIA_CMD "$HERE/mmc_run.jl" "$HERE/julia_out"
fi
# The 3D MBB benchmark takes about 20 minutes.
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/mmc3d_hist.txt" ]; then
    $JULIA_CMD "$HERE/mmc3d_run.jl" "$HERE/julia_out"
fi
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/compare.txt" ]; then
    $JULIA_CMD "$HERE/compare.jl" "$HERE/julia_out"
fi
if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/sens.json" ]; then
    $JULIA_CMD "$HERE/combine_sens.jl" "$HERE/julia_out"
fi

render_static() {
    local name="$1" scene="$2" file="${3:-figures.py}" res="${4:-$RESOLUTION}"
    local media="$MEDIA/static-$scene"
    "$MANIM_BIN" -qm -r "$res" -s --media_dir "$media" \
        -o "$scene" "$HERE/$file" "$scene"
    local png
    png="$(find "$media/images" -name "$scene.png" -print -quit)"
    cp "$png" "$OUT/$name.png"
}

render_static capsule_map CapsuleMap
render_static capsule_combine CapsuleCombine
render_static capsule_sensitivity CapsuleSensitivity
render_static mmc_component MMCComponent
render_static mmc_run MMCRun
render_static mmv_run MMVRun
render_static mmc3d_run MMC3DRun
render_static representation_compare RepresentationCompare
render_static representation_pipeline RepresentationPipeline pipeline.py 1600,1464

render_video() {
    local name="$1" scene="$2" file="$3"
    local media="$MEDIA/video-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o "$scene" "$HERE/$file" "$scene"
    local mp4
    mp4="$(find "$media" -name "$scene.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    "$HERE/../encode_mp4.sh" "$mp4" "$OUT/$name.mp4"
}

render_video component_motion ComponentMotion pipeline.py
# Poster: the turning point of the there-and-back loop (the most evolved
# layout), since the last frame equals the first.
ffmpeg -loglevel error -y -ss 6.0 -i "$OUT/component_motion.mp4" -frames:v 1 "$OUT/component_motion_poster.png"
# The gallery GIF of the README and the documentation front page.
ffmpeg -loglevel error -y -i "$OUT/component_motion.mp4" -vf \
    "fps=10,crop=990:500:58:272,scale=440:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=32[p];[b][p]paletteuse=dither=none" \
    "$HERE/../../../src/assets/gifs/feature_mapping.gif"

echo "Wrote figures to $OUT"
