#!/usr/bin/env bash
# Re-render the Chapter 18 (Level-Set Method: Boundary Evolution) figures and animation.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/12b-boundary-evolution"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-12b-boundary-evolution}"
MANIM_BIN="${MANIM:-manim}"
FFMPEG_BIN="${FFMPEG:-ffmpeg}"
RESOLUTION="1600,900"

mkdir -p "$OUT" "$MEDIA"

render_static() {
    local name="$1" scene="$2" src="${3:-figures.py}"
    local media="$MEDIA/static-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" -s --media_dir "$media" \
        -o "$scene" "$HERE/$src" "$scene"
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

render_static marching_squares_boundary MarchingSquaresBoundary
render_static sensitivity_mapping_variants SensitivityMappingVariants
render_static velocity_newton_clamp VelocityNewtonClamp
render_static upwind_cfl UpwindCFL
RESOLUTION=3200,2224 render_static weno_upwind_stencil WenoUpwindStencilStatic
"$HERE/../trim_png.sh" "$OUT/weno_upwind_stencil.png" 80
render_static marching_squares_cases MarchingSquaresCases
render_static initial_signed_distance InitialSignedDistance
render_static newton_iterates NewtonIterates
render_static local_perturbation LocalPerturbation local_perturbation.py
render_anim fast_marching_sets FastMarchingSets
render_static velocity_extension VelocityExtension
render_static topological_indicator TopologicalIndicator
render_static nucleation_filmstrip NucleationFilmstrip

render_static iteration_loop IterationLoop
echo "Wrote figures to $OUT"
