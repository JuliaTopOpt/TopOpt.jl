#!/usr/bin/env bash
# Re-render the FEA formulation figures and animations.
# Override the Manim executable with MANIM=/path/to/manim if needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../../figures/fea"
MEDIA="${TOPO_OPT_MANIM_MEDIA:-/tmp/topopt-book-manim-fea}"
MANIM_BIN="${MANIM:-manim}"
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
    local media="$MEDIA/anim-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o "$scene" "$HERE/figures.py" "$scene"
    local mp4
    mp4="$(find "$media" -path "*/videos/*/$scene.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    "$HERE/../encode_mp4.sh" "$mp4" "$OUT/$name.mp4"
    ffmpeg -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

# Encode with a white margin (60 px left/right, 100 px below) so player controls never cover content.
encode_padded() {          # encode_padded in.mp4 out.mp4 [filter] [input options...]
    local in="$1" out="$2" vf="${3:-pad=iw+120:ih+100:60:0:white}"
    shift 3 2>/dev/null || shift $#
    ffmpeg -nostdin -loglevel error -y "$@" -i "$in" -vf "$vf" -c:v libx264 -preset slow \
        -tune animation -crf 28 -pix_fmt yuv420p -movflags +faststart -an "$out"
}

# The whole FEA pipeline animation (fig-fea-pipeline-preview, fig-fea-pipeline) and four fragments of it.
render_pipeline() {
    local media="$MEDIA/anim-FEAPipeline"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o FEAPipeline "$HERE/pipeline.py" FEAPipeline
    local mp4
    mp4="$(find "$media" -path "*/videos/*/FEAPipeline.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    encode_padded "$mp4" "$OUT/fea_pipeline.mp4"
    ffmpeg -loglevel error -y -sseof -0.5 -i "$OUT/fea_pipeline.mp4" -frames:v 1 "$OUT/fea_pipeline_poster.png"
    # fragments shown in the chapter sections (the video has no title block; the caption carries it):
    # the element step is rendered on its own (no global matrix); the others are cut at the step
    # times the scene writes
    local crop="pad=iw+120:ih+100:60:0:white"
    local fmedia="$MEDIA/anim-FEAPipeline-element"
    PIPELINE_FRAGMENT=element "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$fmedia" \
        -o FEAPipeline "$HERE/pipeline.py" FEAPipeline
    local fmp4
    fmp4="$(find "$fmedia" -path "*/videos/*/FEAPipeline.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    encode_padded "$fmp4" "$OUT/fea_pipeline_element.mp4" "$crop"
    python3 - "$HERE/pipeline_marks.json" <<'PY' | while read -r name t0 t1; do
import json, sys
m = json.load(open(sys.argv[1]))
t = {label.split(" ")[0]: time for time, label in m}
for name, a, b in [("assembly", "3c", "4"), ("loads", "4", "5"), ("solve", "5", "end")]:
    print(name, t[a], t[b])
PY
        encode_padded "$mp4" "$OUT/fea_pipeline_$name.mp4" "$crop" -ss "$t0" -to "$t1"
    done
}

# The data in julia_out/ are committed (TopOpt.jl and Ferrite.jl runs); set
# RECOMPUTE=1 to recompute them with JULIA="julia --project=<repo root>".
JULIA_CMD="${JULIA:-julia --project=$HERE/../../../..}"
for script in galerkin_data weakform_data quadrature_data convergence_data higherorder_data cantilever_solution_data pipeline_data; do
    case "$script" in
        galerkin_data) target=galerkin.json ;;
        weakform_data) target=weakform_bar.json ;;
        quadrature_data) target=quadrature.json ;;
        convergence_data) target=convergence.json ;;
        higherorder_data) target=higherorder.json ;;
        cantilever_solution_data) target=cantilever_solution.json ;;
        pipeline_data) target=pipeline.json ;;
    esac
    if [ "${RECOMPUTE:-0}" = 1 ] || [ ! -f "$HERE/julia_out/$target" ]; then
        $JULIA_CMD "$HERE/$script.jl" "$HERE/julia_out"
    fi
done

# ONLY=pipeline renders just the pipeline animation
if [ "${ONLY:-}" = pipeline ]; then
    render_pipeline
    exit 0
fi

render_static isoparametric_quadrature IsoparametricQuadrature
render_static bar_assembly BarAssembly
render_static dirichlet_partition DirichletPartition
render_static potential_energy_1d ComplianceEnergy
render_static boundary_value_problem BoundaryValueProblem
render_static equilibrium_piece EquilibriumPiece
render_static nodal_balance NodalBalance
render_static plane_stress_strain PlaneStressStrain
render_static virtual_work VirtualWork
render_static q4_shape_functions Q4ShapeFunctions
render_static q4_eigenmodes Q4Eigenmodes extra_figures.py
render_static quadrature_rules QuadratureRules
render_static higher_order_bar HigherOrderBar
render_static parametric_kinds ParametricKinds
render_static stress_jumps StressJumps
render_static gauss_quadrature GaussQuadrature
render_static dof_numbering_spy DofNumberingSpy
render_static bc_spectrum BCSpectrum
render_anim strain_modes StrainModes
render_static hat_functions_intro HatFunctionsIntro
RESOLUTION=1600,1000 render_static hat_functions HatFunctionsStatic
RESOLUTION=1600,1000 render_static isoparametric_map IsoparametricMapStatic
render_anim hourglass_mode HourglassMode
render_anim rigid_body_modes RigidBodyModes
render_anim assembly_scatter AssemblyScatter
render_static energy_bowl_2d EnergyBowl2D
render_static cantilever_solution CantileverSolution
RESOLUTION=1600,900 render_static mesh_refinement MeshRefinementStatic
render_static galerkin_projection GalerkinProjection
render_static boundary_term BoundaryTerm
render_static weak_strong_loop WeakStrongLoop
render_static galerkin_tests GalerkinTests
render_static quadrature_exactness QuadratureExactness
render_static convergence_rates ConvergenceRates
render_anim test_function_wrong TestFunctionWrongGuess
render_anim test_function_exact TestFunctionExact
render_anim test_function_galerkin TestFunctionGalerkin
render_pipeline

echo "Wrote figures to $OUT"
