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
    local media="$MEDIA/anim-$scene"
    "$MANIM_BIN" -qm -r "$RESOLUTION" --format=mp4 --media_dir "$media" \
        -o "$scene" "$HERE/figures.py" "$scene"
    local mp4
    mp4="$(find "$media" -path "*/videos/*/$scene.mp4" -not -path "*/partial_movie_files/*" -print -quit)"
    "$HERE/../encode_mp4.sh" "$mp4" "$OUT/$name.mp4"
    ffmpeg -loglevel error -y -sseof -0.5 -i "$mp4" -frames:v 1 "$OUT/${name}_poster.png"
}

render_static isoparametric_quadrature IsoparametricQuadrature
render_static bar_assembly BarAssembly
render_static dirichlet_partition DirichletPartition
render_static potential_energy_1d ComplianceEnergy
render_static boundary_value_problem BoundaryValueProblem
render_static plane_stress_strain PlaneStressStrain
render_static virtual_work VirtualWork
render_static q4_shape_functions Q4ShapeFunctions
render_static gauss_quadrature GaussQuadrature
render_static dof_numbering_spy DofNumberingSpy
render_static bc_spectrum BCSpectrum
render_anim strain_modes StrainModes
RESOLUTION=1600,1000 render_static hat_functions HatFunctionsStatic
RESOLUTION=1600,1000 render_static isoparametric_map IsoparametricMapStatic
render_anim hourglass_mode HourglassMode
render_anim rigid_body_modes RigidBodyModes
render_anim assembly_scatter AssemblyScatter
render_static energy_bowl_2d EnergyBowl2D
render_static cantilever_solution CantileverSolution
RESOLUTION=1600,900 render_static mesh_refinement MeshRefinementStatic
render_static galerkin_projection GalerkinProjection

echo "Wrote figures to $OUT"
