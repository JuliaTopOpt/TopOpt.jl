module TopOptProblems

using Ferrite, StaticArrays, LinearAlgebra, ForwardDiff
using SparseArrays, Setfield
using ..TopOpt.Utilities
using ..TopOpt: PENALTY_BEFORE_INTERPOLATION
using ..Utilities: @forward_property
import ..Utilities: _stored_meandiag
using Distributions: Distributions, Uniform

using VTKDataTypes

import Ferrite: assemble!

"""
    AbstractTopOptProblem

Abstract supertype for all topology optimization problems (continuum
`StiffnessTopOptProblem`, `HeatTransferTopOptProblem`, and truss
`TrussProblem`). Every concrete subtype provides a `Ferrite.ConstraintHandler`
(`ch`), element metadata, and the accessors in this module (`getdim`, `getdh`,
`getncells`, ...).
"""
abstract type AbstractTopOptProblem end

include("grids.jl")
include("metadata.jl")
include("problem_types.jl")
include("elasticity_problem.jl")
include("hyperelasticity.jl")
include("nonlinear_materials.jl")
include("multiload.jl")
include("elementmatrix.jl")
include("matrices_and_vectors.jl")
include("mass.jl")
include("elementinfo.jl")
include("assemble.jl")
include("buckling.jl")

include(joinpath("IO", "IO.jl"))
using .InputOutput

export PointLoadCantilever,
    HalfMBB,
    LBeam,
    TieBeam,
    ElasticityProblem,
    RectilinearGrid,
    InpStiffness,
    StiffnessTopOptProblem,
    HeatTransferTopOptProblem,
    HeatConductionProblem,
    HeatTree,
    SideHeatFluxRectangle,
    AbstractTopOptProblem,
    getk,
    getpressuredict,
    getfacesets,
    getcloaddict,
    getconvectiondict,
    getdh,
    assemble_convection_matrix,
    GlobalFEAInfo,
    ElementFEAInfo,
    YoungsModulus,
    PoissonRatio,
    getplanestress,
    getrectgrid,
    getdomainmask,
    assemble,
    assemble_f!,
    buckling,
    get_Kσs,
    RaggedArray,
    ElementMatrix,
    rawmatrix,
    bcmatrix,
    element_mass_matrices,
    AbstractHyperelasticModel,
    StVenantKirchhoff,
    NeoHookean,
    MooneyRivlin,
    Yeoh,
    ArrudaBoyce,
    TrussStVenantKirchhoff,
    PlaneStressHyperelastic,
    J2DeformationPlasticity,
    HyperelasticDamage,
    stress_measure,
    strain_energy_density,
    first_piola_stress,
    material_tangent,
    truss_axial_force_scalar,
    truss_axial_tangent_scalar,
    save_mesh,
    RandomMagnitudeFun,
    MultiLoad

end # module
