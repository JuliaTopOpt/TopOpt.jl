module Functions

using ..TopOpt: TopOpt, PENALTY_BEFORE_INTERPOLATION, PseudoDensities
using ..TopOptProblems, ..TrussTopOptProblems
using ..TopOptProblems: initialize_K, getdh
using ..FEA, ..CheqFilters
using ..Utilities, LinearAlgebra
using ..Utilities: get_ρ, get_ρ_dρ
using ..TrussTopOptProblems: getA, compute_local_axes
using IterativeSolvers: cg!
using Preconditioners: UpdatePreconditioner!

using Parameters: @unpack
using Ferrite, StaticArrays, SparseArrays, Statistics, ChainRulesCore
using Arpack: Arpack
using ForwardDiff: ForwardDiff
using Nonconvex: Nonconvex

export VolumeFun,
    ComplianceFun,
    DisplacementFun,
    NonlinearComplianceFun,
    NonlinearDisplacementFun,
    OutputDisplacementFun,
    ElementResidualFun,
    ElementTangentFun,
    AssembleResidualFun,
    AssembleTangentFun,
    NonlinearResidualFun,
    NonlinearTangentFun,
    NonlinearSANDProblem,
    NonlinearStressTensorFun,
    NonlinearVonMisesStressFun,
    NonlinearStressPNormFun,
    sand_residual,
    sand_tangent,
    expand_state,
    NonlinearStabilityFun,
    SANDStabilityFun,
    TangentStabilityFun,
    stability_diagnostics,
    TrussMemberBucklingFun,
    NonlinearCriticalLoadResult,
    nonlinear_critical_load,
    NonlinearCriticalLoadFun,
    MeanComplianceFun,
    BlockComplianceFun,
    AbstractFunction,
    von_mises_stress_function,
    StressPNormFun,
    generate_scenarios,
    hutch_rand!,
    hadamard!,
    TrussStressFun,
    NonlinearTrussStressFun,
    AssembleKFun,
    TrussElementKσFun,
    ContinuumElementKσFun,
    ElementKFun,
    apply_boundary_with_zerodiag!,
    apply_boundary_with_meandiag!,
    NeuralNetworkFun,
    TrainFunctionFun,
    PredictFunctionFun,
    NNParams,
    Coordinates,
    AbstractMLModel,
    getcentroids,
    StressTensorFun,
    ElementStressTensorFun,
    epsilon_relaxed,
    MaterialInterpolationFun,
    MultiMaterialVariablesFun,
    element_densities,
    tounit,
    ThermalComplianceFun,
    TemperatureFun,
    EigenfrequencyFun,
    cell_temperature,
    FixedElementProjectorFun,
    get_fixed_element_projector,
    get_free_variables,
    get_free_variable_count,
    AbstractDesignRepresentation,
    DensityRepresentation,
    design_dimension,
    CapsuleDensityMap,
    BSplineDensityMap,
    bspline_control_points,
    bspline_field,
    MorphableComponentDensityMap,
    initial_components,
    nodal_tdf,
    component_tdfs,
    feature_variable_bounds,
    PerimeterFun,
    SymmetricDensityRepresentation,
    grayness,
    checkerboard_measure

"""
    AbstractFunction{T}

Abstract supertype for all differentiable objective/constraint functions in
`TopOpt` (e.g. [`ComplianceFun`](@ref), [`VolumeFun`](@ref)). The parameter `T`
is the number type of the function's inputs and outputs.
"""
abstract type AbstractFunction{T} <: Nonconvex.NonconvexCore.AbstractFunction end

include("compliance.jl")
include("displacement.jl")
include("nonlinear.jl")
include("volume.jl")
include("trace.jl")
include("mean_compliance.jl")
include("block_compliance.jl")

# stress
include("stress_tensor.jl")
include("stress_pnorm.jl")

# ε-relaxation of stress constraints
include("stress_relaxation.jl")

# buckling
include("apply_boundary.jl")
include("assemble_K.jl")
include("element_ksigma.jl")
include("element_k.jl")
include("nonlinear_sand.jl")
include("nonlinear_stress.jl")
include("nonlinear_stability.jl")

include("truss_stress.jl")

include("neural.jl")

include("interpolation.jl")

# Shared element energy kernel (used by ComplianceFun and ThermalComplianceFun)
include("compute_element_energy.jl")

# Thermal compliance for heat transfer problems
include("thermal_compliance.jl")

# Eigenfrequency objective for linear-elasticity problems
include("eigenfrequency.jl")

# Nodal temperature function for heat transfer problems
include("temperature.jl")

# Fixed element projection for black/white handling
include("fixed_element.jl")

# Design-variable -> element-density representations
include("design_representation.jl")
include("capsule_density_map.jl")
include("component_density_map.jl")
include("bspline_density_map.jl")

# Manufacturability regularization, symmetry, and diagnostics
include("perimeter.jl")
include("symmetry_representation.jl")
include("diagnostics.jl")

end
