module TopOpt

# Load Enzyme before Nonconvex/Ferrite/ForwardDiff/Zygote so its precompiled
# compiler caches are not invalidated by downstream method extensions.
using Enzyme: Enzyme
using Reexport, ChainRulesCore, Preferences

"""
    PENALTY_BEFORE_INTERPOLATION

Package preference for penalty application order.
Default is `true` (penalty applied before density interpolation).
Can be set using `Preferences.jl` with:
    using Preferences, TopOpt
    set_preferences!(TopOpt, "penalty_before_interpolation" => true/false)

Note: Changing this preference requires restarting Julia and recompiling the package.
"""
const PENALTY_BEFORE_INTERPOLATION = let
    pref = @load_preference("penalty_before_interpolation", "true")
    if pref isa Bool
        pref
    else
        parse(Bool, pref)
    end
end

@reexport using Nonconvex, NonconvexMMA, NonconvexSemidefinite, NonconvexPercival

# I: interpolated
# P: penalized
# F: filtered
struct PseudoDensities{I,P,F,T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    x::A
end
function Base.setindex!(A::PseudoDensities, x, inds...)
    A.x[inds...] = x
    return A
end
function PseudoDensities(x::A) where {T,N,A<:AbstractArray{T,N}}
    return PseudoDensities{false,false,false,T,N,A}(x)
end
function PseudoDensities{I,P,F}(x::A) where {I,P,F,T,N,A<:AbstractArray{T,N}}
    return PseudoDensities{I,P,F,T,N,A}(x)
end
function ChainRulesCore.rrule(
    ::Type{PseudoDensities{I,P,F,T,N,A}}, x
) where {I,P,F,T,N,A<:AbstractArray{T,N}}
    return PseudoDensities{I,P,F,T,N,A}(x), Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        (NoTangent(), Δ isa Tangent ? Δ.x : Δ)
    end
end

Base.BroadcastStyle(::Type{T}) where {T<:PseudoDensities} = Broadcast.ArrayStyle{T}()
function _find_pseudo(x)
    x isa PseudoDensities && return x
    if x isa Broadcast.Broadcasted
        return _find_pseudo(x.args)
    elseif x isa Tuple
        for arg in x
            found = _find_pseudo(arg)
            found === nothing || return found
        end
    end
    return nothing
end
_similar_dims_to_ints(dims::Tuple) = map(a -> a isa Integer ? Int(a) : length(a), dims)
function _similar_pseudo_storage(::Type{A}, dims::Tuple) where {A<:AbstractArray}
    int_dims = _similar_dims_to_ints(dims)
    A <: Array && return Array{eltype(A),length(int_dims)}(undef, int_dims)
    try
        return similar(A, int_dims)
    catch err
        err isa MethodError || rethrow()
        return Array{eltype(A),length(int_dims)}(undef, int_dims)
    end
end
function _similar_pseudo_storage(
    ::Type{A}, ::Type{ElType}, dims::Tuple
) where {A<:AbstractArray,ElType}
    int_dims = _similar_dims_to_ints(dims)
    A <: Array && return Array{ElType,length(int_dims)}(undef, int_dims)
    try
        return similar(A, ElType, int_dims)
    catch err
        err isa MethodError || rethrow()
        return Array{ElType,length(int_dims)}(undef, int_dims)
    end
end
function Base.similar(
    bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{TV}}, ::Type{ElType}
) where {I,P,F,T,N,A,TV<:PseudoDensities{I,P,F,T,N,A},ElType}
    p = _find_pseudo(bc.args)
    p === nothing &&
        throw(ArgumentError("PseudoDensities broadcast has no PseudoDensities argument."))
    bc_axes = axes(bc)
    storage = try
        similar(p.x, ElType, bc_axes)
    catch err
        err isa MethodError || rethrow()
        dims = map(a -> a isa Integer ? Int(a) : length(a), bc_axes)
        Array{ElType,length(dims)}(undef, dims)
    end
    return PseudoDensities{I,P,F}(storage)
end
function Base.similar(
    ::Type{<:TV}, axes::Tuple{Union{Integer,Base.OneTo},Vararg{Union{Integer,Base.OneTo}}}
) where {I,P,F,T,N,A,TV<:PseudoDensities{I,P,F,T,N,A}}
    return PseudoDensities{I,P,F}(_similar_pseudo_storage(A, axes))
end
function Base.similar(
    ::Type{TV}, ::Type{ElType}, dims::Tuple{Int,Vararg{Int}}
) where {I,P,F,T,N,A,TV<:PseudoDensities{I,P,F,T,N,A},ElType}
    return PseudoDensities{I,P,F}(_similar_pseudo_storage(A, ElType, dims))
end

function Base.IndexStyle(::Type{<:PseudoDensities{I,P,F,T,N,A}}) where {I,P,F,T,N,A}
    return Base.IndexStyle(A)
end
Base.length(x::PseudoDensities) = length(x.x)
Base.size(x::PseudoDensities, i...) = size(x.x, i...)
Base.axes(x::PseudoDensities) = axes(x.x)
Base.axes(x::PseudoDensities, d::Integer) = axes(x.x, d)
Base.getindex(x::PseudoDensities, i::Integer...) = x.x[i...]
Base.getindex(x::PseudoDensities, i::CartesianIndex) = x.x[i]
Base.sum(x::PseudoDensities) = sum(x.x)

# Resolve ambiguity with Base.similar(::Type{<:AbstractArray}, ::NTuple{N,Int})
function Base.similar(
    ::Type{TV}, dims::Tuple{Int,Vararg{Int}}
) where {I,P,F,T,N,A,TV<:PseudoDensities{I,P,F,T,N,A}}
    return PseudoDensities{I,P,F}(_similar_pseudo_storage(A, dims))
end

export PseudoDensities

# Utilities
include(joinpath("Utilities", "Utilities.jl"))
using .Utilities

function visualize(arg::T; kwargs...) where {T}
    # Heuristic: if a Makie backend is loaded but the extension still hasn't
    # precompiled (e.g. the user's precompile cache predates their current
    # Makie version), surface `retry_load_extensions!` so the fix is one line.
    if isdefined(Main, :Makie) ||
        isdefined(Main, :WGLMakie) ||
        isdefined(Main, :GLMakie) ||
        isdefined(Main, :CairoMakie)
        Base.retry_load_extensions()
    end
    return error(
        "`visualize` is not defined for input type `$T`. The Makie-backed " *
        "methods of `visualize` live in the `TopOptMakieExt` extension, " *
        "which loads automatically when a Makie backend (or `using Makie`) is " *
        "in your active environment alongside `using TopOpt`. Common fixes:" *
        "\n  · `using TopOpt` then `using Makie` (or `using WGLMakie`) in the " *
        "same session\n  · `using TopOpt, WGLMakie` to load both at once\n" *
        "  · Run `Base.retry_load_extensions()` if both are loaded but the " *
        "extension still isn't active.",
    )
end

function _static_visualization(arg::T; kwargs...) where {T}
    if isdefined(Main, :Makie) ||
        isdefined(Main, :WGLMakie) ||
        isdefined(Main, :GLMakie) ||
        isdefined(Main, :CairoMakie)
        Base.retry_load_extensions()
    end
    return error(
        "`visualize(...; static=true)` is not defined for input type `$T`. " *
        "It requires the WGLMakie backend: load it with `using WGLMakie` " *
        "(after `using TopOpt`) and configure `Bonito.Page(exportable=true, offline=true)` for static output.",
    )
end

# Topopology optimization problem definitions
include(joinpath("TopOptProblems", "TopOptProblems.jl"))

using LinearAlgebra, Statistics
using Reexport, Parameters, Setfield
@reexport using .TopOptProblems

# Truss Topopology optimization problem definitions
include(joinpath("TrussTopOptProblems", "TrussTopOptProblems.jl"))
@reexport using .TrussTopOptProblems

using Ferrite, StaticArrays
using Ferrite: getncells
export getncells

using ForwardDiff, IterativeSolvers#, Preconditioners
using VTKDataTypes
using VTKDataTypes: VTKUnstructuredData

const DEBUG = Base.RefValue(false)

# FEA solvers
include(joinpath("FEA", "FEA.jl"))
using .FEA

# Chequeurboard filter
include(joinpath("CheqFilters", "CheqFilters.jl"))
using .CheqFilters

# Objective and constraint functions
include(joinpath("Functions", "Functions.jl"))
@reexport using .Functions

# Various topology optimization algorithms
include(joinpath("Algorithms", "Algorithms.jl"))
using .Algorithms

# Level-set topology optimization (a self-contained port of OpenLSTO). Its
# names are accessed via `TopOpt.OpenLSTO` rather than re-exported here, to
# avoid clashing with Ferrite/TopOpt names (`Mesh`, `Boundary`, ...).
include(joinpath("OpenLSTO", "OpenLSTO.jl"))

# Standard level-set and ersatz-material formulations on the shared TopOpt FEA.
include(joinpath("LevelSet", "LevelSet.jl"))

# Enzyme reverse-mode rules for solver, adjoint, heuristic, and assembly functors.
include("enzyme_rules.jl")

export TopOpt,
    simulate,
    SensFilterFun,
    DensityFilterFun,
    ProjectedDensityFilterFun,
    MorphologyFilterFun,
    BilateralDensityFilterFun,
    AbstractFilterKernel,
    TwoStageKernel,
    ConeKernel,
    GaussianKernel,
    ConstantKernel,
    HelmholtzKernel,
    HelmholtzFilterOperator,
    filter_kernel,
    element_weight_matrix,
    DisplacementFun,
    NonlinearDisplacementFun,
    ComplianceFun,
    NonlinearComplianceFun,
    OutputDisplacementFun,
    ElementResidualFun,
    ElementTangentFun,
    AssembleResidualFun,
    AssembleTangentFun,
    NonlinearResidualFun,
    NonlinearTangentFun,
    NonlinearSANDProblem,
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
    ThermalComplianceFun,
    TemperatureFun,
    cell_temperature,
    FEASolver,
    GenericFEASolver,
    NonlinearFEASolver,
    NonlinearSolveRecord,
    StrainEnergyInterpolation,
    solve_nonlinear!,
    tangent_matrix,
    solve_tangent!,
    AbstractFEASolver,
    AbstractLinearSolver,
    AbstractPhysics,
    LinearElasticity,
    HeatTransfer,
    DirectSolver,
    CGAssemblySolver,
    CGMatrixFreeSolver,
    ConvergenceCriteria,
    SolverResult,
    MatrixFreeOperator,
    MatrixOperator,
    BESO,
    GESO,
    save_mesh,
    DefaultCriteria,
    EnergyCriteria,
    PowerPenaltyFun,
    RationalPenaltyFun,
    LinearPenaltyFun,
    SinhPenaltyFun,
    MMA87,
    MMA02,
    HeavisideProjectionFun,
    ModifiedHeavisideProjectionFun,
    SigmoidProjectionFun,
    ThresholdProjectionFun,
    ProjectedPenaltyFun,
    setpenalty!,
    visualize
end
