module FEA

using ..TopOpt: TopOpt, PENALTY_BEFORE_INTERPOLATION
using ..TopOptProblems, ..Utilities
using ..Utilities: get_ρ, get_ρ_dρ
using ..TrussTopOptProblems: TrussProblem, getA
using Ferrite, Setfield, Preconditioners
using IterativeSolvers, StaticArrays, SparseArrays
using LinearAlgebra
using Parameters: @unpack

export AbstractFEASolver,
    FEASolver,
    DirectSolver,
    CGAssemblySolver,
    CGMatrixFreeSolver,
    DefaultCriteria,
    EnergyCriteria,
    ConvergenceCriteria,
    simulate,
    AbstractPhysics,
    LinearElasticity,
    HeatTransfer,
    MatrixFreeOperator,
    MatrixOperator,
    NonlinearFEASolver,
    NonlinearSolveRecord,
    StrainEnergyInterpolation,
    solve_nonlinear!,
    tangent_matrix,
    solve_tangent!,
    SolverResult

# FEA solvers
"""
    AbstractFEASolver

Abstract type for all FEA solvers in TopOpt. `GenericFEASolver` is the concrete
implementation.
"""
abstract type AbstractFEASolver end

include("solvers_api.jl")  # Shared abstractions first
include("strain_energy_interpolation.jl")
include("nonlinear_solver.jl")
include("matrix_free_operator.jl")
include("convergence_criteria.jl")
include("matrix_free_apply_bcs.jl")

getcompliance(solver) = solver.u' * solver.globalinfo.K * solver.u
function getcompliance(
    solver::GenericFEASolver{T,Physics,CGMatrixFreeSolver}
) where {T,Physics}
    cache = _matrix_free_cache(solver)
    op = _matrix_free_operator(solver, solver.globalinfo.f, cache.meandiag)
    y = similar(solver.u)
    mul!(y, op, solver.u)
    return dot(solver.u, y)
end

end
