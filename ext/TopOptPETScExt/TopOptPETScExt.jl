module TopOptPETScExt

using TopOpt
using TopOpt: PseudoDensities, Ferrite
using TopOpt.FEA
using TopOpt.FEA:
    AbstractLinearSolver,
    GenericFEASolver,
    MatrixFreeOperator,
    _build_matrix_free_cache,
    _can_skip_global_K_assembly,
    _ensure_operator_cache!,
    _matrix_free_cache_matches,
    _repair_zero_diagonal!,
    _update_matrix_free_cache!,
    solve_system!
using TopOpt.TopOptProblems
using TopOpt.Utilities: getpenalty, get_ρ, get_ρ_dρ
using PETSc
using SparseArrays, LinearAlgebra, StaticArrays

const MPI = PETSc.MPI

include("petsc_solvers.jl")
include("dmda_poc.jl")
include("dmplex_adapter.jl")
include("dmplex_filter.jl")
include("snes_solver.jl")
include("distributed_io.jl")
include("checkpoint.jl")
include("tao_solver.jl")
include("transient_heat.jl")

export PETScSolver,
    PETScMatrixFreeSolver, PETScSNESSolver, destroy_petsc_state!, petsc_ksp, petsc_snes
export petsc_save_checkpoint, petsc_load_checkpoint
export petsc_tao_minimize
export petsc_dmda_transient_heat
export PETScDMPlexProblem, PETScDMPlexFilter, petsc_dmplex_forward, petsc_dmplex_optimize!
export PETScDMDAProblem,
    PETScDMDAHeatProblem,
    PETScDMDAFilter,
    petsc_dmda_forward,
    petsc_dmda_cantilever,
    petsc_dmda_optimize!

end
