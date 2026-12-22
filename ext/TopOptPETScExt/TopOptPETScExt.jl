module TopOptPETScExt

using TopOpt
import TopOpt: ChainRulesCore
using TopOpt.ChainRulesCore: NoTangent, ZeroTangent, Tangent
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
include("distributed_loads.jl")
include("dmplex_filter.jl")
include("snes_solver.jl")
include("distributed_io.jl")
include("checkpoint.jl")
include("tao_solver.jl")
include("transient_heat.jl")
include("advanced_transient.jl")
include("advanced_features.jl")
include("tao_topopt.jl")
include("dmplex_transfer_device.jl")
include("thermoelastic.jl")
include("thermoelastic_sensitivity.jl")
include("thermoelastic_transient.jl")
include("nonlinear_snes.jl")
include("dmplex_features.jl")
include("petsc_utilities.jl")
include("stress_recovery.jl")
include("stress_constraints.jl")
include("dmplex_transient.jl")
include("dmplex_transient_elasticity.jl")
include("dmplex_thermoelastic.jl")
include("multimaterial.jl")
include("nonlinear_elasticity.jl")
include("dmplex_nonlinear_elasticity.jl")
include("nonlinear_function.jl")
include("ts_adjoint.jl")
include("ts_events.jl")
include("ts_solver_generic.jl")
include("adaptive_transfer.jl")
include("geometry_utilities.jl")

export PETScSolver,
    PETScMatrixFreeSolver, PETScSNESSolver, destroy_petsc_state!, petsc_ksp, petsc_snes
export petsc_save_checkpoint, petsc_load_checkpoint
export petsc_dmplex_transfer_density,
    petsc_dmplex_transfer_field, petsc_dmplex_transfer_fields
export petsc_dmda_transfer_density, petsc_dmda_transfer_field, petsc_dmda_transfer_fields
export petsc_solver_preset,
    petsc_set_solver_preset!,
    petsc_has_package,
    petsc_build_capabilities,
    petsc_random_samples,
    petsc_random_field,
    petsc_set_option!,
    petsc_clear_option!,
    petsc_load_options_file,
    petsc_options_prefix!,
    petsc_apply_options!
export petsc_device_type, petsc_device_info
export petsc_field_split!,
    petsc_pc,
    petsc_set_pc!,
    petsc_available_direct_solvers,
    petsc_direct_solver_available,
    petsc_log_stage,
    petsc_log_view
export petsc_sf_graph,
    petsc_sf_bcast!,
    petsc_sf_reduce!,
    petsc_tie_constraints,
    PetscFieldSplitConfig,
    PetscSFHandle
export petsc_snes_solve
export petsc_dm_labels,
    petsc_dm_label_value,
    petsc_dm_set_label!,
    petsc_dm_label_stratum,
    petsc_dm_adapt_label,
    petsc_dm_refine,
    petsc_dmplex_repartition
export petsc_save_fields_hdf5,
    petsc_load_fields_hdf5, petsc_save_trajectory, petsc_load_trajectory
export petsc_tao_minimize, petsc_tao_dmda_optimize!, petsc_tao_dmplex_optimize!
export petsc_dmda_stress,
    petsc_dmplex_stress,
    petsc_stress_constraint,
    petsc_dmda_stress_constraint,
    petsc_dmplex_stress_constraint
export petsc_tao_volume_constraints,
    petsc_tao_dmda_multimaterial_optimize!, petsc_tao_dmplex_multimaterial_optimize!
export petsc_dmda_nonlinear_elasticity,
    petsc_dmplex_nonlinear_elasticity, PETScNonlinearComplianceFun
export petsc_dmda_transient_heat_adjoint_ts
export petsc_ts_set_events!, petsc_ts_clear_events!, petsc_ts_solve
export petsc_dmplex_adapt_transfer,
    petsc_dmplex_rebuild_problem,
    petsc_dmda_interpolate_field,
    petsc_dmplex_interpolate_field,
    petsc_dmplex_mark_indicator,
    petsc_dmplex_label_faceset,
    petsc_dmplex_faceset_nodes
export PETScDMDAThermoElasticProblem,
    petsc_dmda_thermoelastic_forward,
    petsc_dmda_thermoelastic_sensitivity,
    PETScDMPlexThermoElasticProblem,
    petsc_dmplex_thermoelastic_forward,
    petsc_dmplex_thermoelastic_sensitivity,
    petsc_dmda_transient_thermoelasticity,
    petsc_dmda_transient_thermoelasticity_adjoint
export petsc_dmda_transient_heat,
    petsc_dmda_transient_heat_adjoint,
    petsc_dmplex_transient_heat,
    petsc_dmplex_transient_heat_adjoint_ts,
    petsc_dmda_transient_heat_nonlinear,
    petsc_dmda_transient_elasticity,
    petsc_dmplex_transient_elasticity,
    petsc_dmplex_transient_elasticity_adjoint_ts
export PETScDMPlexProblem, PETScDMPlexFilter, petsc_dmplex_forward, petsc_dmplex_optimize!
export PETScDMDAProblem,
    PETScDMDAHeatProblem,
    PETScDMDAFilter,
    petsc_dmda_forward,
    petsc_dmda_cantilever,
    petsc_dmda_optimize!

end
