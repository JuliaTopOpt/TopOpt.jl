"""
    LevelSet

Standard optimization formulations for level-set topology optimization built
on TopOpt's shared problem, FEA, and differentiable-function machinery.

`TopOpt.OpenLSTO` remains a faithful self-contained translation of the C++
OpenLSTO code. This module provides composable building blocks for
level-set-based formulations that use the rest of TopOpt:

- [`LevelSetAreaFractionsFun`](@ref): a differentiable mapping from nodal
  signed-distance values to element area fractions.
- [`LevelSetRepresentation`](@ref): the level-set design representation that
  maps design variables to `PseudoDensities`, like `DensityRepresentation`.
- [`initial_signed_distance`](@ref): initializes a nodal signed-distance field
  from circular holes.
- [`to_ferrite_cells`](@ref) / [`to_level_set_cells`](@ref): coordinate-based
  permutations between the level-set grid ordering (x-fastest) and Ferrite's
  cell ordering.

With `LinearPenaltyFun` and `xmin=0`, an `ElasticityProblem` uses the same
linear area-fraction stiffness weighting as the OpenLSTO translation, so
standard `ComplianceFun`, `VolumeFun`, and `StressPNormFun` objectives and
constraints can be composed with Nonconvex/MMA.

[`compliance_minimization`](@ref) and [`stress_minimization`](@ref) provide the
same 2D level-set workflows using the shared `StiffnessTopOptProblem`/`FEASolver`
structural solve and `LevelSetSensitivityAnalysis`, while reusing the
`TopOpt.OpenLSTO` level-set geometry and boundary-evolution primitives.
"""
module LevelSet

using LinearAlgebra, SparseArrays
using Ferrite
using ChainRulesCore
using ..TopOpt: PseudoDensities, PENALTY_BEFORE_INTERPOLATION, Nonconvex, MMA87, MMAOptions
using ..Utilities
using ..TopOptProblems
using ..FEA
using ..CheqFilters
using ..Functions
import ..Functions: design_dimension
import ..OpenLSTO

export LevelSetAreaFractionsFun,
    LevelSetRepresentation,
    initial_signed_distance,
    level_set_cell_permutation,
    level_set_node_permutation,
    to_ferrite_cells,
    to_level_set_cells,
    ersatz_compliance_minimization,
    level_set_compliance_minimization,
    ersatz_stress_minimization,
    level_set_stress_minimization,
    compliance_minimization,
    stress_minimization,
    compliance_minimization_3d,
    LevelSetResult,
    LevelSetBoundaryConditions,
    area_fractions

include("mapping.jl")
include("area_fractions.jl")
include("representation.jl")
include("level_set_analysis.jl")
include("level_set_drivers.jl")
include("level_set_analysis_3d.jl")
include("level_set_drivers_3d.jl")
include("optimization.jl")

end # module
