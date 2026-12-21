"""
    LevelSet

Standard optimization formulations for level-set topology optimization built
on TopOpt's shared problem, FEA, and differentiable-function machinery.

`TopOpt.OpenLSTO` remains a faithful self-contained translation of the C++
OpenLSTO code. This module provides composable building blocks for
level-set-based formulations that use the rest of TopOpt:

- [`LevelSetAreaFractionsFun`](@ref): a differentiable mapping from nodal
  signed-distance values to element area fractions.
- [`SignedDistanceDensityMap`](@ref): the level-set design representation that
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

[`compliance_minimization`](@ref), [`stress_minimization`](@ref), and
[`compliance_minimization_3d`](@ref) provide the boundary-evolution level-set
workflows using the shared `StiffnessTopOptProblem`/`FEASolver` structural
solve and `LevelSetSensitivityAnalysis`/`LevelSetSensitivityAnalysis3D`, while
reusing the `TopOpt.OpenLSTO` level-set geometry and boundary-evolution
primitives. The boundary sensitivity mapping is selected with
`sensitivity_mapping=:gauss_least_squares` (OpenLSTO weighted least-squares
sampling of Gauss-point fields) or `sensitivity_mapping=:local_perturbation`
(ParaLeSTO discrete-adjoint mapping through local signed-distance
perturbations). The stress driver additionally selects
`stress_aggregation=:element_average` or `:gauss_point` and configures the
density weight and active threshold.
"""
module LevelSet

using LinearAlgebra, SparseArrays
using Ferrite
using ChainRulesCore
using ..TopOpt: PseudoDensities
using ..Utilities
using ..TopOptProblems
using ..FEA
using ..CheqFilters
using ..Functions
import ..Functions: design_dimension, DensityRepresentation
import ..OpenLSTO

export LevelSetAreaFractionsFun,
    SignedDistanceDensityMap,
    initial_signed_distance,
    level_set_cell_permutation,
    level_set_node_permutation,
    to_ferrite_cells,
    to_level_set_cells,
    compliance_minimization,
    stress_minimization,
    compliance_minimization_3d,
    LevelSetResult,
    area_fractions

include("mapping.jl")
include("area_fractions.jl")
include("representation.jl")
include("level_set_analysis.jl")
include("level_set_sensitivity_mapping.jl")
include("level_set_drivers.jl")
include("level_set_analysis_3d.jl")
include("level_set_drivers_3d.jl")

end # module
