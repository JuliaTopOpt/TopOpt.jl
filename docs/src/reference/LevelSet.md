# `LevelSet`

`TopOpt.LevelSet` provides level-set as a design representation on TopOpt's
canonical structural problems and shared FEA/function machinery. The faithful,
self-contained OpenLSTO translation remains available as `TopOpt.OpenLSTO`.
See <a href="../book/12-levelset.html">Chapter 10 of the theory book</a> for
the mathematical relationship between Hamilton–Jacobi boundary evolution and
the differentiable design parameterization.

The module supports two equivalent design representations over the same
problem:

- `LevelSetRepresentation`: design variables are nodal signed-distance values;
  [`TopOpt.LevelSet.LevelSetAreaFractionsFun`](@ref) maps them differentiably
  to element area fractions.
- `DensityRepresentation`: element area fractions are the design variables
  directly, with [`LinearPenaltyFun`](@ref) as the material law.

Both produce `PseudoDensities` and compose with `FEASolver`, `ComplianceFun`,
`VolumeFun`, and `StressPNormFun` on the same [`ElasticityProblem`](@ref) or
benchmark problem.

For example, the same canonical problem can be optimized with either
representation:

```julia
using TopOpt

grid = RectilinearGrid((40, 20), (1.0, 1.0))
problem = ElasticityProblem(
    grid,
    1.0,
    0.3;
    supports = [(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads = [((40.0, 10.0), (0.0, -0.5))],
    planestress = true,
)

# Element-density representation
density_result = TopOpt.LevelSet.ersatz_compliance_minimization(problem)

# Level-set representation
levelset_result = TopOpt.LevelSet.level_set_compliance_minimization(
    problem; holes = [(8, 4, 2), (16, 4, 2)]
)
```

A full-rectangle L-beam problem with the excluded corner represented in
`domain_mask` works with both representations; the conforming `LBeam` mesh
works directly with the density representation. Stress minimization is
available through the corresponding `ersatz_stress_minimization` and
`level_set_stress_minimization` drivers.

The shared-FEA `compliance_minimization`, `stress_minimization`, and
`compliance_minimization_3d` drivers accept the same canonical problem object
and use the shared `FEASolver`/sensitivity analysis while keeping the faithful
`TopOpt.OpenLSTO` translation unchanged.

```@meta
CurrentModule = TopOpt.LevelSet
```

## Grid mapping

```@docs
level_set_cell_permutation
level_set_node_permutation
to_ferrite_cells
to_level_set_cells
```

## Level-set representation

```@docs
LevelSetRepresentation
initial_signed_distance
LevelSetAreaFractionsFun
```

## Standard optimization drivers

```@docs
ersatz_compliance_minimization
level_set_compliance_minimization
ersatz_stress_minimization
level_set_stress_minimization
```

## Shared-FEA level-set drivers

```@docs
compliance_minimization
stress_minimization
compliance_minimization_3d
LevelSetResult
LevelSetBoundaryConditions
area_fractions
```
