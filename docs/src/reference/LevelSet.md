# `LevelSet`

`TopOpt.LevelSet` provides level-set as a design representation on TopOpt's
canonical structural problems and shared FEA/function machinery. The faithful,
self-contained OpenLSTO translation remains available as `TopOpt.OpenLSTO`.
See <a href="../book/12-levelset.html">Chapter 10 of the theory book</a> for
the mathematical relationship between Hamilton–Jacobi boundary evolution and
the differentiable design parameterization.

The module supports two equivalent design representations over the same
problem:

- `SignedDistanceDensityMap`: design variables are nodal signed-distance values;
  [`TopOpt.LevelSet.LevelSetAreaFractionsFun`](@ref) maps them differentiably
  to element area fractions.
- `DensityRepresentation`: element area fractions are the design variables
  directly, with [`LinearPenaltyFun`](@ref) as the material law.

Both produce `PseudoDensities` and compose with `FEASolver`, `ComplianceFun`,
`VolumeFun`, and `StressPNormFun` on the same [`ElasticityProblem`](@ref) or
benchmark problem.

Level-set-specific points to keep in mind:

- `SignedDistanceDensityMap` is a differentiable nodal map using a smooth
  Heaviside with physical `bandwidth` (default half the smallest cell size).
  The diffuse band is the regularization; the map has no eikonal constraint,
  transport, fast marching, or hole nucleation, and it optimizes nodal
  variables with the standard Nonconvex/MMA workflow.
- The shared-FEA boundary drivers are a different algorithm: they use a sharp
  marching-squares geometric area fraction, boundary shape sensitivities,
  a Newton-solved normal velocity and volume multiplier, Hamilton–Jacobi WENO
  transport, fast-marching reinitialization, and optional hole nucleation.
  Their `band_width` is an integer narrow-band width in grid cells, not the
  continuous Heaviside `bandwidth`.
- The boundary drivers do not call `ComplianceFun`, `VolumeFun`, or
  `StressPNormFun` as optimizer functions. They reuse the shared structural
  model and p-norm definition but compute sensitivities in
  `LevelSetSensitivityAnalysis` and enforce volume through the boundary
  velocity multiplier. `area_fractions(result)` returns sharp per-cell
  geometric fractions in level-set cell order; `result.areas` is the total
  material-fraction history.

There is no separate level-set optimization driver: define the objective and
constraint with the standard density-based functions and compose them with the
representation. The same `Nonconvex.Model`/`MMA87` workflow used for
density-based optimization applies to both representations:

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

solver = FEASolver(
    DirectSolver, problem; xmin = 1e-3, penalty = LinearPenaltyFun{Float64}()
)
comp = ComplianceFun(solver)
vol = VolumeFun(solver)

# Objective and constraint are defined on element densities.
objective(rho) = comp(rho)
constraint(rho) = vol(rho) - 0.5

# Map design variables through any representation.
rep = TopOpt.LevelSet.SignedDistanceDensityMap(problem; bandwidth = 0.5)
x0 = TopOpt.LevelSet.initial_signed_distance(problem, [(8, 4, 2), (16, 4, 2)])
n = design_dimension(rep)
bound = maximum(abs, x0) + rep.phi_bound

model = Model(x -> objective(rep(x)))
addvar!(model, fill(-bound, n), fill(bound, n))
add_ineq_constraint!(model, x -> constraint(rep(x)))
result = optimize(
    model,
    MMA87(),
    x0;
    options = MMAOptions(;
        maxiter = 20, tol = Nonconvex.Tolerance(; kkt = 1e-3), verbose = false
    ),
)
densities = rep(result.minimizer)
```

A full-rectangle L-beam problem with the excluded corner represented in
`domain_mask` works with both representations; the conforming `LBeam` mesh
works directly with the density representation. Stress minimization uses the
same API with `StressPNormFun` as the objective. The faithful
`TopOpt.OpenLSTO` translation and its shared-FEA-compatible boundary drivers
(`compliance_minimization`, `stress_minimization`, and
`compliance_minimization_3d`) remain available for the classical OpenLSTO
boundary formulation.

The shared 2D boundary drivers return a [`LevelSetResult`](@ref) containing
the final level set, boundary discretization, problem, solver, sensitivity
analysis, boundary conditions, and objective/area histories. Its `areas` field
is the total material-fraction history; [`area_fractions(result)`](@ref)
re-discretizes the final contour and returns the per-cell sharp geometric area
fractions in level-set cell order (x-fastest). By contrast,
`SignedDistanceDensityMap` evaluates a differentiable diffuse-interface map
using quadrature of a smooth Heaviside with bandwidth `b`; it is the nodal
optimization representation, not the sharp geometric output conversion.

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
SignedDistanceDensityMap
initial_signed_distance
LevelSetAreaFractionsFun
```

## Shared-FEA level-set drivers

```@docs
compliance_minimization
stress_minimization
compliance_minimization_3d
LevelSetResult
area_fractions
```
