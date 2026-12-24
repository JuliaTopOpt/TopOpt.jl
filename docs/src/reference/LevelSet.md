# `LevelSet`

`TopOpt.LevelSet` provides level-set as a design representation on TopOpt's
canonical structural problems and shared FEA/function machinery. The faithful,
self-contained OpenLSTO translation remains available as `TopOpt.OpenLSTO`.
See [Level-Set Method: Connections, Limits, and Special Cases](https://topopt.dev/stable/book/12d-connections.html)
in the theory book for the mathematical relationship between Hamilton–Jacobi
boundary evolution and the differentiable design parameterization.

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
  Heaviside with physical `interface_width` (default half the smallest cell size).
  The diffuse band is the regularization; the map has no eikonal constraint,
  transport, fast marching, or hole nucleation, and it optimizes nodal
  variables with the standard Nonconvex/MMA workflow.
- The shared-FEA boundary drivers are a different algorithm: they use a sharp
  marching-squares geometric area fraction, boundary shape sensitivities,
  a Newton-solved normal velocity and volume multiplier, Hamilton–Jacobi WENO
  transport, fast-marching reinitialization, and optional hole nucleation.
  Their `narrow_band_cells` is an integer narrow-band width in grid cells, not the
  continuous Heaviside `interface_width`.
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
rep = TopOpt.LevelSet.SignedDistanceDensityMap(problem; interface_width = 0.5)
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

The shared 2D boundary drivers return a
[`TopOpt.LevelSet.LevelSetResult`](@ref) containing the final level set,
boundary discretization, problem, solver, sensitivity analysis, boundary
conditions, and objective/area histories. Its `areas` field is the total
material-fraction history;
[`TopOpt.LevelSet.area_fractions`](@ref) re-discretizes the final contour and
returns the per-cell sharp geometric area fractions in level-set cell order
(x-fastest). By contrast,
`SignedDistanceDensityMap` evaluates a differentiable diffuse-interface map
using quadrature of a smooth Heaviside with interface width `b` (`interface_width`); it is the nodal
optimization representation, not the sharp geometric output conversion.

## 2D and 3D scope

- **Nodal map and area fractions:** `SignedDistanceDensityMap`,
  `LevelSetAreaFractionsFun`, `ComplianceFun`, `VolumeFun`, and
  `StressPNormFun` support 2D bilinear/4-point and 3D trilinear/8-point
  rectilinear grids. Masks exclude cells in both dimensions.
- **2D boundary drivers:** `compliance_minimization` and
  `stress_minimization` require a 2D unit-cell `RectilinearGrid` and the
  2D plane-stress constitutive law; they use marching-squares geometry,
  `LevelSetSensitivityAnalysis`, and `LevelSetResult`.
- **3D boundary driver:** `compliance_minimization_3d` requires a 3D unit-cell
  `RectilinearGrid`, uses `OpenLSTO.LevelSet3D`, marching-cubes volume
  fractions, the 27-point hexahedral `LevelSetSensitivityAnalysis3D`, and
  `pin_support=:none|:soft|:hard`; it returns a named tuple with the final
  `level_set`, `compliances`, and `areas`.
- **Signed-distance initialization:** `initial_signed_distance` accepts 2D
  grid/problem/representation inputs; the 3D driver initializes its
  `OpenLSTO.LevelSet3D` from `[x, y, z, r]` hole vectors.

```julia
grid3 = RectilinearGrid((4, 2, 2), (1.0, 1.0, 1.0))
problem3 = ElasticityProblem(
    grid3, 1.0, 0.3;
    supports = [(x -> abs(x[1]) <= 1e-9, 1:3)],
    loads = [((4.0, 1.0, 1.0), (0.0, 0.0, -1.0))],
    planestress = false,
)
rep3 = TopOpt.LevelSet.SignedDistanceDensityMap(problem3; interface_width = 0.5)
sd3 = [sin(0.3 * i) for i in 1:design_dimension(rep3)]
densities3 = rep3(sd3)
```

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
