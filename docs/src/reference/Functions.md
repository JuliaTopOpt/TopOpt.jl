# `Functions`

This sub-module of `TopOpt` defines the differentiable building blocks used in
topology optimization formulations. The narrative descriptions and constructor
examples live on the [Differentiable functions](../functions.md) page; the
entries below render the full docstrings.

```@meta
CurrentModule = TopOpt.Functions
```

## Structural response functions at a glance

| Function | Returns | Meaning |
|---|---|---|
| `ComplianceFun(solver)` | scalar `c(x)` | Linear compliance (total external work) `f_extᵀu = uᵀKu`; minimize it to maximize stiffness. Requires a linear `GenericFEASolver` on a `StiffnessTopOptProblem` with homogeneous Dirichlet BCs. |
| `NonlinearComplianceFun(solver)` | scalar `J(x)` | Finite-deformation external work `f_ext(x)ᵀu*(x)` at nonlinear equilibrium; the nonlinear stiffness objective. |
| `DisplacementFun(solver)` | vector `u(x)` (`DisplacementResult`) | Full nodal displacement response; `DisplacementFun(nonlinear_solver)` returns `NonlinearDisplacementFun`. A building block, not a scalar objective. |
| `OutputDisplacementFun(solver; output_dofs, output_weights=nothing, sign=-1, scale=1)` | scalar `J(x)` | Signed, scaled weighted sum of selected output displacement components. With default `sign=-1`, minimizing `J` maximizes weighted output displacement; this is the compliant-mechanism objective, not compliance. Works with linear and nonlinear solvers. |

See [Differentiable functions](../functions.md) for the full comparison and
examples.

## Abstract type

```@docs
AbstractFunction
```

## Design representations

Design representations map design variables to a full `PseudoDensities` field
so the same objective, constraint, and optimizer machinery works for both
element-density and level-set formulations.

```@docs
AbstractDesignRepresentation
design_dimension
DensityRepresentation
SymmetricDensityRepresentation
BSplineDensityMap
bspline_control_points
bspline_field
CapsuleDensityMap
MorphableComponentDensityMap
feature_variable_bounds
initial_components
component_tdfs
nodal_tdf
```

## Manufacturability regularization and diagnostics

```@docs
PerimeterFun
grayness
checkerboard_measure
```

## ComplianceFun and volume

`ComplianceFun(solver)` returns the scalar linear external work
`c(x) = f_extᵀu(x) = u(x)ᵀK(x)u(x)` for a linear `GenericFEASolver` on a
`StiffnessTopOptProblem` with homogeneous Dirichlet BCs; minimizing it
maximizes stiffness. It is not the compliant-mechanism objective: use
`OutputDisplacementFun` to maximize a selected output displacement, or
`NonlinearComplianceFun` for finite-deformation external work.

```@docs
ComplianceFun
VolumeFun
ThermalComplianceFun
MeanComplianceFun
BlockComplianceFun
```

## Eigenfrequency

`EigenfrequencyFun` evaluates a selected vibration mode of the generalized
eigenproblem formed from the stiffness and consistent mass matrices. Its
formulation is inspired by openCFS's eigenfrequency optimization.

```@docs
EigenfrequencyFun
```

## Nonlinear NAND and compliant mechanisms

These functions extend the differentiable NAND workflow to geometrically
nonlinear continuum and truss problems. `DisplacementFun(nonlinear_solver)`
returns `NonlinearDisplacementFun`, the vector-valued nodal displacement
response. `NonlinearComplianceFun` returns the scalar external work
`f_extᵀu*` at the nonlinear equilibrium, the nonlinear counterpart of
`ComplianceFun`. `OutputDisplacementFun` returns a signed, scaled weighted sum
of selected displacement components for either a linear or a nonlinear solver;
with default `sign=-1`, minimizing it maximizes the weighted output
displacement, which is the compliant-mechanism objective rather than
compliance minimization. All three provide adjoint gradients through the
equilibrium.

```@docs
NonlinearDisplacementFun
NonlinearComplianceFun
OutputDisplacementFun
```

## Nonlinear SAND building blocks

The nonlinear SAND API mirrors the linear `ElementKFun`/`AssembleKFun` blocks
with differentiable element residuals and tangents, free-DOF reduction, and a
convenience SAND problem view.

```@docs
ElementResidualFun
ElementTangentFun
AssembleResidualFun
AssembleTangentFun
NonlinearResidualFun
NonlinearTangentFun
NonlinearSANDProblem
sand_residual
sand_tangent
expand_state
```

## Nonlinear stress measures and constraints

`NonlinearStressTensorFun` evaluates differentiable element-averaged finite-strain
stress measures (`:piola`, `:cauchy`, `:pk2`, or `:green_lagrange`).
`NonlinearVonMisesStressFun` computes the corresponding element von Mises stress
with optional density relaxation, and `NonlinearStressPNormFun` aggregates it
with a p-norm. These functions compose with `epsilon_relaxed` and Nonconvex.jl
optimizers through their equilibrium adjoints.

```@docs
NonlinearStressTensorFun
NonlinearVonMisesStressFun
NonlinearStressPNormFun
```

## Nonlinear stability and buckling

`NonlinearStabilityFun` evaluates eigenvalue constraints at the nonlinear
equilibrium; `SANDStabilityFun` evaluates the same spectral constraints on the
SAND state; `TangentStabilityFun` exposes the PSD matrix constraint; and
`TrussMemberBucklingFun`, `stability_diagnostics`, `nonlinear_critical_load`,
and `NonlinearCriticalLoadFun` provide per-member Euler limits, spurious-mode
diagnostics/pseudo-mass filtering, and limit-point continuation.

```@docs
NonlinearStabilityFun
SANDStabilityFun
TangentStabilityFun
stability_diagnostics
TrussMemberBucklingFun
NonlinearCriticalLoadResult
nonlinear_critical_load
NonlinearCriticalLoadFun
```

## DisplacementFun and stress

`DisplacementFun(solver)` is the vector-valued nodal displacement response: it
returns the full `DisplacementResult` `u(x)` and dispatches to
`NonlinearDisplacementFun` for a `NonlinearFEASolver`. It is not a scalar
objective; use `ComplianceFun` or `NonlinearComplianceFun` for scalar external
work, or `OutputDisplacementFun` for a scalar weighted output displacement.
Stress functions consume `DisplacementResult` and are listed below.

```@docs
DisplacementFun
StressTensorFun
ElementStressTensorFun
StressPNormFun
von_mises_stress_function
epsilon_relaxed
TrussStressFun
NonlinearTrussStressFun
```

## Temperature

```@docs
TemperatureFun
cell_temperature
```

## Multi-load and trace estimation

```@docs
generate_scenarios
hutch_rand!
hadamard!
```

## Buckling helpers

```@docs
ElementKFun
AssembleKFun
apply_boundary_with_zerodiag!
apply_boundary_with_meandiag!
TrussElementKσFun
ContinuumElementKσFun
compute_element_energy
```

## Neural-network parametrization

```@docs
NeuralNetworkFun
TrainFunctionFun
PredictFunctionFun
AbstractMLModel
Coordinates
NNParams
getcentroids
```

## Multi-material

```@docs
MaterialInterpolationFun
MultiMaterialVariablesFun
element_densities
tounit
```

## Fixed element projection

`FixedElementProjectorFun` maps a reduced vector of free design variables to a
full element density vector, holding black (solid) and white (void) elements
fixed. Use `get_fixed_element_projector` to construct one from a problem or an
element count.

```@docs
FixedElementProjectorFun
```

```@docs
get_fixed_element_projector
```

```@docs
get_free_variables
```

```@docs
get_free_variable_count
```