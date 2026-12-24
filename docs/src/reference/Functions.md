# `Functions`

This sub-module of `TopOpt` defines the differentiable building blocks used in
topology optimization formulations. The narrative descriptions and constructor
examples live on the [Differentiable functions](../functions.md) page; the
entries below render the full docstrings.

```@meta
CurrentModule = TopOpt.Functions
```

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
PillFeatureMapping
feature_variable_bounds
```

## Manufacturability regularization and diagnostics

```@docs
PerimeterFun
grayness
checkerboard_measure
```

## ComplianceFun and volume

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
nonlinear continuum and truss problems. `NonlinearDisplacementFun` is returned
by `DisplacementFun(nonlinear_solver)`; `NonlinearComplianceFun` and
`CompliantMechanismFun` provide adjoint gradients through the equilibrium.

```@docs
NonlinearDisplacementFun
NonlinearComplianceFun
CompliantMechanismFun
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