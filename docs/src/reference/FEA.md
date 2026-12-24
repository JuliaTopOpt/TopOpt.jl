# `FEA`

This sub-module of `TopOpt` defines the finite-element analysis solvers used
inside topology optimization. The solver dispatches on two orthogonal axes:
the **physics** (`LinearElasticity` or `HeatTransfer`) and the **linear-system
algorithm** (`DirectSolver`, `CGAssemblySolver`, or `CGMatrixFreeSolver`).

```@meta
CurrentModule = TopOpt.FEA
```

## Abstract types

```@docs
AbstractFEASolver
AbstractPhysics
LinearElasticity
HeatTransfer
AbstractLinearSolver
SolverResult
```

## Linear solvers

```@docs
DirectSolver
CGAssemblySolver
CGMatrixFreeSolver
```

## FEA solver

```@docs
GenericFEASolver
FEASolver
```

## Nonlinear solvers

`NonlinearFEASolver` is the geometrically nonlinear total-Lagrangian solver
for hyperelastic continua and finite-deformation trusses. It uses Newton line
search, adaptive load stepping, free-DOF Dirichlet reduction, and consistent
tangents, and is exposed to NAND/SAND functions through differentiable residual
and tangent building blocks. The optional `strain_energy_interpolation`
keyword enables [`StrainEnergyInterpolation`](@ref), which blends the
finite-strain element energy with the linearized energy in low-density
elements so distorted void elements do not prevent convergence in
large-displacement topology optimization.

```@docs
NonlinearFEASolver
NonlinearSolveRecord
StrainEnergyInterpolation
solve_nonlinear!
tangent_matrix
solve_tangent!
```

## Matrix-free operators

```@docs
MatrixFreeOperator
MatrixOperator
```

## Convergence criteria

```@docs
ConvergenceCriteria
DefaultCriteria
EnergyCriteria
```

## Forward simulation

```@docs
simulate
```

## Internal CG solve

```@docs
cg_solve!
```