# TopOpt.jl Documentation

## Introduction

`TopOpt` is a topology optimization package written in [Julia](https://github.com/JuliaLang/julia).
It supports **structural mechanics** (linear elasticity) problems on continuum
and truss ground meshes, and **heat transfer** (heat conduction) problems on
continuum meshes, in 2D and 3D. Optimization is carried out through
[`Nonconvex.jl`](https://github.com/JuliaNonconvex/Nonconvex.jl), which provides
MMA, IPOPT, TOBS, Juniper, and other solvers.

## Installation

To install `TopOpt.jl`, run:

```julia
using Pkg
pkg"add TopOpt"
```

Visualization is provided by the `TopOptMakieExt` package extension, which
loads when `TopOpt` and `Makie` (or a Makie backend) are loaded in the same
session. Install `Makie.jl` and a backend (for example `GLMakie`) using:

```julia
pkg"add Makie, GLMakie"
```

To load the package, use:

```julia
using TopOpt
```

and to load the visualization extension together with a Makie backend, use:

```julia
using TopOpt, Makie, GLMakie
```

## Features

TopOpt.jl is organized around a small set of high-level building blocks:
problem types define the design domain and physics, differentiable functions
define objectives and constraints, filters regularize the design, and
algorithms drive the optimization. Every feature links to its reference page.

### Optimization domains

- **Continuum structural** (2D/3D linear elasticity): canonical
  `ElasticityProblem` construction with arbitrary supports/loads and optional
  domain masks, plane stress or plane strain constitutive laws, plus the
  `PointLoadCantilever`, `HalfMBB`, `LBeam` (conforming `LGrid` or
  full-rectangle masked domain), `TieBeam` presets and arbitrary meshes
  imported from Abaqus/FreeCAD `.inp` files via `InpStiffness`
  ([`TopOptProblems`](reference/TopOptProblems.md))
- **Structural truss** (2D/3D): `TrussProblem` and `PointLoadCantileverTruss`,
  with stress and buckling constraints
  ([`TrussTopOptProblems`](reference/TrussTopOptProblems.md))
- **Nonlinear mechanics** (2D/3D continuum and truss): total-Lagrangian
  `NonlinearFEASolver` with hyperelastic models, nonlinear NAND/SAND
  compatibilities, compliant mechanisms, tangent-stability constraints,
  pseudo-mass spurious-mode filtering, truss member Euler buckling, and
  critical-load continuation
  ([`FEA`](reference/FEA.md), [`Functions`](reference/Functions.md),
  [theory book](https://topopt.dev/dev/book/nonlinear-mechanics.html))
- **Heat conduction on continuum meshes** (2D/3D): `HeatConductionProblem`
  with Dirichlet, Neumann heat-flux, and fixed convective (Robin) boundary
  conditions, plus `HeatTree` and `SideHeatFluxRectangle`
  ([`TopOptProblems`](reference/TopOptProblems.md))
- Linear 2D/3D and quadratic 2D quadrilateral elements for generated grids;
  imported `.inp` meshes support linear and quadratic triangles,
  quadrilaterals, tetrahedra, and hexahedra
- Concentrated and distributed loads, multi-load cases (`MultiLoad`), and
  fixed/non-design regions ([`FixedElementProjectorFun`](reference/Functions.md))

### Optimization methods

- **Density-based**: SIMP and RAMP, with continuation
- **BESO** and **GESO** evolutionary algorithms, including optional
  element-density design representations and excluded-domain masks
  ([`Algorithms`](reference/Algorithms.md))
- **TOBS**: binary topology optimization via sequential integer programming
- **Level-set**: `SignedDistanceDensityMap` as a differentiable design
  representation on shared problems, plus the faithful OpenLSTO translation
  and shared-FEA reference drivers with hole nucleation, stress minimization,
  and marching-cubes geometry
  ([`LevelSet`](reference/LevelSet.md), [`OpenLSTO`](reference/OpenLSTO.md),
  [theory book, level-set chapters](https://topopt.dev/stable/book/12-levelset.html))
- Gradient-based optimization through
  [Nonconvex.jl](https://github.com/JuliaNonconvex/Nonconvex.jl): MMA, Ipopt,
  NLopt, augmented Lagrangian, nonlinear SDP (buckling), and Juniper
  (mixed-integer)

### Differentiable functions

Composable, Zygote-differentiable building blocks for objectives and
constraints ([guide](functions.md), [reference](reference/Functions.md)):

- **Objectives**: `ComplianceFun`, `NonlinearComplianceFun`,
  `OutputDisplacementFun` (compliant-mechanism output-displacement objective),
  `VolumeFun`, `ThermalComplianceFun`, `MeanComplianceFun`, `BlockComplianceFun`
- **Responses**: `DisplacementFun`, `NonlinearDisplacementFun`,
  `TemperatureFun`, `StressTensorFun`, `von_mises_stress_function`,
  `StressPNormFun`, `epsilon_relaxed`, `TrussStressFun`
- **Nonlinear SAND and stability**: `ElementResidualFun`,
  `ElementTangentFun`, `NonlinearResidualFun`, `NonlinearTangentFun`,
  `NonlinearSANDProblem`, `NonlinearStabilityFun`, `SANDStabilityFun`,
  `TangentStabilityFun`, `TrussMemberBucklingFun`,
  `nonlinear_critical_load`, `NonlinearCriticalLoadFun`
- **Buckling**: `ElementKFun`, `AssembleKFun`, `TrussElementKσFun`,
  `ContinuumElementKσFun`
- **Parametrization**: `AbstractDesignRepresentation`,
  `DensityRepresentation`, `SignedDistanceDensityMap`, `NeuralNetworkFun`,
  `MaterialInterpolationFun`, `MultiMaterialVariablesFun`,
  `FixedElementProjectorFun`

### Filters and penalties

- `DensityFilterFun`, `SensFilterFun`, `ProjectedDensityFilterFun`
  ([`CheqFilters`](reference/CheqFilters.md))
- Power, rational, hyperbolic-sine, and linear penalties, and
  Heaviside/sigmoid projections ([`Utilities`](reference/Utilities.md))

### Linear system solvers

- Direct sparse Cholesky/QR factorization (`DirectSolver`)
- Preconditioned conjugate gradient, with assembly and matrix-free
  (`CGAssemblySolver`, `CGMatrixFreeSolver`)
- Custom solver and preconditioner hooks ([`FEA`](reference/FEA.md))

### Visualization and input/output

- Interactive and static (browser, camera-control) visualization through the
  `TopOptMakieExt` extension with [Makie.jl](https://makie.juliaplots.org/stable/)
- VTK export (`save_mesh`) and Abaqus/FreeCAD `.inp` import (`InpStiffness`)
- STL export of 3D level-set designs (`write_stl`)

### Handling uncertainty

- Mean and per-scenario compliance under load uncertainty
  (`MeanComplianceFun`, `BlockComplianceFun`)
- Reliability-based topology optimization

## Quick start

A minimal 2D SIMP example — minimize the compliance of a cantilever beam
subject to a volume-fraction constraint:

```julia
using TopOpt

# Problem setup (2D)
nels = (60, 20)
problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

# FEA solver with a power-law penalty
solver = FEASolver(DirectSolver, problem; xmin=1e-6, penalty=PowerPenaltyFun(3.0))

# Differentiable objective and constraint
comp = ComplianceFun(solver)
vol = VolumeFun(solver; fraction=true)
filter = DensityFilterFun(solver; rmin=2.0)
obj = x -> comp(filter(PseudoDensities(x)))
constr = x -> vol(filter(PseudoDensities(x))) - 0.3

# Optimize with MMA
x0 = fill(0.3, length(solver.vars))
model = Model(obj)
addvar!(model, zeros(length(x0)), ones(length(x0)))
add_ineq_constraint!(model, constr)
result = optimize(model, MMA87(), x0)

# The analysis uses the filtered physical density, so display it as well
topo = filter(PseudoDensities(result.minimizer)).x

# Visualize the result (requires Makie; the extension loads after TopOpt)
using Makie, GLMakie
fig = visualize(problem; topology=topo)
Makie.display(fig)
```

For an interactive camera-control app suitable for static HTML export, use
`visualize(problem; static=true, topology=topo)` with WGLMakie and initialize
Bonito with `Bonito.Page(exportable=true, offline=true)` first. This returns a
`Bonito.App`.

## Where to go next

```@raw html
<p>For the theory behind the methods, read the <a href="book/index.html">theory book</a>, which links each concept to the tutorials. In particular, <a href="book/12d-connections.html">Level-Set Method: Connections, Limits, and Special Cases</a> explains how the Hamilton–Jacobi level-set boundary method relates to the differentiable design representation.</p>
```

The [Tutorials](tutorials/index.md) walk through complete, commented examples
— compliance and volume minimization, stress-constrained and
buckling-constrained optimization, heat sinks, multi-material
parametrization, trusses, and level-set optimization. The sidebar lists the
full API reference, grouped by module.
