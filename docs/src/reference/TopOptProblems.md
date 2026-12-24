# `TopOptProblems`

This sub-module of `TopOpt` defines a number of standard topology optimization problems for the convenient testing of algorithms.

```@meta
CurrentModule = TopOpt.TopOptProblems
```

## Problem types

```@docs
AbstractTopOptProblem
```

### Structural problems

`StiffnessTopOptProblem` is an abstract type that a number of linear elasticity, quasi-static, topology optimization problems subtype.

```@docs
StiffnessTopOptProblem
```

### Canonical problem definition

`ElasticityProblem` is the canonical constructor for linear-elasticity
topology optimization problems. It takes a grid, material constants, support
specifications, point loads, and the plane-stress/plane-strain choice. The same
problem object can be used with density-based and level-set design
representations.

```julia
grid = RectilinearGrid((40, 20), (1.0, 1.0))
problem = ElasticityProblem(
    grid,
    1.0,
    0.3;
    supports = [(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads = [((40.0, 10.0), (0.0, -0.5))],
    planestress = true,
)
```

Excluded design-domain cells, such as the missing upper-right corner of an
L-shaped domain, can be supplied with `domain_mask` and queried with
`getdomainmask(problem)`. `getrectgrid(problem)` returns the underlying
`RectilinearGrid` when the problem is defined on one.

### Plane stress and plane strain

All 2D continuum problem constructors accept `planestress::Bool` (default
`false`, plane strain). `getplanestress(problem)` reports the selected law.
Both share the same shear modulus `μ = E/(2(1 + ν))`; they differ in the Lamé
constant `λ`:

- plane strain: `λ = Eν / ((1 + ν)(1 - 2ν))`, with `σzz = λ(εxx + εyy) ≠ 0`
  in the stress tensor;
- plane stress: `λ = Eν / (1 - ν²)`, with `σzz = 0`; the same 3×3 von Mises
  formula reduces to the plane-stress expression.

```julia
problem_ps = PointLoadCantilever(
    (40, 20), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true
)
problem_pe = PointLoadCantilever((40, 20), (1.0, 1.0), 1.0, 0.3, 1.0)
getplanestress(problem_ps)   # true
getplanestress(problem_pe)   # false
```

The constitutive choice is honored by stiffness assembly, `StressTensorFun`,
buckling stiffness, and the level-set sensitivity analyses; `MultiLoad`
forwards it to the underlying problem.

```@docs
ElasticityProblem
getrectgrid
getdomainmask
```

### Benchmark presets

The following named constructors are convenient presets that build
`StiffnessTopOptProblem` subtypes for standard benchmarks. `PointLoadCantilever`
is a cantilever beam problem with a point load as shown below. `HalfMBB` is the
half Messerschmitt-Bölkow-Blohm (MBB) beam problem commonly used in topology
optimization literature. `LBeam` and `TieBeam` are the common L-beam and
tie-beam test problems used in topology optimization literature. The
`PointLoadCantilever` and `HalfMBB` problems can be either 2D or 3D depending on
the type of the inputs to the constructor. If the number of elements and sizes
of elements are 2-tuples, the problem constructed will be 2D. And if they are
3-tuples, the problem constructed will be 3D. For the 3D versions, the point
loads are applied at mid-depth: at the midpoint of the right face for
`PointLoadCantilever` and at the midpoint of the top-left edge for `HalfMBB`.
The `TieBeam` and `LBeam` problems are always 2D.

`LBeam` can define the L shape in two equivalent ways: `mesh=:lshape` (default)
builds a conforming `LGrid` with the missing upper-right corner absent from the
mesh; `mesh=:rectangle` builds a full `RectilinearGrid` and marks the missing
corner as excluded domain in `getdomainmask`. The second form can be used by
both density-based and level-set representations.

For `HalfMBB`, the left edge has its horizontal displacement component fixed
(symmetry), the bottom-right node has its vertical displacement component
fixed (roller), and the downward point load is applied at the top-left corner.
For `TieBeam`, only the left edge is fixed in both displacement components;
distributed face pressures are applied on the `rightload` and `bottomload`
facesets.

```@docs
PointLoadCantilever
```

```@docs
HalfMBB
```

```@docs
LBeam
```

```@docs
TieBeam
```

### Reading INP Files

In `TopOpt.jl`, you can import a `.inp` file to an instance of the problem struct `InpStiffness`. This can be used to construct problems with arbitrary unstructured meshes, complex boundary condition domains and load specifications. The `.inp` file can be exported from a number of common finite element software such as: FreeCAD or ABAQUS.

```@docs
InpStiffness
```

### Heat transfer problems

`HeatTransferTopOptProblem` is an abstract type for heat-conduction topology
optimization. Its concrete subtype is `HeatConductionProblem` (rectilinear
grid), which supports temperature (Dirichlet), heat-flux (Neumann), concentrated
heat-source, and fixed convective (Robin) boundary conditions through the
`convection` keyword mapping faceset names to `(h, T∞)` pairs. `HeatTree` and
`SideHeatFluxRectangle` are convenience constructors that return a
`HeatConductionProblem` with standard boundary conditions.

```@docs
HeatTransferTopOptProblem
```

```@docs
HeatConductionProblem
```

```@docs
HeatTree
```

```@docs
SideHeatFluxRectangle
```

## Multi-load problems

```@docs
MultiLoad
RandomMagnitudeFun
```

## Grids

Grid types are defined in `TopOptProblems` because a number of topology
optimization problems share the same underlying grid but apply the loads and
boundary conditions at different locations. For example, the
`PointLoadCantilever` and `HalfMBB` problems use the same rectilinear grid type,
`RectilinearGrid`, under the hood. The `LBeam` problem uses `LGrid` for
`mesh=:lshape` and `RectilinearGrid` with a domain mask for
`mesh=:rectangle`. New problem types can be defined using the same grids with
different loads or boundary conditions.

```@docs
RectilinearGrid
```

```@docs
LGrid
```

```@docs
TieBeamGrid
```

## Problem accessors

The following accessors are available on every problem type (structural and
heat transfer):

```@docs
getdim
floattype
getdh
getcloaddict
getfacesets
getpressuredict
```

The following accessors apply to heat-transfer problems only:

```@docs
getk
getheatfluxdict
getconvectiondict
```

## Material accessors

```@docs
YoungsModulus
PoissonRatio
getplanestress
```

## Hyperelastic constitutive models

Hyperelastic materials provide the strain-energy density, first Piola–Kirchhoff
stress, and material tangent used by `NonlinearFEASolver`. The stress and
material tangent are evaluated analytically. By default two-dimensional
continuum models use the plane-strain embedding `F₃₃ = 1`; wrapping a model in
`PlaneStressHyperelastic(model)` enforces finite-strain plane stress by solving
`P₃₃ = 0` for the thickness stretch and condensing the in-plane tangent.
`TrussStVenantKirchhoff` is the 1D bar model used by nonlinear trusses.

`J2DeformationPlasticity` is a path-independent J2 deformation-theory model
with bilinear equivalent-stress hardening; in the elastic limit it matches
St. Venant–Kirchhoff, and it supports plane stress through
`PlaneStressHyperelastic`. `HyperelasticDamage(model; critical_energy,
max_damage)` is a potential-based continuum damage wrapper whose tangent
includes the damage-softening rank-one term; wrap plane stress outside it as
`PlaneStressHyperelastic(HyperelasticDamage(...))`. Both models are intended
for monotonic or proportional loading: they do not evolve an irreversible
plastic-strain or damage history, so unloading and cyclic response require a
stateful incremental formulation.

```@docs
AbstractHyperelasticModel
StVenantKirchhoff
NeoHookean
MooneyRivlin
Yeoh
ArrudaBoyce
TrussStVenantKirchhoff
PlaneStressHyperelastic
J2DeformationPlasticity
HyperelasticDamage
strain_energy_density
first_piola_stress
material_tangent
stress_measure
truss_axial_force_scalar
truss_axial_tangent_scalar
```

## Buckling analysis

```@docs
buckling
get_Kσs
```

## Element matrices

`element_mass_matrices` builds consistent element mass matrices with the same
interpolation and quadrature as the stiffness assembly. Together with the
element stiffness matrices, they support eigenfrequency analysis inspired by
openCFS's eigenfrequency optimization.

```@docs
ElementMatrix
rawmatrix
bcmatrix
element_mass_matrices
```

## Mesh output

```@docs
save_mesh
```

## Finite element backend

Currently, `TopOpt` uses [`Ferrite.jl`](https://github.com/KristofferC/Ferrite.jl) for FEA-related modeling. 
This means that all the problems above are described in the language and types of `Ferrite`.

## Matrices and vectors

```@docs
assemble
assemble_f!
assemble_convection_matrix
```

### `ElementFEAInfo`

```@docs
ElementFEAInfo
```

### `GlobalFEAInfo`

```@docs
GlobalFEAInfo
```
