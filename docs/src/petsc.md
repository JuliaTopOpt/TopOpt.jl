# PETSc extension (proof of concept)

The optional `TopOptPETScExt` package extension provides PETSc linear algebra
backends while keeping the standard TopOpt problem/function API. It is loaded
when both `TopOpt` and `PETSc` are available:

```julia
using TopOpt
using PETSc

PETScExt = Base.get_extension(TopOpt, :TopOptPETScExt)
```

## PETSc KSP for existing problems

`PETScSolver` and `PETScMatrixFreeSolver` are `AbstractLinearSolver` backends
for existing serial `TopOpt` problems. Solver options passed to `FEASolver`
are stored and reused by all objective/constraint solves:

```julia
problem = PointLoadCantilever((40, 20), (1.0, 1.0), 1.0, 0.3, 1.0)
solver = FEASolver(
    PETScExt.PETScSolver,
    problem;
    xmin=0.01,
    ksp_type="cg",
    pc_type="jacobi",
    ksp_rtol=1e-8,
)
solver.vars .= 0.5
solver()
```

`TopOptPETScExt.PETScMatrixFreeSolver` wraps TopOpt's cached matrix-free
element operator in a PETSc `MatShell`, including a diagonal callback for
Jacobi preconditioning.

PETSc option prefixes and lifecycle controls are passed through the same solver
options:

```julia
solver = FEASolver(
    PETScExt.PETScSolver,
    problem;
    xmin=0.01,
    petsc_prefix="topopt_",
    options_at=:each_solve,
    ksp_type="cg",
    pc_type="jacobi",
    ksp_rtol=1e-8,
)
```

When `petsc_prefix` is set, `TopOptPETScExt` prefixes option keys that are not
already prefixed, so the solver reads `-topopt_ksp_type`, `-topopt_pc_type`,
and so on. Options in PETSc's global options database under the same prefix
take precedence, as in PETSc itself. Use `options_at=:each_solve` to reapply
options through the PETSc options database on every solve instead of only at
construction or first solve.

The backend caches its PETSc `KSP`, preconditioner, and operator on the TopOpt
solver. Repeated solves reuse the same objects while the option and nullspace
configuration is unchanged: `PETScSolver` updates the distributed PETSc matrix
values in place, and `PETScMatrixFreeSolver` refreshes the matrix-free operator
used by the `MatShell` callbacks. The cached solver is exposed for diagnostics
with `PETScExt.petsc_ksp(solver)`, and can be released explicitly with
`PETScExt.destroy_petsc_state!(solver)` before discarding the TopOpt solver.

For singular systems (for example pure Neumann heat transfer or floating
elasticity), pass `nullspace_constant=true` to remove the constant mode, or
`nullspace_vectors` with one or more vectors spanning the nullspace. Vectors are
orthonormalized before being attached to the PETSc matrix.

These serial-problem backends currently require a single MPI rank and fail
fast with a descriptive error on multi-rank communicators.

## Distributed structured DMDA backend (proof of concept)

`PETScDMDAProblem` implements 2D/3D Q1 structured-grid problems on a PETSc
`DMDA`, with optional linear elasticity (`D` displacement components per node)
or scalar heat conduction (one temperature component per node). Each rank owns
a block of cells, stores local design densities, assembles a distributed PETSc
matrix, solves with KSP, and computes compliance and element sensitivities via
local kernels plus MPI reductions.

The existing cantilever constructor remains available:

```julia
using PETSc, TopOpt
const MPI = PETSc.MPI
const PETScExt = Base.get_extension(TopOpt, :TopOptPETScExt)

prob = PETScExt.PETScDMDAProblem(
    (8, 4), (1.0, 1.0), 1.0, 0.3;
    comm=MPI.COMM_WORLD,
)
result = PETScExt.petsc_dmda_optimize!(
    prob;
    volume_fraction=0.5,
    max_iter=10,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
```

For custom elasticity or heat problems, pass homogeneous fixed DOFs and point
loads. Nodes are grid coordinates `NTuple{D,Int}` in `1:nels[d]+1`, and
components are `1:D` for elasticity or `1` for heat:

```julia
elastic = PETScExt.PETScDMDAProblem(
    (8, 4), (1.0, 1.0), 1.0, 0.3;
    fixed=(node, comp) -> node[1] == 1,        # or a collection/Dict of pairs
    loads=[((9, 2), 2, -1.0)],                # named tuples and Dict also work
    comm=MPI.COMM_WORLD,
)

heat = PETScExt.PETScDMDAHeatProblem(
    (8, 4), (1.0, 1.0), 1.0;
    fixed=(node, comp) -> node[2] == 1,        # cold bottom edge
    loads=[((5, 5), 1, 1.0)],                 # point heat source
    comm=MPI.COMM_WORLD,
)
heat_result = PETScExt.petsc_dmda_forward(
    heat;
    density=heat.density,
    penalty=1.0,                              # linear conductivity interpolation
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
```

`fixed` may be a predicate `(node, comp) -> Bool`, a collection of
`(node, comp)` pairs, or a dictionary mapping `(node, comp)` pairs to zero.
Point loads may be `(node, comp, value)` tuples, named tuples with `node`,
`comp`, and `value` fields, or a dictionary mapping `(node, comp)` pairs to
values. Fixed DOFs are homogeneous; loads applied to fixed DOFs fail fast.

Multiple load cases are passed with `load_cases`, and compliance is combined
using `load_weights` (`weights[c] * compliance[c]`). If weights are omitted,
multiple cases use uniform average weights; a single case uses weight one.

```julia
multi = PETScExt.PETScDMDAProblem(
    (8, 4), (1.0, 1.0), 1.0, 0.3;
    fixed=(node, comp) -> node[1] == 1,
    load_cases=[
        [((9, 2), 2, -1.0)],   # downward tip load
        [((9, 2), 1, 1.0)],    # horizontal tip load
    ],
    comm=MPI.COMM_WORLD,
)
result = PETScExt.petsc_dmda_forward(
    multi;
    load_weights=[0.7, 0.3],
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.compliance              # weighted objective
result.compliance_by_case      # per-load-case compliance
```

### Distributed Helmholtz density filter

`PETScDMDAFilter` solves the distributed PDE density filter

```math
(1 - r_{\min}^2 \nabla^2) \tilde\rho = \rho
```

on the cell DMDA of an elasticity or heat `PETScDMDAProblem`, with natural
Neumann boundary conditions. The operator is symmetric positive definite, so
the same filter application also provides the transpose filter used for
sensitivities.

```julia
filter = PETScExt.PETScDMDAFilter(prob; rmin=0.25)
filtered_design = similar(prob.density)
PETScExt.apply!(filtered_design, filter, prob.density)
PETSc.destroy!(filter)
```

Pass `filter_rmin=rmin` to `petsc_dmda_optimize!` to create and own a filter for
a filtered optimization run, or pass an existing `filter` object. With a
filter, the design variables and volume constraint remain unfiltered while the
compliance evaluation and its sensitivity chain rule use the filtered design.

The optimizer is a compact optimality-criteria proof of concept for compliance
or thermal-compliance minimization: design updates are element-local, while the
objective, volume constraint, and bisection multipliers use `Allreduce`. It
supports weighted multi-load objectives and additional disjoint regional volume
constraints:

```julia
result = PETScExt.petsc_dmda_optimize!(
    multi;
    volume_fraction=0.5,
    load_weights=[0.7, 0.3],
    constraints=[
        (mask=cell -> cell[1] <= 4, volume_fraction=0.35),
    ],
    filter_rmin=0.25,
    max_iter=10,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.volume_fraction
result.region_volume_fractions
result.case_compliances
```

Each entry in `constraints` is a `(mask, volume_fraction)` tuple or a named
tuple with `mask` and `volume_fraction` fields. A mask is a predicate taking a
cell `CartesianIndex{D}`, or a collection of cell indices. Region masks must be
disjoint; their fractions are relative to the number of cells in the region.
The global volume constraint remains active. Regional constraints are enforced
on the first design update, and an update that cannot satisfy them within the
move bounds fails fast.

It demonstrates the distributed
layout/assembly/solve/sensitivity/filter/reduction path for both elasticity and
heat; it is not a full replacement for the serial `Nonconvex` workflows or the
complete distributed optimizer roadmap.

## Distributed DMPlex adapter (proof of concept)

`PETScDMPlexProblem` converts an existing continuum TopOpt problem on a linear
Q1 Ferrite grid into a distributed PETSc `DMPlex`. Cells and coordinates are
read from the Ferrite grid, distributed with PETSc's DMPlex partitioning, and
paired with a vertex-based `PetscSection` carrying the displacement or
temperature DOFs. Cell and vertex numberings map DMPlex cells back to the
original Ferrite elements and design variables, so each rank owns a block of
cells and a local density vector.

```julia
problem = PointLoadCantilever((20, 10), (1.0, 1.0), 1.0, 0.3, 1.0)
dprob = PETScExt.PETScDMPlexProblem(problem; comm=MPI.COMM_WORLD)
result = PETScExt.petsc_dmplex_forward(
    dprob;
    penalty=3.0,
    xmin=1e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.compliance
result.gradient                  # local owned-cell sensitivities
result.volume_fraction
PETSc.destroy!(dprob)
```

The same adapter works for `HeatConductionProblem` and other continuum
`StiffnessTopOptProblem`/`HeatTransferTopOptProblem` models with linear Q1 cells.
Explicit loads and element body forces from TopOpt are distributed to the PETSc
right-hand side, and fixed DOFs are eliminated with distributed diagonal entries.

### DMPlex cell-graph filter and OC optimizer

`PETScDMPlexFilter` builds a distributed cell-graph Helmholtz filter using
Ferrite facet adjacency and cell-center distances. It solves `(I + r_min² L)ρ̃
= ρ`, where neighbor weights are `(r_min / dist)^2` and `r_min` is in the
coordinate units of the mesh. The cell operator lives on a cloned DMPlex cell
section, is symmetric positive definite, and its transpose is the same
application for sensitivities.

```julia
filter = PETScExt.PETScDMPlexFilter(dprob; rmin=0.5)
filtered_design = similar(dprob.density)
PETScExt.apply!(filtered_design, filter, dprob.density)
PETSc.destroy!(filter)

result = PETScExt.petsc_dmplex_optimize!(
    dprob;
    volume_fraction=0.5,
    max_iter=10,
    filter_rmin=0.5,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.history
result.volume_fraction
```

`petsc_dmplex_optimize!` is a distributed optimality-criteria proof of concept
for compliance or thermal compliance with a global volume constraint and an
optional filter (`filter_rmin` or an existing `filter`). Multi-load and regional
constraints are currently implemented on the DMDA path, not yet on the DMPlex
path.

Current proof-of-concept limits: 2D/3D linear Q1 cells, homogeneous Dirichlet
BCs (nonzero prescribed values and affine constraints fail fast), and serial
TopOpt element setup on each rank.
