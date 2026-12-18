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

## Distributed DMDA cantilever POC

`PETScDMDAProblem` implements a structured 2D/3D Q1 linear-elasticity
cantilever on a PETSc `DMDA`. Each rank owns a block of cells, stores local
design densities, assembles a distributed PETSc matrix, solves with KSP, and
computes compliance and element sensitivities via local kernels plus MPI
reductions.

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

### Distributed Helmholtz density filter

`PETScDMDAFilter` solves the distributed PDE density filter

```math
(1 - r_{\min}^2 \nabla^2) \tilde\rho = \rho
```

on the cell DMDA of a `PETScDMDAProblem`, with natural Neumann boundary
conditions. The operator is symmetric positive definite, so the same filter
application also provides the transpose filter used for sensitivities.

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

The optimizer is a compact optimality-criteria proof of concept: design
updates are element-local, while the objective, volume constraint, and
bisection multiplier use `Allreduce`. It demonstrates the distributed
layout/assembly/solve/sensitivity/filter/reduction path; it is not a full
replacement for the serial `Nonconvex` workflows or the complete distributed
optimizer roadmap.
