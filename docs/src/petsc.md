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

The optimizer is a compact optimality-criteria proof of concept: design
updates are element-local, while the objective, volume constraint, and
bisection multiplier use `Allreduce`. It demonstrates the distributed
layout/assembly/solve/sensitivity/reduction path; it is not a full replacement
for the serial `Nonconvex` workflows or the complete distributed filter and
optimizer roadmap.
