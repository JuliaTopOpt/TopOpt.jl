# PETSc integration (proof of concept)

This page describes everything currently wrapped by `TopOptPETScExt`, the
optional TopOpt.jl package extension for [PETSc.jl](https://github.com/JuliaParallel/PETSc.jl).
It starts with the minimum needed to load and use the extension, then documents
the serial solvers, nonlinear SNES/TS/TAO workflows, field-split and block
preconditioners, distributed structured (`DMDA`) and unstructured (`DMPlex`)
backends, filters, optimizers, labels/adaptivity, `PetscSF` constraints, HDF5
I/O, options, lifecycle, and current limitations.

For a step-by-step worked example, see the
[PETSc integration tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc.html).

## Learning path: tutorials and reference

This guide is the conceptual and workflow overview. Each feature area has a
focused executable tutorial, and every signature, keyword, result field, and
error condition is collected in the
[API reference and recipes](petsc_reference.md).

| If you want to... | Start with |
|---|---|
| Load TopOpt and PETSc, solve a problem, build DMDA/DMPlex models | [PETSc integration tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc.html) |
| Query direct solvers, use field splits/GAMG, log stages, solve nonlinear SNES | [Solver controls tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_solver_controls.html) |
| Minimize with bounds/constraints, Hessians, monitors, or MPI local vectors | [Constrained TAO tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_constrained_tao.html) |
| Adaptive heat, time-dependent BCs, restart, HDF5 trajectories, adjoint gradients | [Advanced transient tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_advanced_transient.html) |
| DMPlex labels, refine/adapt/repartition, named HDF5 fields, VTK export | [DMPlex and I/O tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_dmplex_adapt_io.html) |
| Star-forest root/leaf maps and tied/periodic DOF elimination | [PetscSF and constraints tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_sf_constraints.html) |
| Distributed TAO drivers, nonlinear/structural TS, thermoelasticity, DMPlex migration, devices | [Advanced PETSc physics tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_advanced_physics.html) |
| Loads/BCs, presets/options, stress, nonlinear elasticity, native TSAdjoint, multi-material, adaptive transfer | [Production PETSc workflows tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_advanced_workflows.html) |
| Stress constraints, thermomechanics, DMPlex transients, Hessians, nonlinear objectives, interpolation/marking/labels | [Advanced optimization and geometry tutorial](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_optimization_geometry.html) |
| Look up a keyword, return field, recipe, or error message | [API reference and recipes](petsc_reference.md) |

### Five-minute mental model

| PETSc object | Plain-language meaning | Where this extension uses it |
|---|---|---|
| **KSP** | Krylov linear solver | `PETScSolver`, `PETScMatrixFreeSolver`, DMDA/DMPlex forward/optimizer solves |
| **PC** | Preconditioner inside a KSP | `pc_type=...`, field splits, GAMG/MG/direct packages |
| **SNES** | Nonlinear solver | `PETScSNESSolver` (linear interface), `petsc_snes_solve` (general residual) |
| **TAO** | Optimizer | `petsc_tao_minimize` with bounds, constraints, Hessians, distributed vectors |
| **TS** | Time integrator | `petsc_dmda_transient_heat` with adaptivity, monitors, time-dependent BCs |
| **DMDA** | Structured distributed grid | `PETScDMDAProblem`, `PETScDMDAHeatProblem`, `PETScDMDAFilter` |
| **DMPlex** | Unstructured distributed mesh | `PETScDMPlexProblem`, `PETScDMPlexFilter`, labels/adaptivity |
| **PetscSF** | Root/leaf communication map | `petsc_sf_*` helpers for halos, periodic BCs, ties |
| **Local owned slice** | This MPI rank's entries | Densities, nodal fields, TAO `x`, and gradients returned by distributed APIs |

## What is PETSc, and why an extension?

PETSc (Portable, Extensible Toolkit for Scientific Computation) is a library for
parallel linear and nonlinear algebra: distributed vectors and matrices,
Krylov solvers, preconditioners, nonlinear solvers (`SNES`), time integrators
(`TS`), optimization (`TAO`), and mesh managers such as `DMDA` and `DMPlex`.

`TopOptPETScExt` is a **package extension**, not a standalone package. It is
loaded automatically when both `TopOpt` and `PETSc` are loaded in the same Julia
session. TopOpt.jl does not need PETSc to be installed or initialized unless you
use this extension.

The extension keeps TopOpt's high-level problem/function/solver API intact:

- existing continuum problems and `FEASolver` objects can switch to PETSc
  linear or nonlinear state solvers;
- distributed structured and unstructured backends expose TopOpt-style
  compliance and sensitivity evaluations;
- all PETSc/MPI-specific objects remain inside the extension and are released
  with explicit cleanup calls.

## Installation and loading

Install PETSc.jl in your project:

```julia
using Pkg
Pkg.add("PETSc")
```

Then load both packages and retrieve the extension module:

```julia
using TopOpt
using PETSc

PETScExt = Base.get_extension(TopOpt, :TopOptPETScExt)
@assert PETScExt !== nothing
const MPI = PETSc.MPI
```

The extension is not a normal package, so `using TopOptPETScExt` does **not**
work; always access it through `Base.get_extension`.

The extension initializes PETSc lazily when a solver or distributed problem is
constructed, using the PETSc library matching the problem scalar type
(`Float64` by default). You may initialize explicitly if your workflow also
uses PETSc objects directly:

```julia
PETSC_LIB = PETSc.petsclibs[1]
PETSc.isinitialized(PETSC_LIB) || PETSc.initialize(PETSC_LIB)
```

Use `const MPI = PETSc.MPI` (or `PETScExt.MPI`) for communicators. The serial
`FEASolver` backends require one MPI rank; use the distributed DMDA/DMPlex
problem types for multi-rank runs. The serial PETSc KSP, matrix-free KSP, and
SNES backends also work unchanged with TopOpt truss problems (for example
`PointLoadCantileverTruss`).

## Choosing an API

| Goal | API | MPI support |
|---|---|---|
| Solve an existing TopOpt continuum problem with a PETSc KSP solver | `FEASolver(PETScExt.PETScSolver, problem; ...)` | Single rank only |
| Solve the same problem matrix-free through a PETSc `MatShell` | `FEASolver(PETScExt.PETScMatrixFreeSolver, problem; ...)` | Single rank only |
| Solve a linear system through PETSc `SNES` callbacks | `FEASolver(PETScExt.PETScSNESSolver, problem; ...)` | Single rank only |
| Build a distributed elastic/heat problem on a structured grid | `PETScDMDAProblem`, `PETScDMDAHeatProblem` | `MPI.COMM_WORLD` |
| Build a distributed unstructured problem from a continuum TopOpt problem | `PETScDMPlexProblem` | `MPI.COMM_WORLD` |
| Distributed Helmholtz/cell-graph density filter | `PETScDMDAFilter`, `PETScDMPlexFilter` | Same communicator as the problem |
| Distributed compliance/thermal-compliance OC optimization | `petsc_dmda_optimize!`, `petsc_dmplex_optimize!` | Problem communicator |
| Generic nonlinear residual/Jacobian solve | `petsc_snes_solve` | Local-vector callbacks and local-row/global-column explicit Jacobians |
| Field-split/block preconditioner on a cached solver | `petsc_field_split!`, `petsc_pc`, `petsc_set_pc!` | Single rank for serial TopOpt solvers |
| Distributed/constrained optimization | `petsc_tao_minimize(...; comm=...)` with constraints/bounds | Distributed bounds, constraint/Hessian rows, and Hessian-vector products |
| Discrete transient-heat design sensitivities | `petsc_dmda_transient_heat_adjoint` | Problem communicator |
| Distributed labels/adaptivity/repartitioning | `petsc_dm_labels`, `petsc_dm_adapt_label`, `petsc_dm_refine`, `petsc_dmplex_repartition` | Problem communicator |
| Star-forest communication and tied constraints | `petsc_sf_graph`, `petsc_sf_bcast!`, `petsc_sf_reduce!`, `petsc_tie_constraints` | `PetscSF` communicator |
| Named HDF5 fields and time trajectories | `petsc_save_fields_hdf5`, `petsc_load_fields_hdf5`, `petsc_save_trajectory`, `petsc_load_trajectory` | Problem communicator |

## Solver options, prefixes, nullspaces, and caching

All PETSc solver keyword arguments are passed through the normal TopOpt
`FEASolver` keyword list and stored on the solver, so objective and constraint
evaluations reuse the same settings. Common options include:

- KSP: `ksp_type`, `ksp_rtol`, `ksp_atol`, `ksp_max_it`, `ksp_gmres_restart`
- preconditioner: `pc_type`, `pc_factor_mat_solver_type`
- SNES: `snes_type`, `snes_rtol`, `snes_atol`, `snes_max_it`
- nested options such as `fieldsplit_0_ksp_type` (use a prefix if needed)

### Option prefixes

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

When `petsc_prefix` is set, keys that are not already prefixed are prefixed
automatically, so this solver reads `-topopt_ksp_type`, `-topopt_pc_type`, etc.
Options in PETSc's global options database under the same prefix take precedence
over constructor defaults. `options_at` controls when options are applied:

- `:construction`: in the solver constructor;
- `:first_solve` (default): at the first setup/solve;
- `:each_solve`: on every solve.

`TopOptPETScExt` reserved keywords are `petsc_prefix`, `options_at`,
`nullspace_constant`, and `nullspace_vectors`. Specifying both a prefixed and an
unprefixed spelling of the same option fails fast rather than guessing.

### Nullspaces

For singular systems (for example pure Neumann heat conduction or floating
elasticity), remove the constant mode with:

```julia
solver = FEASolver(
    PETScExt.PETScSolver,
    problem;
    nullspace_constant=true,
)
```

Alternatively, pass one or more vectors spanning the nullspace with
`nullspace_vectors` (a matrix or a vector of vectors). The extension checks the
dimension, rejects linearly dependent or zero vectors, and orthonormalizes the
basis before attaching it to the PETSc matrix. Specifying both
`nullspace_constant=true` and `nullspace_vectors` throws an `ArgumentError`.

### Cached KSP/SNES state and cleanup

The serial PETSc backends cache their `KSP` or `SNES`, operator matrix or
`MatShell`, preconditioner, and nullspace on the TopOpt solver. Repeated solves
reuse these objects while the options and sparsity pattern are unchanged:
assembled matrices are updated in place with COO preallocation, while the
matrix-free operator updates its cached element data.

Inspect or release the cached state with:

```julia
PETScExt.petsc_ksp(solver)    # KSP for KSP/MatShell backends, or nothing
PETScExt.petsc_snes(solver)   # SNES for PETScSNESSolver, or nothing
PETScExt.destroy_petsc_state!(solver)  # release cached state
```

Cleanup is optional (a later solve recreates the state), but explicit cleanup is
recommended before discarding a solver. If options, nullspace settings, matrix
size, or sparsity pattern change, the cached state is rebuilt safely.

### Scalable preconditioners and direct solvers

All PETSc preconditioner and factorization keywords pass through unchanged.
For example, use algebraic multigrid on an assembled matrix:

```julia
gamg = FEASolver(
    PETScExt.PETScSolver,
    problem;
    xmin=0.01,
    ksp_type="cg",
    pc_type="gamg",
    ksp_rtol=1e-10,
)
```

The DMDA/DMPlex backends accept the same options through their `ksp_opts`
keyword. Other common choices are `pc_type="mg"` for structured geometric
multigrid, `pc_type="hypre"` (when PETSc was built with Hypre), and
`pc_type="lu"`/`"cholesky"` with `pc_factor_mat_solver_type` set to a package
available in your PETSc build. Query the compiled-in LU packages and inspect or
change a cached preconditioner with:

```julia
PETScExt.petsc_available_direct_solvers()      # e.g. ["petsc", "umfpack", "mumps", "superlu_dist"]
PETScExt.petsc_direct_solver_available("umfpack")
pc = PETScExt.petsc_pc(solver)                 # cached PC after the first solve
PETScExt.petsc_set_pc!(solver, :jacobi)        # reconfigure an existing state
```

### Field splits and block preconditioners

`petsc_field_split!` installs a PETSc `PCFieldSplit` on a cached solver. Index
sets are Julia one-based global DOF indices unless you pass `zero_based=true`.
The solver must solve once before configuring the split so the cached KSP
exists:

```julia
solver = FEASolver(
    PETScExt.PETScSolver,
    problem;
    xmin=0.01,
    ksp_type="cg",
    pc_type="jacobi",
    ksp_rtol=1e-10,
)
solver.vars .= 0.5
solver()                                       # creates the cached KSP/PC

n = length(solver.u)
x_dofs = collect(1:2:n)
y_dofs = collect(2:2:n)
split = PETScExt.petsc_field_split!(
    solver,
    [x_dofs, y_dofs];
    names=["x", "y"],
    split_type=:additive,                      # or :multiplicative, :symmetric_multiplicative, :schur
    sub_ksp_type=:preonly,
    sub_pc_type=:lu,
)
solver()                                       # subsequent solves use the split
```

The returned `PetscFieldSplitConfig` keeps the PETSc index sets alive; cached
solver state releases it automatically via `destroy_petsc_state!`. For a raw
PETSc `KSP`, call `PETSc.destroy!(config)` after destroying the KSP. Use fields
and Schur-complement options for coupled multiphysics, or direct sub-solvers
`sub_pc_type=:lu`/`:mumps` for small blocks.

## Serial PETSc solvers for existing TopOpt problems

### Assembled PETSc KSP: `PETScSolver`

`PETScSolver` implements TopOpt's `AbstractLinearSolver` interface by assembling
the current TopOpt stiffness/conductivity matrix into a PETSc matrix and solving
with PETSc KSP:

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
solver()                    # solves the current TopOpt FEA system
PETScExt.petsc_ksp(solver)  # inspect the PETSc KSP
PETScExt.destroy_petsc_state!(solver)
```

`PETScSolver` accepts sparse `SparseMatrixCSC` (or `Symmetric` of one) stiffness
matrices. It checks matrix/rhs dimensions and fails fast on a multi-rank
communicator.

### Matrix-free PETSc `MatShell`: `PETScMatrixFreeSolver`

`PETScMatrixFreeSolver` wraps TopOpt's cached matrix-free element operator in a
PETSc `MatShell` with a diagonal callback for Jacobi preconditioning. It follows
the same `FEASolver` API:

```julia
mf = FEASolver(
    PETScExt.PETScMatrixFreeSolver,
    problem;
    xmin=0.01,
    ksp_type="cg",
    pc_type="jacobi",
    ksp_rtol=1e-8,
)
mf.vars .= 0.5
mf()
```

The matrix-free path skips global stiffness assembly using the same TopOpt
matrix-free hooks as `CGMatrixFreeSolver`.

### PETSc SNES: `PETScSNESSolver`

`PETScSNESSolver` solves the current linear system as `K u = f` with PETSc SNES
and a residual callback `F(u) = K u` (Newton solves `F(u) = f`). It provides the
callback integration pattern needed for future nonlinear residues/Jacobians:

```julia
snes_solver = FEASolver(
    PETScExt.PETScSNESSolver,
    problem;
    xmin=0.01,
    snes_type="newtonls",
    snes_rtol=1e-10,
    ksp_type="cg",
    pc_type="jacobi",
    ksp_rtol=1e-10,
)
snes_solver.vars .= 0.5
snes_solver()
PETScExt.petsc_snes(snes_solver)
```

The SNES backend supports the same prefix, `options_at`, and nullspace options
as the KSP backends, validates the sparse matrix and dimensions, caches its
matrix/SNES/residual vector across design updates, and throws PETSc's
`ConvergenceError` when SNES fails to converge. This solver keeps the existing
TopOpt linear-system interface; use [`petsc_snes_solve`](@ref) below for general
nonlinear residual/Jacobian callbacks.

### Generic nonlinear SNES solves

`PETScSNESSolver` keeps TopOpt's linear `K u = f` interface, while
`petsc_snes_solve` is the direct adapter for nonlinear residuals. The residual
callback receives local owned vectors; pass either a sparse `jacobian(x)` with a
fixed sparsity pattern, a matrix-free `matvec!(y, v, x)`, or neither to use a
finite-difference matrix-free Jacobian built from the residual:

```julia
residual!(F, x) = (F .= x .^ 3 .+ x .- [2.0, -3.0])
jacobian(x) = sparse(Diagonal(3 .* x .^ 2 .+ 1.0))

serial_result = PETScExt.petsc_snes_solve(
    residual!, zeros(2); jacobian=jacobian
)
matrix_free_result = PETScExt.petsc_snes_solve(residual!, zeros(2))
custom_jvp_result = PETScExt.petsc_snes_solve(
    residual!,
    zeros(2);
    matvec! = (y, v, x) -> (y .= (3 .* x .^ 2 .+ 1.0) .* v),
)
```

The result contains local `x`, `objective_residual_norm`, `iterations`,
`converged_reason`, and `residual_evaluations`. Pass PETSc SNES/KSP options as
keyword arguments (`snes_type`, `snes_rtol`, `snes_atol`, `ksp_type`, `pc_type`,
`ksp_rtol`, plus type-specific PETSc options). Distributed runs use local
vectors and a collective residual callback. An explicit `jacobian(x)` returns a
sparse matrix with local rows and global columns (size `(length(x0), global_n)`
on each rank, with one-based global column indices); `matvec!` and the
finite-difference path remain available when a sparse tangent is inconvenient.

### Generic nonlinear transient TS solves

`petsc_ts_solve` is the transient analog of `petsc_snes_solve`: it integrates a
general implicit system `F(t, x, xdot) = 0` on local distributed vectors.
Supply `residual!(F, x, xdot, t)` plus either an explicit
`jacobian(x, xdot, t, shift)` (local rows and global columns, fixed sparsity),
a matrix-free `matvec!(y, v, x, xdot, t, shift)` (optionally with a
`diagonal(...)` callback), or neither for finite-difference matrix-free
Jacobians. TS adaptivity, monitors, and PETSc events are supported:

```julia
residual!(F, x, xdot, t) = (F .= xdot .+ x .^ 2)
jacobian(x, xdot, t, shift) = sparse(Diagonal(shift .+ 2 .* x))
ts_result = PETScExt.petsc_ts_solve(
    residual!, ones(4);
    final_time=0.5, dt=0.05, jacobian=jacobian, ts_type=:cn,
)
ts_result.solution
```

This callback interface covers application-defined nonlinear materials and
coupled multiphysics systems, while the specialized DMDA/DMPlex solvers above
provide ready-made TopOpt physics and adjoints.

## TAO optimization backend

`PETScExt.petsc_tao_minimize` exposes a serial bound-constrained optimization
proof of concept on PETSc's low-level TAO interface (`MPI.COMM_SELF`). Pass an
objective/gradient callback `fg(x, g)`: `x` is a Julia copy of the current
iterate, `g` must be filled with the gradient of the same length, and the
callback returns the finite scalar objective. A convenience form takes separate
`objective` and `gradient` functions.

```julia
PETScExt.petsc_tao_minimize(
    (x, g) -> begin
        g .= 2 .* (x .- 1)
        sum(abs2, x .- 1)
    end,
    [0.0, 0.0, 0.0];
    lower=[0.0, 0.0, 0.0],
    upper=[2.0, 2.0, 2.0],
    tao_type="blmvm",
    gatol=1e-8,
    grtol=1e-8,
    gttol=1e-8,
    max_iter=100,
)
```

Bounds may be scalars, vectors, or omitted for an unconstrained solve; the
default TAO algorithm is `"blmvm"` with bounds and `"lmvm"` without bounds.
The returned named tuple contains `x`, `minimum`, `gradient_norm`,
`constraint_norm`, `x_diff`, `iterations`, `reason`, and
`function_evaluations`. Invalid bounds, nonfinite iterates or gradients, empty
inputs, and callback errors fail fast.

TopOpt differentiable functions expose analytic gradients in `.grad`, so they
can be combined in a callback. For example, this minimizes compliance with a
quadratic volume penalty:

```julia
problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
comp = ComplianceFun(solver)
vol = VolumeFun(solver)
weight, target = 1.0e3, 0.5
fg = (x, g) -> begin
    c = comp(PseudoDensities(x))
    v = vol(PseudoDensities(x))
    g .= comp.grad
    if v > target
        g .+= 2 * weight * (v - target) .* vol.grad
    end
    return c + weight * max(0.0, v - target)^2
end
result = PETScExt.petsc_tao_minimize(
    fg, fill(0.5, length(solver.vars));
    lower=0.01, upper=1.0, tao_type="blmvm", max_iter=10,
)
```

The penalty is a smooth approximation, not an exact volume constraint. For exact
constraints, pass `constraints(x)`, `constraint_jacobian(x)`, and optionally
`constraint_lower`/`constraint_upper`. PETSc's default constrained TAO type is
`"almm"`, which expects inequality constraints in the `c(x) >= 0` form (the
default bounds when both are omitted); equal finite bounds select equality
constraints:

```julia
quadratic_fg(x, g) = (g .= 2 .* x; sum(abs2, x))
volume_constraint(x) = [sum(x) - 1.0]
volume_jacobian(x) = sparse(ones(1, 4))
equality_result = PETScExt.petsc_tao_minimize(
    quadratic_fg,
    fill(0.5, 4);
    constraints=volume_constraint,
    constraint_jacobian=volume_jacobian,
    constraint_lower=[0.0],
    constraint_upper=[0.0],
    tao_type="almm",
)
```

Distributed bound-constrained TAO works by passing `comm` and one local slice
`x0` per rank; the objective callback returns the global objective on every
rank and fills the local gradient:

```julia
comm = MPI.COMM_WORLD
distributed_fg = (x, g) -> begin
    g .= 2 .* (x .- 1.0)
    return MPI.Allreduce(sum(abs2, x .- 1.0), +, comm)
end
distributed_result = PETScExt.petsc_tao_minimize(
    distributed_fg, zeros(3); comm=comm, lower=0.0, upper=1.0, max_iter=50
)
```

Constraint callbacks return local constraint values and `constraint_jacobian`
returns local rows with global design columns, so distributed constrained TAO
works directly; the distributed TopOpt drivers also provide exact volume and
regional constraints. Optional `hessian(x)` and `hessian_vector!(y, v, x)`
callbacks supply second-order information to algorithms such as
`tao_type="ntr"`; on distributed communicators `hessian(x)` returns a sparse
matrix with local rows and global columns, while `hessian_vector!` supplies a
matrix-free distributed product. `monitor(x, objective, evaluations)` is called
after every objective evaluation. `catol`/`crtol` set constraint
tolerances. Exact equality bounds with `tao_type="almm"` are supported; use
`tao_type="bqnls"` or the penalty form for smooth two-sided inequality
constraints if a method does not support them.

## Distributed structured DMDA backend

`PETScDMDAProblem` implements 2D/3D Q1 structured-grid problems on a PETSc
`DMDA`. It supports linear elasticity (`D` displacement components per node) and
scalar heat conduction (one temperature component per node). Each rank owns a
block of cells, stores one local design density per owned cell, assembles a
distributed PETSc matrix, solves with KSP, and computes compliance and element
sensitivities through local kernels and MPI reductions.

### Existing cantilever convenience constructor

```julia
prob = PETScExt.PETScDMDAProblem(
    (8, 4), (1.0, 1.0), 1.0, 0.3;
    comm=MPI.COMM_WORLD,
)
```

With no `fixed`, `loads`, or `load_cases` keywords this constructs the standard
linear-elasticity cantilever: all displacement components are fixed on the left
face and a downward point force `force` (default `1.0`) is applied at the
right-face midpoint. `sizes` are element sizes, not domain extents.

### Custom elasticity and heat problems

Nodes are grid coordinates `NTuple{D,Int}` in `1:nels[d]+1`; components are
`1:D` for elasticity and `1` for heat. Provide fixed DOFs and point loads with
keyword arguments:

```julia
elastic = PETScExt.PETScDMDAProblem(
    (8, 4), (1.0, 1.0), 1.0, 0.3;
    fixed=(node, comp) -> node[1] == 1,
    loads=[((9, 2), 2, -1.0)],
    comm=MPI.COMM_WORLD,
)

heat = PETScExt.PETScDMDAHeatProblem(
    (8, 4), (1.0, 1.0), 1.0;
    fixed=(node, comp) -> node[2] == 1,        # cold bottom edge
    loads=[((5, 5), 1, 1.0)],                 # point heat source
    comm=MPI.COMM_WORLD,
)
```

`fixed` accepts:

- a predicate `(node, comp) -> Bool`;
- a collection of `(node, comp)` pairs;
- a dictionary mapping `(node, comp)` pairs to prescribed values. Structural
  problems require homogeneous values (zero); heat-transfer problems accept
  nonzero prescribed temperatures.

```julia
hot_cold = PETScExt.PETScDMDAHeatProblem(
    (8, 4), (1.0, 1.0), 1.0;
    fixed=merge(
        Dict(((1, y), 1) => 100.0 for y in 1:5),
        Dict(((9, y), 1) => 0.0 for y in 1:5),
    ),
    loads=[((5, 5), 1, 1.0)],
    comm=MPI.COMM_WORLD,
)
```

For nonzero heat Dirichlet values, `petsc_dmda_forward` evaluates the thermal
compliance `QᵀT` and the adjoint gradient; `petsc_dmda_optimize!` uses the same
objective and gradient.

Call `PETSc.destroy!(prob)` when finished with a DMDA problem to release its
PETSc DMDA objects. Cleanup is idempotent and must be called collectively on the
problem communicator.

`loads` accepts `(node, comp, value)` tuples, named tuples with `node`, `comp`,
and `value` fields, or a dictionary mapping `(node, comp)` pairs to values. A
load applied to a fixed DOF is rejected. Invalid node/component indices,
nonfinite values, non-Boolean fixed predicates, and structural nonzero fixed
values fail fast with descriptive errors.

### Forward solve and returned values

```julia
result = PETScExt.petsc_dmda_forward(
    heat;
    density=heat.density,
    penalty=1.0,
    xmin=1e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.compliance
result.compliance_by_case
result.gradient              # local owned-cell sensitivities
result.volume_fraction
result.load_weights
result.solution              # local owned-node solution for the first load case
result.solutions             # one local owned-node solution per load case
```

`petsc_dmda_cantilever(nels, sizes, E, nu; density, penalty, xmin, force,
comm, petsclib, ksp_opts)` is a one-shot convenience wrapper around the
cantilever constructor; it destroys its temporary problem before returning the
same result fields.

### Multiple load cases

Pass `load_cases` instead of `loads` to define several load vectors:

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
result.compliance              # weighted compliance
result.compliance_by_case      # per-case compliance
```

A single load case uses weight one by default; multiple load cases use uniform
average weights by default. Explicit weights must match the number of cases, be
finite and nonnegative, and contain at least one positive weight. Supplying both
`loads` and `load_cases` fails fast.

### Distributed Helmholtz/cell-graph filter

`PETScDMDAFilter` solves the cell-based Helmholtz filter

```math
(1 - r_{\min}^2 \nabla^2) \tilde\rho = \rho
```

on the cell DMDA with natural Neumann boundary conditions. `r_min` is a physical
length in the coordinate units of the problem (for example, with element sizes
`1.0`, `rmin=0.5` is half an element). The discrete neighbor coefficient is
`(rmin / element_size)^2`. The operator is symmetric positive definite, so the
same application also provides the transpose filter used for sensitivities.

```julia
filter = PETScExt.PETScDMDAFilter(prob; rmin=0.5)
filtered_design = similar(prob.density)
PETScExt.apply!(filtered_design, filter, prob.density)
PETSc.destroy!(filter)
```

### Distributed OC optimizer

`petsc_dmda_optimize!` is a compact optimality-criteria proof of concept for
compliance or thermal-compliance minimization with a global volume constraint,
optional load weighting, optional filtering, and optional disjoint regional
volume constraints:

```julia
result = PETScExt.petsc_dmda_optimize!(
    multi;
    volume_fraction=0.5,
    load_weights=[0.7, 0.3],
    constraints=[
        (mask=cell -> cell[1] <= 4, volume_fraction=0.35),
    ],
    filter_rmin=0.5,
    max_iter=10,
    penalty=3.0,
    xmin=1e-3,
    move_limit=0.2,
    tol=1e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
    filter_ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10),
)
```

Returned fields are `compliance` (weighted), `case_compliances`,
`load_weights`, `volume_fraction`, `region_volume_fractions`, `iterations`,
`history`, `density` (local owned cells), and `local_density` (alias of the
problem's local density vector).

#### Regional constraints

Each entry in `constraints` is a `(mask, volume_fraction)` tuple or a named tuple
with `mask` and `volume_fraction` fields. A mask is a predicate taking a cell
`CartesianIndex{D}` or a collection of cell indices. Region masks must be
disjoint; their fractions are relative to the number of cells in the region.
The global volume constraint remains active. The optimizer starts from the
uniform global volume fraction; regional constraints are enforced on the first
design update. Overlapping, empty, non-Boolean, or move-limit-infeasible
constraints fail fast. With regional constraints, the initial history value may
correspond to an infeasible uniform design; compare later iterations or a
feasible baseline when judging progress.

Pass either `filter_rmin` (the optimizer creates and owns the filter) or an
existing `filter` object, never both. With a filter, design variables and the
volume constraint remain unfiltered while compliance evaluation and its
sensitivity chain rule use the filtered design.

DMDA limitations: structured rectangular Q1 grids only, homogeneous structural
fixed DOFs (nonzero heat-transfer temperatures are supported), point loads only
(no surface tractions or body forces), and an OC proof-of-concept optimizer
rather than a general multi-constraint or multi-material optimizer.

### Transient heat conduction with TS

`PETScExt.petsc_dmda_transient_heat` solves a transient heat-conduction
problem on `PETScDMDAHeatProblem` with PETSc's `TS` time integrator. The
spatial residual is

```math
M(ρ)\,\dot T + K(ρ) T = f,
```

where conductivity and consistent heat capacity use the same SIMP
interpolation `xmin + (1 - xmin) ρ^p` and `capacity` scales the mass matrix.
Only implicit `ts_type=:beuler` (default) and `:cn` (Crank-Nicolson) are
accepted. `final_time` must be an integer multiple of `dt`; prescribed
temperatures are held constant in time, and loads come from
`prob.load_cases[load_case]`.

```julia
heat = PETScExt.PETScDMDAHeatProblem(
    (4, 2), (1.0, 1.0), 1.0;
    fixed=(node, comp) -> node[1] == 1 || node[1] == 5,
    comm=MPI.COMM_WORLD,
)
fill!(heat.density, 1.0)
result = PETScExt.petsc_dmda_transient_heat(
    heat;
    final_time=1.0,
    dt=0.1,
    initial_temperature=1.0,
    capacity=1.0,
    penalty=1.0,
    xmin=1e-3,
    ts_type=:beuler,
)
result.solution          # local owned-node temperatures
result.final_time
result.steps
result.snes_iterations
result.ksp_iterations
result.converged_reason
```

The returned `solution` uses the same local owned-node layout as forward
results and can be passed to `save_mesh` to write the temperature field.
DMDA and DMPlex provide transient heat and structural elastodynamics solvers;
adaptive stepping, time-dependent Dirichlet values, restart, and discrete
adjoint gradients are described below.

### Adaptive time stepping, monitors, time-dependent BCs, restart and adjoint sensitivities

`petsc_dmda_transient_heat` also accepts PETSc `TSAdapt` controls and callbacks:

- `adapt_type=:basic` (or another PETSc adapt type) with optional `rtol`,
  `atol`, `dt_min`, `dt_max`, and `max_steps` varies the time step; `dt` is the
  initial step.
- `monitor(step, time, local_solution)` is called before the first step and
  after every accepted step.
- `prescribed_function(node, comp, t)` evaluates time-dependent Dirichlet
  temperatures on fixed nodes; supply `prescribed_derivative(node, comp, t)` for
  the consistent mass term, or let the solver use a centered finite difference.
- `initial_solution` (local owned nodal vector) and `start_time` restart a run
  from a checkpoint or trajectory snapshot.
- Add `final_time` as an absolute final time when `start_time > 0`.

```julia
seen = Tuple{Int,Float64}[]
adaptive = PETScExt.petsc_dmda_transient_heat(
    heat_problem;
    final_time=0.5,
    dt=0.1,
    initial_temperature=1.0,
    density=heat_problem.density,
    adapt_type=:basic,
    rtol=1e-6,
    atol=1e-8,
    dt_min=1e-3,
    dt_max=0.2,
    monitor=(step, t, u) -> push!(seen, (step, t)),
)
```

For topology optimization, `petsc_dmda_transient_heat_adjoint` computes a
backward-Euler discrete adjoint gradient for a terminal linear functional
`J = q^T T_N`. Pass `terminal_gradient` as a local owned nodal vector or a
function `solution -> q`:

```julia
grad_result = PETScExt.petsc_dmda_transient_heat_adjoint(
    heat_problem;
    final_time=1.0,
    dt=0.1,
    initial_temperature=1.0,
    terminal_gradient=(solution -> ones(length(solution))),
    density=heat_problem.density,
    ksp_opts=(ksp_type="preonly", pc_type="lu"),
)
grad_result.objective
grad_result.gradient   # local owned cell dJ/drho entries
```

The adjoint path currently uses backward Euler with static Dirichlet values.
Use the forward `TS` solver for Crank-Nicolson or time-dependent BCs and a
different adjoint discretization for those cases.

## Distributed unstructured DMPlex backend

`PETScDMPlexProblem` adapts an existing continuum TopOpt problem on a linear Q1
Ferrite grid into a distributed PETSc `DMPlex`:

```julia
problem = PointLoadCantilever((20, 10), (1.0, 1.0), 1.0, 0.3, 1.0)
dprob = PETScExt.PETScDMPlexProblem(problem; comm=MPI.COMM_WORLD)
result = PETScExt.petsc_dmplex_forward(
    dprob;
    penalty=3.0,
    xmin=1e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.compliance              # weighted compliance
result.compliance_by_case      # one compliance per load case
result.gradient                # local owned-cell sensitivities
result.volume_fraction
result.load_weights
result.solution                # local owned-node solution for the first load case
result.solutions               # one local owned-node solution per load case
PETSc.destroy!(dprob)
```

Cells and coordinates are read from the Ferrite grid on rank 0, distributed by
PETSc's DMPlex partitioning, and paired with a vertex-based `PetscSection`
carrying displacement or temperature DOFs. Cell and vertex numberings map
DMPlex cells back to original Ferrite elements and design variables. Each rank
owns a block of cells and a local density vector; `dprob.local_cell_ids[k]`
gives the original 1-based TopOpt cell ID for `dprob.density[k]` and
`result.gradient[k]`.

The adapter works for `HeatConductionProblem` and other continuum
`StiffnessTopOptProblem`/`HeatTransferTopOptProblem` problems with linear Q1
cells. Explicit TopOpt loads (concentrated loads, boundary heat flux, and
element body forces) are distributed to the PETSc right-hand side, and fixed
DOFs are eliminated with distributed diagonal entries. Homogeneous Dirichlet
BCs are supported for structural and heat problems; nonzero Dirichlet values are
supported for heat-transfer problems. Structural inhomogeneous Dirichlet BCs
fail fast because the closed-form structural compliance gradient assumes
homogeneous prescribed displacements. Use `PETSc.destroy!(dprob)` to release
the PETSc DMPlex and section.

For structural multi-load problems, pass a TopOpt `MultiLoad` wrapper whose
`F` matrix has one column per load case:

```julia
base = PointLoadCantilever((20, 10), (1.0, 1.0), 1.0, 0.3, 1.0)
ndofs = TopOpt.TopOptProblems.ndofs(base.ch.dh)
node, force = first(TopOpt.TopOptProblems.getcloaddict(base))
dofs = base.metadata.node_dofs[:, node]
F = zeros(ndofs, 2)
F[dofs, 1] .= force
F[dofs[1], 2] = 1.0
problem = MultiLoad(base, F)

dprob = PETScExt.PETScDMPlexProblem(problem; comm=MPI.COMM_WORLD)
result = PETScExt.petsc_dmplex_forward(
    dprob;
    load_weights=[0.7, 0.3],
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.compliance              # weighted sum of case compliances
result.compliance_by_case      # per-case compliance
result.load_weights
```

A single-load DMPlex problem has one load case with weight one. Multiple load
cases use uniform average weights by default; explicit weights must match the
number of cases, be finite and nonnegative, and contain at least one positive
weight. The `MultiLoad.F` matrix must have one row per serial DOF, at least one
column, and only finite values; invalid shapes or values fail fast when the
DMPlex problem is constructed.

For heat-transfer multi-load problems, or to supply global right-hand-side
columns directly for any DMPlex problem, pass the `load_matrix` keyword to
`PETScDMPlexProblem`. Each column is a global serial right-hand-side vector;
when `load_matrix` is supplied it replaces the problem's assembled loads, while
the prescribed Dirichlet values are still enforced on each case:

```julia
heat_a = HeatConductionProblem(
    (8, 4), (1.0, 1.0), 1.0;
    Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0),
)
heat_b = HeatConductionProblem(
    (8, 4), (1.0, 1.0), 1.0;
    Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 2.0),
)
Q1 = TopOpt.TopOptProblems.ElementFEAInfo(heat_a).fixedload
Q2 = TopOpt.TopOptProblems.ElementFEAInfo(heat_b).fixedload
F = hcat(Q1, Q2)
dprob = PETScExt.PETScDMPlexProblem(heat_a; comm=MPI.COMM_WORLD, load_matrix=F)
result = PETScExt.petsc_dmplex_forward(
    dprob;
    load_weights=[0.7, 0.3],
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.compliance_by_case
```

Supplying both `MultiLoad.F` and `load_matrix` fails fast. Invalid dimensions,
empty column sets, or nonfinite entries in `load_matrix` fail fast as well.

### Nonzero Dirichlet BCs for heat transfer

`PETScDMPlexProblem` accepts inhomogeneous Dirichlet temperatures on heat
problems. For example, this creates a heat problem with a hot left edge and a
cold right edge:

```julia
heat = HeatConductionProblem(
    (20, 10), (1.0, 1.0), 1.0;
    Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0),
)
dprob = PETScExt.PETScDMPlexProblem(heat; comm=MPI.COMM_WORLD)
result = PETScExt.petsc_dmplex_forward(
    dprob;
    penalty=3.0,
    xmin=1e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
```

For inhomogeneous heat problems, the objective is the thermal compliance
`QᵀT` (not `TᵀKT`, which would include the prescribed-temperature energy), and
the gradient uses the adjoint solve `K_cond λ = -Q_cond` before forming
`dJ/dρ_e = (dρ_e/dx) λ_eᵀ K_e T_e`. The DMPlex forward solve and optimizer use
this adjoint path automatically when nonzero Dirichlet values are present.

Current DMPlex limits: 2D/3D linear Q1 cells only, affine constraints fail
fast, structural inhomogeneous Dirichlet values fail fast, serial TopOpt
element setup is duplicated on each rank, and the element/vertex mapping
assumes single-field TopOpt problems.

### Labels, adaptivity, refinement, and repartitioning

DMPlex labels and DM operations are exposed on distributed problems and raw
PETSc DM handles:

```julia
labels = PETScExt.petsc_dm_labels(dprob)       # e.g. ["celltype", "depth"]
cells = PETScExt.petsc_dm_label_stratum(dprob, "depth", 0)  # local cell points
PETScExt.petsc_dm_set_label!(dprob, "regions", cells[1], 7)
PETScExt.petsc_dm_label_value(dprob, "regions", cells[1])  # 7

refined_dm = PETScExt.petsc_dm_refine(dprob)   # new owned DM; destroy it yourself
repartitioned_dm = PETScExt.petsc_dmplex_repartition(dprob; overlap=0)
```

For `DMPlex` meshes, `petsc_dm_adapt_label(prob_or_dm, label_name; points,
values)` runs PETSc `DMAdaptLabel` with `DM_ADAPT_REFINE`/`DM_ADAPT_COARSEN`
values. Adaptation and refinement return a new PETSc DM; they do not rebuild
TopOpt's Ferrite problem metadata or migrate design densities automatically.
Call `PETSc.destroy!` on returned DMs. This is the low-level integration point
for adaptive mesh workflows; a full TopOpt problem rebuild/repartitioning
design-density migration remains application code.

### DMPlex cell-graph filter

`PETScDMPlexFilter` builds a distributed cell-graph Helmholtz filter from
Ferrite facet adjacency and cell-center distances:

```julia
filter = PETScExt.PETScDMPlexFilter(dprob; rmin=0.5)
filtered_design = similar(dprob.density)
PETScExt.apply!(filtered_design, filter, dprob.density)
PETSc.destroy!(filter)
```

It solves `(I + r_min² L)ρ̃ = ρ`, where `L` is the weighted facet-neighbor graph
Laplacian with weights `(r_min / dist)^2` between cell centers (`r_min` is a
physical length in mesh coordinate units). The operator lives on a cloned DMPlex
cell section, is symmetric positive definite, and the same application provides
the transpose filter for sensitivities. The filter is a cell-graph
approximation rather than a finite-element Helmholtz solve, and the serial
Ferrite topology is currently built on each rank.

### DMPlex OC optimizer

```julia
result = PETScExt.petsc_dmplex_optimize!(
    dprob;
    volume_fraction=0.5,
    max_iter=10,
    penalty=3.0,
    xmin=1e-3,
    filter_rmin=0.5,
    load_weights=[0.7, 0.3],
    constraints=[
        (mask=cellid -> cellid <= 100, volume_fraction=0.4),
    ],
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.compliance
result.case_compliances
result.load_weights
result.history
result.volume_fraction
result.region_volume_fractions
result.iterations
result.density
```

`petsc_dmplex_optimize!` is a distributed optimality-criteria proof of concept
for compliance or thermal compliance with a global volume constraint, optional
load weighting for structural `MultiLoad` problems, optional filtering
(`filter_rmin` or an existing `filter`), and optional disjoint regional volume
constraints. It returns the same optimizer-style fields as
`petsc_dmda_optimize!`.

#### DMPlex regional constraints

Each entry in `constraints` is a `(mask, volume_fraction)` tuple or a named
tuple with `mask` and `volume_fraction` fields. Because DMPlex cells are
unstructured, a mask is either a predicate on the original one-based Ferrite
cell id (`cellid -> Bool`) or a collection of integer cell ids. Region masks
must be disjoint, nonempty, and return Booleans; their volume fractions are
relative to the number of cells they select. The global volume constraint
remains active. As on DMDA, regional constraints are enforced on the first
design update and infeasible move limits fail fast.

The DMPlex optimizer creates its PETSc matrix, KSP, right-hand side vectors,
global/local solution vectors, optional adjoint buffers, and optional filter
once and reuses them across iterations, updating matrix and vector values in
place. DMPlex multi-load support covers structural `MultiLoad` problems and
generic `load_matrix` columns for heat-transfer or structural problems.

## Running with MPI

Distributed DMDA/DMPlex backends use `MPI.COMM_WORLD` by default and require all
ranks to execute the same constructor, solve, and cleanup collectives. Launch a
script with PETSc's MPI wrapper, for example:

```julia
using PETSc
cmd = `$(PETSc.MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=. script.jl`
run(cmd)
```

or from a shell with your MPI launcher. Constructors and solvers must receive
the same communicator on every rank. `PETScDMDAProblem`, `PETScDMDAFilter`, and
`PETScDMPlexProblem`/`PETScDMPlexFilter` own collective PETSc objects: call
`PETSc.destroy!` on problems and filters on every rank. `petsc_dmda_optimize!`
and `petsc_dmplex_optimize!` use `Allreduce` for volume, objectives, and dual
updates.

The serial `FEASolver` PETSc backends (`PETScSolver`, `PETScMatrixFreeSolver`,
`PETScSNESSolver`) are deliberately single-rank and throw an `ArgumentError`
when launched on more than one MPI rank; use the distributed problem types for
multi-rank runs.

## Distributed VTK export

`save_mesh` has methods for both distributed problem types. They gather the
locally owned density values into original cell order and write a VTK
unstructured grid on rank 0; cells with density below `0.5` are omitted, and
the kept densities are stored as cell data named `density`.

```julia
save_mesh("dmda_design", dmda_prob)
save_mesh("dmda_design", dmda_prob, dmda_result)       # result.density or a local vector
save_mesh("dmplex_design", dprob, dplex_result.density)
```

Forward results contain local owned-node `solution`/`solutions` vectors. Passing
a forward result to `save_mesh` automatically includes its first load-case
solution as VTK point data (`temperature` for heat, `displacement` for
elasticity). You can also pass a local nodal vector explicitly with `field` and
override the point-data name with `field_name`:

```julia
save_mesh("dmda_design", dmda_prob, dmda_forward)      # density + displacement
save_mesh("heat_design", heat_dprob, heat_forward)     # density + temperature
save_mesh(
    "custom_field",
    dprob,
    forward_result;
    field=forward_result.solutions[2],
    field_name="temperature_case2",
)
```

The input density and field vectors are always local to each rank (defaults are
the problem's current local density and the forward result's first solution).
`save_mesh` is collective on the problem communicator; it returns the written
file path list on rank 0 and an empty `String[]` on other ranks. Structural
displacements are written as 3-component point vectors (a zero z component for
2D).

## Distributed HDF5 checkpointing

`PETScExt.petsc_save_checkpoint` and `PETScExt.petsc_load_checkpoint` write and read
distributed PETSc HDF5 files collectively on the problem communicator. Density is stored as
dataset `density`; an optional local nodal field from a forward result (or
supplied with `field`) is stored under `temperature` or `displacement` by
default, or under a custom `field_name`.

```julia
PETScExt.petsc_save_checkpoint("state.h5", dmda_prob, dmda_forward)
loaded = PETScExt.petsc_load_checkpoint("state.h5", dmda_prob; field_name="displacement")
loaded.density ≈ dmda_prob.density
loaded.field ≈ dmda_forward.solution
loaded.field_name

PETScExt.petsc_save_checkpoint("density.h5", dprob, dprob.density)
density_only = PETScExt.petsc_load_checkpoint("density.h5", dprob)  # field === nothing
```

The checkpoint stores each rank's local vector layout, so loading assumes the
same communicator size and partitioning that were used when writing the file.
`PETScExt.petsc_load_checkpoint` returns `(density, field, field_name)` with a local
density vector, `field === nothing` when no `field_name` is requested, and the
loaded field name otherwise. Saving a forward result with a custom field name
works the same way:

```julia
PETScExt.petsc_save_checkpoint(
    "custom.h5", dprob, forward_result; field=forward_result.solutions[2],
    field_name="temperature_case2",
)
```

Calling checkpoint functions on a destroyed problem fails fast. Missing files,
empty or reserved `field_name` values (`"density"`), and local field-length
mismatches also fail fast.

## Star-forest constraints: `PetscSF` and tied DOFs

`PETSc.PetscSF` star forests communicate arbitrary root/leaf index maps across
ranks, which is the building block for periodic boundary conditions, tied DOFs,
and multi-point constraints. The wrapper keeps the PETSc handle alive until
`PETSc.destroy!`:

```julia
sf = PETScExt.petsc_sf_graph(
    collect(0:1),                 # local root indices 0..1 on this rank
    zeros(Int, 2),                # leaves are on rank 0
    [1, 0];                       # leaf 0 -> root 1, leaf 1 -> root 0
)
roots = [10.0, 20.0]
leaves = [0.0, 0.0]
PETScExt.petsc_sf_bcast!(leaves, sf, roots)   # leaves == [20.0, 10.0]
summed = [1.0, 2.0]
PETScExt.petsc_sf_reduce!(summed, sf, [3.0, 4.0]; op=:sum)
PETSc.destroy!(sf)
```

On multiple ranks pass `comm`; each rank supplies only its local roots and
leaves. For small serial systems, `petsc_tie_constraints(K, f;
master_to_slaves=Dict(master => slaves))` eliminates tied/periodic DOFs by
forming `P' K P` and `P' f` and returns `(K_reduced, f_reduced, old_to_new)`.
Both helpers fail fast on invalid indices, unknown operations, or destroyed
handles.

## Named HDF5 fields, trajectories, and logging

`petsc_save_checkpoint`/`petsc_load_checkpoint` store the density and one nodal
field. For arbitrary named distributed vectors use:

```julia
PETScExt.petsc_save_fields_hdf5(
    "fields.h5", dprob; fields=(; density=dprob.density, temperature=forward.solution)
)
loaded_fields = PETScExt.petsc_load_fields_hdf5(
    "fields.h5",
    dprob,
    ("density", "temperature");
    local_sizes=(density=length(dprob.density), temperature=length(forward.solution)),
)
named_tuple = loaded_fields  # .density, .temperature local vectors
```

To save a time history, pass a vector of local nodal snapshots:

```julia
PETScExt.petsc_save_trajectory(
    "trajectory.h5",
    dmda_heat_problem,
    solutions;
    times=times,
    field_name="temperature",
)
trajectory = PETScExt.petsc_load_trajectory(
    "trajectory.h5", dmda_heat_problem; field_name="temperature"
)
trajectory.times
trajectory.solutions
trajectory.steps
```

Snapshots use the same nodal layout and partitioning assumptions as
`petsc_save_checkpoint`; filenames must be identical on all ranks.

For performance diagnostics and convergence monitoring:

- `petsc_log_stage(f, "assembly")` runs `f()` inside a named PETSc logging
  stage; nest stages around assembly, solve, filtering, and optimization.
- `petsc_log_view("petsc.log")` writes the PETSc performance log as ASCII.
- `monitor` callbacks on `petsc_dmda_transient_heat` and `petsc_tao_minimize`
  expose time-step/objective histories to Julia.

```julia
result = PETScExt.petsc_log_stage("solve") do
    solver()
end
PETScExt.petsc_log_view("petsc_log.txt")
```

## Advanced physics and optimization

### Distributed exact-constraint TAO for DMDA/DMPlex

`petsc_tao_dmda_optimize!` and `petsc_tao_dmplex_optimize!` minimize the same
compliance/thermal-compliance objective as the OC drivers, but use PETSc TAO
(`almm` by default) with exact global and regional volume constraints and a
distributed local-row constraint Jacobian:

```julia
result = PETScExt.petsc_tao_dmda_optimize!(
    dmda_prob;
    volume_fraction=0.5,
    constraints=[(mask=cell -> cell[1] <= 2, volume_fraction=0.4)],
    max_iter=20,
    penalty=3.0,
    xmin=0.01,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
)
result.compliance
result.volume_fraction
result.region_volume_fractions
result.history
result.density
```

The DMPlex method uses original one-based Ferrite cell ids in regional masks.
Both return `compliance`, `volume_fraction`, `region_volume_fractions`,
`iterations`, `converged_reason`, `constraint_norm`, `gradient_norm`,
`function_evaluations`, `history`, `density`, and `local_density`, and update
`prob.density` with the final local design.

General `petsc_tao_minimize` constraint callbacks now work on distributed
communicators: `constraints(x)` returns local constraint values, and
`constraint_jacobian(x)` returns a sparse matrix with local rows and **global**
design columns (one-based indices into the distributed PETSc design vector).
Scalar constraint bounds apply to every local constraint row.

### Nonlinear transient heat and structural transient elasticity

`petsc_dmda_transient_heat_nonlinear` replaces constant conductivity with a
temperature-dependent factor `conductivity(Tbar)` evaluated at each cell-average
temperature. `conductivity_derivative` supplies the analytic derivative
(otherwise centered finite difference). The residual and consistent tangent are
reassembled per cell every Newton iteration; backward Euler and Crank-Nicolson
are supported.

```julia
nonlinear = PETScExt.petsc_dmda_transient_heat_nonlinear(
    heat_problem;
    final_time=0.2,
    dt=0.1,
    conductivity=T -> 1.0 + 0.1 * T,
    conductivity_derivative=T -> 0.1,
    initial_temperature=1.0,
)
```

`petsc_dmda_transient_elasticity` integrates linear structural dynamics in
first-order state-space form `[u; v]` with consistent Q1 mass, elasticity
stiffness, and Rayleigh damping `C = damping_mass*M + damping_stiffness*K`:

```julia
struct_result = PETScExt.petsc_dmda_transient_elasticity(
    structural_problem;
    final_time=0.2,
    dt=0.1,
    density_mass=1.0,
    damping_stiffness=0.01,
    ts_type=:cn,
)
struct_result.displacement
struct_result.velocity
```

The DMPlex structural equivalent integrates the same state-space formulation on
a distributed DMPlex mesh and provides native `TSAdjoint` sensitivities:

```julia
dmplex_struct = PETScExt.PETScDMPlexProblem(structural_problem; comm=MPI.COMM_WORLD)
fill!(dmplex_struct.density, 1.0)
transient = PETScExt.petsc_dmplex_transient_elasticity(
    dmplex_struct;
    final_time=0.2, dt=0.1, density_mass=1.0, damping_stiffness=0.01, ts_type=:cn,
)
q = collect(1.0:length(transient.state))
adjoint = PETScExt.petsc_dmplex_transient_elasticity_adjoint_ts(
    dmplex_struct; final_time=0.2, dt=0.1, terminal_gradient=q,
    density_mass=1.0, damping_stiffness=0.01,
)
adjoint.gradient
```

The transient heat adjoint accepts `ts_type=:cn` (static Dirichlet values) and
time-dependent Dirichlet values for `ts_type=:beuler` via
`prescribed_function`/`prescribed_derivative`.

### Monolithic thermoelasticity and field splits

`PETScDMDAThermoElasticProblem` builds a coupled Q1 thermoelastic DMDA problem
with `D` displacement components and one temperature component per node:

```julia
coupled = PETScExt.PETScDMDAThermoElasticProblem(
    (6, 4), (1.0, 1.0), 1.0, 0.3, 1.0;
    alpha=1e-3, Tref=0.0,
    fixed_u=(node, comp) -> node[1] == 1,
    fixed_T=fixed_T_dict,
    loads=[((7, 3), 2, -1.0)],
    heat_loads=[((3, 3), 1, 2.0)],
)
res = PETScExt.petsc_dmda_thermoelastic_forward(
    coupled; density=coupled.density, penalty=3.0, field_split=true
)
res.displacement, res.temperature, res.solution
```

`field_split=true` installs a multiplicative `PCFieldSplit` on temperature and
displacement blocks. With `alpha=0`, the monolithic solution matches separate
DMDA elasticity and heat solves.

The DMPlex monolithic counterpart uses the same SIMP-scaled mixed system on an
unstructured mesh:

```julia
dmplex_thermo = PETScExt.PETScDMPlexThermoElasticProblem(
    structural_problem;
    k=1.0, alpha=0.01, Tref=0.0,
    fixed_T=Dict(1 => 0.0, 5 => 10.0),
    heat_loads=Dict(8 => 1.0),
    comm=MPI.COMM_WORLD,
)
fill!(dmplex_thermo.density, 0.5)
dmplex_thermo_forward = PETScExt.petsc_dmplex_thermoelastic_forward(
    dmplex_thermo; penalty=3.0, field_split=true,
)
dmplex_thermo_sens = PETScExt.petsc_dmplex_thermoelastic_sensitivity(
    dmplex_thermo; penalty=3.0, objective=:total,
)
dmplex_thermo_sens.objective
dmplex_thermo_sens.gradient
```

Mechanical, thermal, total, coupled, and custom objectives (`objective_vector` in
local mixed `[u; T]` layout) are supported with adjoint sensitivities.

### DMPlex density/field migration and device capabilities

`petsc_dmplex_transfer_density`, `petsc_dmplex_transfer_field`, and
`petsc_dmplex_transfer_fields` migrate local densities and nodal fields between
`PETScDMPlexProblem` wrappers. Identical cell/node ids are copied exactly;
`method=:nearest` transfers to nearest old cell centroids/node coordinates for
refined meshes. Build the target TopOpt problem and DMPlex wrapper on the new
mesh first.

`petsc_device_type(::Type{T}=Float64)` and `petsc_device_info(...)` report the
current PETSc device (`:host`, `:cuda`, `:hip`, `:sycl`) as a lightweight hook
for selecting device-aware `vec_type`/`mat_type` options in PETSc-enabled
environments.

### Distributed loads, stress recovery, and field transfer

`PETScDMDAProblem` and `PETScDMDAHeatProblem` accept `body_force` and
`tractions`:

```julia
loaded = PETScExt.PETScDMDAProblem(
    (20, 8), (1.0, 1.0), 1.0, 0.3;
    fixed=(node, comp) -> node[1] == 1,
    tractions=[(face=:right, value=(0.0, -1.0)), (face=:top, pressure=0.2)],
    body_force=x -> (0.0, -0.1),
)
```

Structural body forces scale with the SIMP stiffness factor; tractions and
thermal sources do not. Structural traction values are vectors, and `pressure`
applies `-p * normal`. Heat problems accept scalar volumetric `body_force` and
scalar boundary `tractions` (heat flux). `PETScDMPlexProblem` accepts the same
keywords using Ferrite faceset names (for example `"right"` or `"boundary"`)
or a face predicate.

`petsc_dmda_stress` and `petsc_dmplex_stress` recover local owned-cell average
Cauchy stress, Voigt stress, von Mises stress, and cell centroids:

```julia
stress = PETScExt.petsc_dmda_stress(prob; penalty=3.0)
stress.von_mises
stress.stress[1]
```

`petsc_dmda_transfer_density`, `petsc_dmda_transfer_field`, and
`petsc_dmda_transfer_fields` migrate local densities and nodal fields between
DMDA grids by exact structured cell/node coordinates or nearest physical
coordinates. For DMPlex, `petsc_dmplex_adapt_transfer` maps local density and
nodal fields onto a raw adapted/refined/repartitioned DM, and
`petsc_dmplex_rebuild_problem` builds a new `PETScDMPlexProblem` and transfers
from an existing wrapper.

### Solver presets, PETSc options, and prefixes

`petsc_solver_preset(:cg_mg)` (or `:cg_jacobi`, `:cg_gamg`, `:gmres_ilu`,
`:gmres_asm`, `:gmres_bjacobi`, `:preonly_lu`, ...) returns a `NamedTuple` for
any `ksp_opts` keyword. `petsc_set_solver_preset!(solver, :cg_gamg)` reconfigures
a cached TopOpt solver state. Global PETSc options can be managed with
`petsc_set_option!`, `petsc_clear_option!`, and `petsc_load_options_file`;
`petsc_options_prefix!` sets a prefix on a solver/problem/raw PETSc object, and
`petsc_apply_options!` calls `SetFromOptions` on a cached solver or raw PETSc
object.

### Nonlinear elasticity with SNES and adjoint gradients

`petsc_dmda_nonlinear_elasticity` solves distributed 2D/3D Q1 St. Venant-Kirchhoff
elasticity with PETSc SNES and returns the local owned-cell compliance gradient
computed with the consistent tangent adjoint:

```julia
nl = PETScExt.petsc_dmda_nonlinear_elasticity(
    structural_problem;
    density=structural_problem.density,
    penalty=3.0,
    snes_rtol=1e-9,
)
nl.compliance
nl.gradient
```

DMPlex uses the same distributed SNES/adjoint formulation with per-cell Q1
shape gradients:

```julia
dmplex_nl_prob = PETScExt.PETScDMPlexProblem(structural_problem; comm=MPI.COMM_WORLD)
fill!(dmplex_nl_prob.density, 0.5)
dmplex_nl = PETScExt.petsc_dmplex_nonlinear_elasticity(
    dmplex_nl_prob; density=dmplex_nl_prob.density, penalty=3.0, snes_rtol=1e-9,
)
dmplex_nl.compliance
dmplex_nl.gradient
```

`PETScNonlinearComplianceFun` wraps either DMDA or DMPlex finite-strain
compliance as a TopOpt/Nonconvex objective with a `ChainRulesCore.rrule`.

### Native PETSc `TSAdjoint` sensitivities

`petsc_dmda_transient_heat_adjoint_ts` computes the same terminal functional
sensitivity as `petsc_dmda_transient_heat_adjoint` using PETSc's native
`TSAdjoint` interface for backward Euler and Crank-Nicolson with static or
time-dependent Dirichlet values. The manual adjoint also supports backward Euler
with time-dependent prescribed functions and Crank-Nicolson with static values.

### Multi-material optimization and exact volume callbacks

`petsc_tao_dmda_multimaterial_optimize!` distributes `nmats - 1` stick-breaking
logistic variables per local owned cell, maps material fractions to per-cell
stiffness, and enforces exact mass constraints with TAO:

```julia
multi = PETScExt.petsc_tao_dmda_multimaterial_optimize!(
    structural_problem;
    Es=[1e-3, 1.0, 2.0],
    densities=[0.0, 0.6, 1.0],
    volume_fraction=0.4,
)
multi.material_fractions
multi.physical_density
```

The DMPlex variant `petsc_tao_dmplex_multimaterial_optimize!` accepts the same
keywords and uses the distributed DMPlex cell-graph filter when `filter_rmin` is
set. `petsc_tao_volume_constraints(prob; volume_fraction=0.5, constraints=())`
returns reusable `constraints`, `constraint_jacobian`, and bounds suitable for
`petsc_tao_minimize`.

### Stress constraints, thermomechanics, and DMPlex transients

`petsc_dmda_stress_constraint` and `petsc_dmplex_stress_constraint` (or the
generic `petsc_stress_constraint`) evaluate a global p-norm or
Kreisselmeier-Steinhauser von Mises stress measure and its local density
gradient through the elastic adjoint:

```julia
sc = PETScExt.petsc_stress_constraint(
    prob; penalty=3.0, aggregation=:pnorm, p=8.0, normalize=true
)
sc.measure
sc.gradient
sc.von_mises
```

Use `aggregation=:ks` with `gamma` for the smooth log-sum-exp measure.
`petsc_dmda_thermoelastic_sensitivity` returns the objective value and local
density gradient for monolithic thermoelasticity (`objective=:mechanical`,
`:thermal`, `:total`, `:coupled`, or `:custom`). Coupled transient
thermomechanics is available through `petsc_dmda_transient_thermoelasticity`
(state `[u; v; T]` per node) and its native `TSAdjoint` counterpart
`petsc_dmda_transient_thermoelasticity_adjoint`. DMPlex transient heat supports
`petsc_dmplex_transient_heat` and
`petsc_dmplex_transient_heat_adjoint_ts` support static or time-dependent
Dirichlet values via `prescribed_function(node, comp, t)` for global 1-based
Ferrite node ids, optional `prescribed_derivative`, adaptive stepping, monitors,
TS events, and native `TSAdjoint` sensitivities including the stiffness and
capacity lift terms. DMPlex structural dynamics supports
`petsc_dmplex_transient_elasticity` and
`petsc_dmplex_transient_elasticity_adjoint_ts`.

### Distributed Hessians, nonlinear objectives, and geometry workflows

`petsc_tao_minimize` supports distributed local-row/global-column explicit
`hessian(x)` matrices and distributed matrix-free `hessian_vector!` callbacks.
Use `tao_type="ntr"` for trust-region second-order optimization.
`PETScNonlinearComplianceFun` wraps DMDA or DMPlex finite-strain elasticity as
a TopOpt/Nonconvex `AbstractFunction` with an explicit
`ChainRulesCore.rrule`.

`petsc_dmda_interpolate_field` and `petsc_dmplex_interpolate_field` evaluate Q1
nodal fields at arbitrary physical query points. `petsc_dmplex_mark_indicator`
performs global Dörfler marking on local cell indicators and writes
`DM_ADAPT_REFINE`/`DM_ADAPT_KEEP` values into a `DMLabel` for adaptive
refinement. `petsc_dmplex_label_faceset` maps a facet `DMLabel` stratum to a
Ferrite faceset for traction/flux construction, and
`petsc_dmplex_faceset_nodes` returns its global node set.

`petsc_tao_dmda_multimaterial_optimize!` accepts `filter_rmin` for distributed
Helmholtz filtering of material fractions and `projection_beta`/
`projection_eta` for normalized smooth Heaviside projection with full gradients.
Additional utilities include `petsc_has_package`/`petsc_build_capabilities`,
reproducible `petsc_random_samples`/`petsc_random_field`, per-solver
`petsc_prefix` keywords, `:cg_bddc`/`:cg_hypre` presets with `extra_options`, and
`petsc_ts_set_events!`/`petsc_ts_clear_events!` plus TS event keywords on
`petsc_dmda_transient_heat`.

## Lifecycle, errors, and troubleshooting

| Symptom or condition | Behavior / fix |
|---|---|
| `Base.get_extension(TopOpt, :TopOptPETScExt)` returns `nothing` | Make sure `using PETSc` was executed in the same session and PETSc is installed in the active environment. |
| `using TopOptPETScExt` fails | Extensions cannot be imported as packages; use `Base.get_extension` or `PETScExt = Base.get_extension(...)`. |
| Serial PETSc backend on 2+ ranks | Fails fast with `ArgumentError`; use `PETScDMDAProblem`/`PETScDMPlexProblem` with `MPI.COMM_WORLD` or run one rank. |
| PETSc `ConvergenceError` | KSP/SNES did not converge; enable `ksp_converged_reason`/`snes_converged_reason`, increase `ksp_max_it`/`snes_max_it`, or change `pc_type`/`ksp_type`. |
| Nonzero prescribed structural Dirichlet BC or affine constraints | Structural nonzero Dirichlet values are rejected by both DMDA and DMPlex; heat transfer supports nonzero prescribed temperatures. Affine constraints are rejected. |
| Load on fixed DOF | Rejected by DMDA constructors; remove the load or move the constraint. |
| Overlapping/empty/non-Boolean regional masks | Rejected by `petsc_dmda_optimize!` and `petsc_dmplex_optimize!`; use disjoint masks and `Bool`-returning predicates. |
| `region volume constraint ... infeasible with the current density bounds` | The move limit cannot reach the requested regional fraction in one update; increase `move_limit` or relax the constraint. |
| Stale/wrong solver options after changing global PETSc options | Set `options_at=:each_solve` or use a new solver/destroy cached state; global PETSc options take precedence over constructor options. |
| Memory or MPI resource warnings | Destroy problems/filters with `PETSc.destroy!`, release serial solver caches with `destroy_petsc_state!`, and make sure all `PETSc.destroy!` calls are collective on the problem communicator. |

`petsc_dmda_optimize!` and `petsc_dmplex_optimize!` create their PETSc matrix,
KSP, right-hand side vectors, and solution vectors once and update them in place
across iterations; when a filter is created internally, that filter is also
reused. The serial PETSc backends cache their KSP/SNES state across repeated
objective/constraint solves. DMDA/DMPlex optimizers return their final local
density vector in `result.density` and `result.local_density`; the density
vector length is the number of locally owned cells, not the global element
count.

## API summary

Exported by `TopOptPETScExt`:

- `PETScSolver`, `PETScMatrixFreeSolver`, `PETScSNESSolver`
- `petsc_ksp`, `petsc_snes`, `destroy_petsc_state!`
- `petsc_field_split!`, `petsc_pc`, `petsc_set_pc!`, `PetscFieldSplitConfig`
- `petsc_available_direct_solvers`, `petsc_direct_solver_available`
- `petsc_snes_solve`, `petsc_ts_solve`
- `petsc_tao_minimize`, `petsc_tao_dmda_optimize!`, `petsc_tao_dmplex_optimize!`,
  `petsc_tao_volume_constraints`, `petsc_tao_dmda_multimaterial_optimize!`,
  `petsc_tao_dmplex_multimaterial_optimize!`
- `petsc_log_stage`, `petsc_log_view`
- `petsc_sf_graph`, `petsc_sf_bcast!`, `petsc_sf_reduce!`,
  `petsc_tie_constraints`, `PetscSFHandle`
- `petsc_dm_labels`, `petsc_dm_label_value`, `petsc_dm_set_label!`,
  `petsc_dm_label_stratum`, `petsc_dm_adapt_label`, `petsc_dm_refine`,
  `petsc_dmplex_repartition`
- `petsc_dmda_transient_heat`, `petsc_dmda_transient_heat_adjoint`,
  `petsc_dmda_transient_heat_adjoint_ts`,
  `petsc_dmda_transient_heat_nonlinear`, `petsc_dmda_transient_elasticity`,
  `petsc_dmplex_transient_elasticity`,
  `petsc_dmplex_transient_elasticity_adjoint_ts`
- `petsc_dmda_nonlinear_elasticity`, `petsc_dmplex_nonlinear_elasticity`,
  `PETScNonlinearComplianceFun`
- `petsc_dmda_stress`, `petsc_dmplex_stress`, `petsc_stress_constraint`,
  `petsc_dmda_stress_constraint`, `petsc_dmplex_stress_constraint`
- `petsc_dmda_thermoelastic_sensitivity`, `petsc_dmda_transient_thermoelasticity`,
  `petsc_dmda_transient_thermoelasticity_adjoint`
- `PETScDMPlexThermoElasticProblem`, `petsc_dmplex_thermoelastic_forward`,
  `petsc_dmplex_thermoelastic_sensitivity`
- `petsc_dmplex_transient_heat`, `petsc_dmplex_transient_heat_adjoint_ts`
- `PETScDMDAThermoElasticProblem`, `petsc_dmda_thermoelastic_forward`
- `petsc_dmplex_transfer_density`, `petsc_dmplex_transfer_field`,
  `petsc_dmplex_transfer_fields`, `petsc_dmplex_adapt_transfer`,
  `petsc_dmplex_rebuild_problem`
- `petsc_dmda_transfer_density`, `petsc_dmda_transfer_field`,
  `petsc_dmda_transfer_fields`
- `petsc_dmda_interpolate_field`, `petsc_dmplex_interpolate_field`,
  `petsc_dmplex_mark_indicator`, `petsc_dmplex_label_faceset`,
  `petsc_dmplex_faceset_nodes`
- `petsc_solver_preset`, `petsc_set_solver_preset!`, `petsc_set_option!`,
  `petsc_clear_option!`, `petsc_load_options_file`, `petsc_options_prefix!`,
  `petsc_apply_options!`
- `petsc_has_package`, `petsc_build_capabilities`, `petsc_random_samples`,
  `petsc_random_field`, `petsc_ts_set_events!`, `petsc_ts_clear_events!`
- `petsc_device_type`, `petsc_device_info`
- `petsc_save_checkpoint`, `petsc_load_checkpoint`,
  `petsc_save_fields_hdf5`, `petsc_load_fields_hdf5`,
  `petsc_save_trajectory`, `petsc_load_trajectory`
- `PETScDMDAProblem`, `PETScDMDAHeatProblem`, `PETScDMDAFilter`
- `petsc_dmda_forward`, `petsc_dmda_cantilever`, `petsc_dmda_optimize!`
- `PETScDMPlexProblem`, `PETScDMPlexFilter`
- `petsc_dmplex_forward`, `petsc_dmplex_optimize!`

Additional methods extend existing PETSc/TopOpt functions:

- `PETScExt.apply!(out, filter, x)` for `PETScDMDAFilter` and
  `PETScDMPlexFilter`
- `PETSc.destroy!(filter_or_problem)` for filters and distributed problems
- `TopOpt.save_mesh(filename, problem, density_or_result)` for
  `PETScDMDAProblem` and `PETScDMPlexProblem`
- `TopOpt.FEA.solve_system!` methods for the three serial PETSc solver types

## Current limitations and roadmap

For complete keyword tables, result fields, recipes, and error messages see the
[API reference and recipes](petsc_reference.md). For the detailed limitations
and extension points, see the end of that page as well.

This extension is a proof of concept built incrementally:

- Serial PETSc backends are single-rank and solve TopOpt's linear
  elasticity/heat/truss systems; `PETScSNESSolver` uses a linear SNES residual while
  `petsc_snes_solve` accepts arbitrary nonlinear callbacks and
  `petsc_dmda_nonlinear_elasticity` and
  `petsc_dmplex_nonlinear_elasticity` solve distributed finite-strain
  St. Venant-Kirchhoff elasticity with adjoint gradients, while arbitrary
  nonlinear materials and coupled multiphysics transients use the
  `petsc_snes_solve` and `petsc_ts_solve` callback adapters. TopOpt continuum
  problem types themselves remain linear.
- DMDA supports linear/nonlinear Q1 elasticity, scalar heat, homogeneous
  structural fixed DOFs, homogeneous or nonzero heat Dirichlet values, point
  loads, body forces, surface tractions/pressure, multi-load compliance,
  filters, exact volume/regional constraints, stress-constraint gradients,
  thermoelastic sensitivities, coupled transient thermomechanics, and filtered/
  projected multi-material optimization.
- DMPlex supports linear/nonlinear Q1 elasticity and heat, explicit body forces
  and faceset or predicate tractions, `MultiLoad`/`load_matrix` compliance,
  transient heat and structural dynamics with native TSAdjoint, monolithic
  thermoelastic forward/sensitivity solves, adaptive field transfer/rebuild and
  label marking helpers, FE point interpolation, and OC/TAO with global and
  regional constraints. Multi-material optimization is available on both DMDA
  and DMPlex. Element setup is duplicated per rank.
- TAO covers distributed constrained optimization with local constraint rows and
  global design columns, distributed exact-constraint TopOpt drivers, and
  multi-material compliance optimization on DMDA and DMPlex. Distributed
  explicit sparse Hessian matrices and matrix-free Hessian-vector callbacks are
  supported; arbitrary non-volume distributed constraints require user
  callbacks.
- Transient support includes linear/nonlinear heat on DMDA and DMPlex, adaptive
  steps, monitors, time-dependent Dirichlet values, restart, manual and native
  `TSAdjoint` sensitivities, first-order structural elastodynamics on DMDA and
  DMPlex, and coupled transient thermomechanics on DMDA.
- Field-split wrappers cover cached KSP/PC state and monolithic DMDA
  thermoelasticity; a general arbitrary multiphysics assembly builder remains a
  future milestone. DMPlex adaptive transfer provides fields on raw DMs and
  rebuild convenience wrappers, but automatic reconstruction of arbitrary
  TopOpt problem metadata from a changed topology still requires a new problem
  definition. GPU/device-specific array adapters remain hardware/build-dependent
  future work.
