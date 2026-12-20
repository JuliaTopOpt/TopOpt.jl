# PETSc extension reference and recipes

This page is the detailed reference companion to the
[PETSc integration guide](petsc.md). The guide explains the workflow; this page
collects complete keyword tables, result fields, data layouts, recipes, and
failure modes in one place. The executable tutorials walk through each area
step by step:

- [PETSc integration overview](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc.html)
- [Field splits, direct solvers, logging, and nonlinear SNES](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_solver_controls.html)
- [Constrained and distributed TAO](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_constrained_tao.html)
- [Adaptive transient heat, restart, trajectories, and adjoint gradients](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_advanced_transient.html)
- [DMPlex labels, adaptivity, repartitioning, and HDF5 I/O](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_dmplex_adapt_io.html)
- [PetscSF and tied constraints](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/petsc_sf_constraints.html)

## How to use this reference

Start by loading the extension as always:

```julia
using TopOpt
using PETSc

PETScExt = Base.get_extension(TopOpt, :TopOptPETScExt)
@assert PETScExt !== nothing
const PETSC_LIB = PETSc.petsclibs[1]
PETSc.isinitialized(PETSC_LIB) || PETSc.initialize(PETSC_LIB)
const MPI = PETSc.MPI
```

The tables below use these conventions:

- **Local** means the portion of a distributed vector owned by the current MPI
  rank. A local design vector has one entry per owned cell; a local nodal field
  has one entry per owned node per degree of freedom.
- **Serial-only** means the function throws an `ArgumentError` on a
  multi-rank communicator.
- **Collective** means every rank must call it with compatible arguments.
- All PETSc handles are explicit: destroy problems, filters, raw DMs, and
  `PetscSFHandle` objects with `PETSc.destroy!` (on every rank for collective
  objects). Serial solver caches are released with
  `PETScExt.destroy_petsc_state!`.

## Quick reference: which API should I use?

| Goal | API | MPI notes |
|---|---|---|
| Switch an existing continuum or truss TopOpt `FEASolver` to PETSc | `FEASolver(PETScExt.PETScSolver, problem; ...)` | Serial only |
| Matrix-free TopOpt `FEASolver` through `MatShell` | `FEASolver(PETScExt.PETScMatrixFreeSolver, problem; ...)` | Serial only |
| Solve an existing linear system through PETSc SNES | `FEASolver(PETScExt.PETScSNESSolver, problem; ...)` | Serial only |
| Solve an arbitrary nonlinear residual | `petsc_snes_solve` | Local vectors and distributed local-row/global-column explicit Jacobians |
| Solve an arbitrary implicit transient residual | `petsc_ts_solve` | Local vectors, distributed Jacobians/Hessian shells, monitors and events |
| Configure field splits on a cached KSP | `petsc_field_split!` | Serial solver backends |
| Query available direct factorizations | `petsc_available_direct_solvers`, `petsc_direct_solver_available` | Local query |
| Inspect or switch a cached preconditioner | `petsc_pc`, `petsc_set_pc!` | Serial solver backends |
| Profile a code region in PETSc logging | `petsc_log_stage`, `petsc_log_view` | Local logging API |
| Bound-constrained or constrained optimization | `petsc_tao_minimize` | Distributed bounds, constraints, explicit Hessians, and Hessian-vector products |
| Build distributed structured elasticity/heat problems | `PETScDMDAProblem`, `PETScDMDAHeatProblem` | Problem communicator |
| Build distributed unstructured problems | `PETScDMPlexProblem` | Problem communicator |
| Distributed filters | `PETScDMDAFilter`, `PETScDMPlexFilter` | Problem communicator |
| Distributed compliance/thermal OC optimization | `petsc_dmda_optimize!`, `petsc_dmplex_optimize!` | Problem communicator |
| Transient heat with PETSc TS | `petsc_dmda_transient_heat` | Problem communicator |
| Transient discrete adjoint gradient | `petsc_dmda_transient_heat_adjoint` | Problem communicator |
| Labels, refinement, adaptation, repartitioning | `petsc_dm_*`, `petsc_dmplex_repartition` | Problem communicator |
| Star-forest communication | `petsc_sf_graph`, `petsc_sf_bcast!`, `petsc_sf_reduce!` | `PetscSF` communicator |
| Serial tied/periodic DOF elimination | `petsc_tie_constraints` | Serial |
| Checkpoints, named fields, trajectories | `petsc_save_*`, `petsc_load_*` | Parallel HDF5 |
| Distributed VTK output | `TopOpt.save_mesh(filename, problem, ...)` | Collective; path on rank 0 |

## Core concepts in plain language

| Term | What it means in this extension |
|---|---|
| **KSP** | PETSc Krylov linear solver (`cg`, `gmres`, `preonly`, ...). Created once and cached on a TopOpt `FEASolver`; updated in place when matrix values change. |
| **PC** | Preconditioner owned by a KSP (`jacobi`, `ilu`, `gamg`, `mg`, `fieldsplit`, `lu`, ...). Configure via keywords or after the first solve through `petsc_pc`/`petsc_set_pc!`. |
| **MatShell** | Matrix-free matrix whose action is a callback. `PETScMatrixFreeSolver` wraps TopOpt's cached element operator; `petsc_snes_solve` can use one for a matrix-free Jacobian. |
| **SNES** | PETSc nonlinear solver. `PETScSNESSolver` keeps TopOpt's linear `K u = f` interface; `petsc_snes_solve` accepts arbitrary nonlinear residuals. |
| **TAO** | PETSc optimization toolkit. `petsc_tao_minimize` supports bounds, exact constraint callbacks (serial), Hessians, monitors, and distributed local vectors. |
| **TS** | PETSc time-stepping package. `petsc_dmda_transient_heat` solves implicit heat conduction with backward Euler or Crank-Nicolson plus adaptive control. |
| **DMDA** | Structured distributed array; used for 2D/3D Q1 continuity/heat grids with regular stencil assembly. |
| **DMPlex** | Unstructured distributed mesh; built from the existing TopOpt Ferrite grid connectivity and partitioned by PETSc. |
| **DMLabel** | Integer tags on mesh points (`depth`, `celltype`, custom regions, adaptivity flags). |
| **PetscSF** | Star forest (root/leaf map) for collective broadcasts and reductions, useful for halos, periodic BCs, and ties. |
| **Local owned values** | The rank-local slice returned by forward/optimizer/TAO/TS APIs. Global quantities use MPI reductions internally (volume, compliance, objective) or must be reduced by your callback (`Allreduce`). |
| **Option prefix** | Namespace for PETSc options (`petsc_prefix="try_"` turns `ksp_type` into `-try_ksp_type`). |

## Serial solver backends

### `PETScSolver`, `PETScMatrixFreeSolver`, `PETScSNESSolver`

All three are `AbstractLinearSolver` types accepted by TopOpt's
`FEASolver(SolverType, problem; kwargs...)`. They share the same option
machinery:

| Keyword | Default | Description |
|---|---|---|
| `ksp_type` | `"cg"` | PETSc KSP method; use `"preonly"` with direct PCs |
| `pc_type` | `"jacobi"` | PETSc preconditioner type |
| `ksp_rtol` | solver `abstol` | Relative KSP tolerance |
| `ksp_atol` | `0.0` | Absolute KSP tolerance |
| `snes_type` | `"newtonls"` (`PETScSNESSolver`) | PETSc SNES method |
| `snes_rtol` | `1e-10` (`PETScSNESSolver`) | SNES relative tolerance |
| `snes_atol` | `0.0` (`PETScSNESSolver`) | SNES absolute tolerance |
| `snes_max_it` | `20` (`PETScSNESSolver`) | SNES iteration cap |
| `petsc_prefix` | `""` | Prefix applied automatically to unprefixed options |
| `options_at` | `:first_solve` | `:construction`, `:first_solve`, or `:each_solve` |
| `nullspace_constant` | `false` | Attach constant-vector nullspace |
| `nullspace_vectors` | `nothing` | Matrix/vector-of-vectors spanning a nullspace |

Any additional PETSc keyword is passed through, for example
`pc_factor_mat_solver_type="mumps"`, `pc_fieldsplit_type="additive"`, or
`ksp_gmres_restart=50`. Unknown options are reported by PETSc when options are
applied.

Cached state accessors:

| Call | Return |
|---|---|
| `petsc_ksp(solver)` | Cached `KSP` or `nothing` |
| `petsc_snes(solver)` | Cached `SNES` or `nothing` |
| `petsc_pc(solver)` | Cached `PC` from the KSP/SNES KSP or `nothing` |
| `petsc_set_pc!(solver, :gamg)` | Sets the cached PC type and returns the PC |
| `destroy_petsc_state!(solver)` | Releases matrix/solver/preconditioner/nullspace/field-split config |

State is rebuilt automatically if option values, nullspace settings, matrix
dimensions, or sparse pattern change. Calling `destroy_petsc_state!` on a
never-solved solver is a no-op.

### Field splits

```julia
config = petsc_field_split!(
    solver,
    [index_set_1, index_set_2];
    names=["block1", "block2"],
    zero_based=false,
    split_type=:additive,
    sub_ksp_type=:preonly,
    sub_pc_type=:lu,
)
```

| Keyword | Default | Description |
|---|---|---|
| `splits` (positional) | required | Vector of index sets; one-based global DOF indices unless `zero_based=true` |
| `names` | `["field_0", ...]` | Unique split names; also PETSc sub-option prefixes |
| `zero_based` | `false` | Interpret indices as 0-based PETSc numbering |
| `split_type` | `:additive` | `:additive`, `:multiplicative`, `:symmetric_multiplicative`, `:schur`, `:special` |
| `sub_ksp_type` | `:preonly` | KSP type installed on every sub-solver |
| `sub_pc_type` | `:lu` | PC type installed on every sub-solver |

The solver must have solved once so its cached KSP exists. The returned
`PetscFieldSplitConfig` owns the PETSc `IS` objects. For TopOpt solvers the
config is released by `destroy_petsc_state!`; for a raw KSP call
`PETSc.destroy!(config)` after destroying the KSP.

Field split limitations: the wrapper configures cached serial solvers; it does
not automatically construct multiphysics assembly or Schur-complement operators
for you. Split indices must lie within the operator dimension and every index
set must be nonempty.

### Direct solver queries

| Call | Description |
|---|---|
| `petsc_available_direct_solvers(::Type{T}=Float64)` | Vector of available LU package names (`"petsc"`, `"umfpack"`, `"mumps"`, `"superlu_dist"`, ...) |
| `petsc_direct_solver_available(name, ::Type{T}=Float64)` | `true`/`false` for a specific package |

Use `ksp_type="preonly", pc_type="lu",
pc_factor_mat_solver_type=<available-name>` for a direct factorization solve.

### Logging

| Call | Description |
|---|---|
| `petsc_log_stage(f, "name"; petsclib=nothing)` | Runs `f()` inside a registered/pushed PETSc logging stage; pops in a `finally` block and returns `f()`'s value |
| `petsc_log_view(filename; petsclib=nothing)` | Writes PETSc's current performance log via an ASCII viewer; returns the filename |

Logging is local-process instrumentation (not a collective solve call). Start
using stages around assembly, solves, filter applications, and updates; inspect
the report or pass `-log_view` to PETSc.

## Nonlinear SNES reference

### `petsc_snes_solve`

```julia
result = petsc_snes_solve(
    residual!,
    x0;
    jacobian=nothing,
    matvec! = nothing,
    comm=MPI.COMM_SELF,
    snes_type="newtonls",
    snes_rtol=1e-10,
    snes_atol=1e-12,
    snes_max_it=30,
    ksp_type=nothing,
    pc_type=nothing,
    ksp_rtol=1e-10,
    petsc_prefix="",
    options...,
)
```

Callbacks:

| Callback | Signature | Notes |
|---|---|---|
| `residual!` | `residual!(F, x)` | Fills local residual `F` from local state `x`; must be finite and match length |
| `jacobian` | `jacobian(x) -> AbstractMatrix` | Sparse matrix with **fixed sparsity pattern** across evaluations; on distributed runs local rows with global columns |
| `matvec!` | `matvec!(y, v, x)` | Fills local `y = J(x)v`; works matrix-free and with distributed local vectors |
| neither | PETSc finite-difference matrix-free Jacobian | Uses `residual!`; prototype/validation path |

Defaults depend on the Jacobian mode:

- explicit `jacobian`: `ksp_type="preonly"`, `pc_type="lu"`;
- matrix-free/finite-difference: `ksp_type="gmres"`, `pc_type="none"`.

Result fields:

| Field | Meaning |
|---|---|
| `x` | Local solution vector |
| `objective_residual_norm` | Global 2-norm of the residual at the last evaluation |
| `iterations` | SNES iterations |
| `converged_reason` | PETSc `SNESConvergedReason` |
| `residual_evaluations` | Number of residual callback evaluations |

Options `snes_*` and `ksp_*` are passed directly to PETSc. On a distributed
communicator `jacobian(x)` returns a sparse matrix of size
`(length(x0), global_n)` with one-based global column indices. Passing both
`jacobian` and `matvec!`, a non-finite callback output, wrong dimensions, or a
changing sparsity pattern all fail fast.

### `petsc_ts_solve`

```julia
result = petsc_ts_solve(
    residual!,
    x0;
    final_time,
    dt,
    jacobian=nothing,
    matvec! = nothing,
    diagonal=nothing,
    comm=MPI.COMM_SELF,
    start_time=0.0,
    ts_type=:beuler,
    adapt_type=:none,
    rtol=nothing,
    atol=nothing,
    dt_min=nothing,
    dt_max=nothing,
    max_steps=nothing,
    monitor=nothing,
    event_function=nothing,
    event_nevents=1,
    event_direction=0,
    event_terminate=false,
    event_postevent=nothing,
    event_tolerance=nothing,
    ksp_type=nothing,
    pc_type=nothing,
    petsc_prefix="",
    options...,
)
```

Callbacks:

| Callback | Signature | Notes |
|---|---|---|
| `residual!` | `residual!(F, x, xdot, t)` | Fills local residual `F`; finite and matching local state length |
| `jacobian` | `jacobian(x, xdot, t, shift) -> AbstractMatrix` | Sparse matrix for `dF/dx + shift*dF/dxdot`, fixed pattern; local rows with global columns on distributed runs |
| `matvec!` | `matvec!(y, v, x, xdot, t, shift)` | Matrix-free local Jacobian-vector product |
| `diagonal` | `diagonal(x, xdot, t, shift, d)` | Optional matrix-free local diagonal for Jacobi preconditioning |
| neither | finite-difference matrix-free product | Builds the shell product from `residual!` |

The result contains local `solution`, `final_time`, `dt`, `steps`,
`rejected_steps`, `snes_iterations`, `ksp_iterations`, `converged_reason`, and
`residual_evaluations`. Supplying both `jacobian` and `matvec!`, wrong matrix
dimensions, a changing sparsity pattern, or a non-finite callback fail fast.

## TAO reference

### `petsc_tao_minimize`

```julia
result = petsc_tao_minimize(
    fg,
    x0;
    lower=nothing,
    upper=nothing,
    tao_type=nothing,
    gatol=1e-8,
    grtol=1e-8,
    gttol=1e-8,
    catol=1e-8,
    crtol=1e-8,
    max_iter=200,
    max_funcs=10000,
    comm=MPI.COMM_SELF,
    constraints=nothing,
    constraint_jacobian=nothing,
    constraint_lower=nothing,
    constraint_upper=nothing,
    hessian=nothing,
    hessian_vector! = nothing,
    monitor=nothing,
    set_from_options=true,
)
```

Callbacks:

| Callback | Signature | Notes |
|---|---|---|
| `fg` | `fg(x, g) -> Real` | `x` local copy, fills local gradient `g`, returns global finite objective |
| `constraints` | `constraints(x) -> AbstractVector` | Local constraint values; requires `constraint_jacobian` |
| `constraint_jacobian` | `constraint_jacobian(x) -> AbstractMatrix` | Fixed sparsity pattern; local constraint rows and global design columns on distributed communicators |
| `hessian` | `hessian(x) -> AbstractMatrix` | Fixed pattern; on distributed runs local rows with global columns; mutually exclusive with `hessian_vector!` |
| `hessian_vector!` | `hessian_vector!(y, v, x)` | Matrix-free Hessian product on local vectors; serial or distributed |
| `monitor` | `monitor(x, objective, evaluations)` | Called after each objective evaluation; `x` is a copy |

Convenience overload: `petsc_tao_minimize(objective, gradient, x0; kwargs...)`.

Default `tao_type` selection:

- constraints supplied: `"almm"`;
- bounds supplied: `"blmvm"`;
- otherwise: `"lmvm"`.

Constraint semantics for PETSc's `TAOALMM`:

- `almm` expects inequality constraints in the form `c(x) >= 0`;
- if both constraint bounds are omitted, the wrapper uses `lower=0`,
  `upper=+Inf`;
- passing finite equal bounds `constraint_lower[i] == constraint_upper[i]`
  selects equality constraints;
- a `c(x) <= 0` style bound is rejected with a descriptive error for `almm`;
  use another TAO type or reformulate;
- the constraint Jacobian pattern must remain fixed.

Distributed behavior: `x0` is the local owned slice; global vector length is the
MPI sum of local lengths. Bounds are scalar or local vectors. The objective is
collective and must return the same global value on every rank; the gradient is
local. Constraint callbacks return local constraint values and
`constraint_jacobian` returns local rows with global design columns. Explicit
`hessian(x)` matrices use the same local-row/global-column layout, and
`hessian_vector!` supplies a matrix-free local product.

Result fields:

| Field | Meaning |
|---|---|
| `x` | Local minimizer |
| `minimum` | Final objective |
| `gradient_norm` | Final projected/free gradient norm |
| `constraint_norm` | Final constraint violation norm |
| `x_diff` | Last update norm reported by TAO |
| `iterations` | TAO iterations |
| `reason` | PETSc `TaoConvergedReason` |
| `function_evaluations` | Objective callback count |

## Distributed problem reference

### DMDA and DMPlex constructors and options

| Type/Function | Purpose |
|---|---|
| `PETScDMDAProblem(nels, sizes, E, nu; fixed, loads, load_cases, comm, petsclib)` | Structured 2D/3D elasticity problem |
| `PETScDMDAHeatProblem(nels, sizes, k; fixed, loads, load_cases, comm, petsclib)` | Structured 2D/3D heat conduction |
| `petsc_dmda_cantilever(...; kwargs...)` | Convenience cantilever constructor |
| `PETScDMPlexProblem(problem; comm, petsclib, load_matrix)` | Unstructured linear Q1 elasticity/heat from a continuum TopOpt problem |
| `PETScDMDAFilter(prob; rmin, ksp_opts)` | Distributed cell-graph Helmholtz filter on DMDA |
| `PETScDMPlexFilter(prob; rmin, ksp_opts)` | Distributed cell-graph filter on DMPlex |

Quick start:

```julia
prob = PETScDMDAProblem((4, 2), (1.0, 1.0), 1.0, 0.3; comm=MPI.COMM_WORLD)
result = petsc_dmda_forward(prob; density=prob.density, ksp_opts=(; ksp_type="cg", pc_type="jacobi"))
result.compliance
result.gradient
```

`petsc_dmda_forward` and `petsc_dmplex_forward` return a named tuple with:

| Field | Meaning |
|---|---|
| `compliance` | Global weighted compliance (or thermal compliance) |
| `compliance_by_case` | Per-load-case compliances |
| `load_weights` | Weights used for the weighted sum |
| `gradient` | Local owned-cell compliance sensitivity |
| `volume_fraction` | Global average density |
| `solution` | Local owned nodal field for the first load case |
| `solutions` | Dictionary/vector of local nodal fields by load case |

Optimizer results from `petsc_dmda_optimize!` / `petsc_dmplex_optimize!`
include `compliance`, `case_compliances`, `load_weights`, `history`,
`volume_fraction`, `region_volume_fractions`, `iterations`, `density`, and
`local_density`. Regional constraints are specified as a predicate on original
one-based Ferrite cell ids or a collection of cell ids, paired with a target
volume fraction; masks must be disjoint, nonempty, and return `Bool`.

Limits: surface tractions/body forces and arbitrary multi-material
optimization are not implemented on the DMDA/DMPlex OC path; affine constraints
and structural inhomogeneous Dirichlet BCs fail fast; heat supports nonzero
Dirichlet temperatures.

### DMDA/DMPlex filters and optimizers

| Function | Description |
|---|---|
| `apply!(out, filter, x)` | Apply the cell-graph filter (`(I + rmin^2 L)^{-1}`) |
| `petsc_dmda_optimize!(prob; volume_fraction, max_iter, penalty, xmin, ksp_opts, filter, filter_rmin, filter_ksp_opts, load_weights, constraints)` | Distributed OC optimizer with global/regional volume constraints |
| `petsc_dmplex_optimize!(prob; ...)` | Same for DMPlex, supporting structural `MultiLoad` and `load_matrix` heat multi-load |

Filters and problems expose `PETSc.destroy!` methods. `save_mesh(filename,
prob, density_or_result; field, field_name)` exports VTK; passing a forward
result includes nodal point data (`temperature` for heat, `displacement` for
elasticity) and stores density as cell data. Only rank 0 returns a nonempty
path.

## DMPlex DM operations

| Function | Description | Ownership |
|---|---|---|
| `petsc_dm_labels(prob_or_dm)` | List attached `DMLabel` names | Names only |
| `petsc_dm_label_value(prob_or_dm, name, point)` | Value at local mesh point (`-1` if absent) | Value |
| `petsc_dm_set_label!(prob_or_dm, name, point, value; create=true)` | Set label value, creating the label if needed | Mutates DM |
| `petsc_dm_label_stratum(prob_or_dm, name, value)` | Local mesh point indices in a label stratum | Vector of points |
| `petsc_dm_adapt_label(prob_or_dm, label_name; points, values)` | Run PETSc `DMAdaptLabel` using `DM_ADAPT_*` flags | Returns new owned DM or `nothing` |
| `petsc_dm_refine(prob_or_dm; comm=nothing)` | Run `DMRefine` | Returns new owned DM or `nothing` |
| `petsc_dmplex_repartition(prob_or_dm; overlap=0)` | Run `DMPlexDistribute` and return a new distributed DM | Returns new owned DM |

Important details:

- Point indices are PETSc local point numbers (0-based), not Ferrite cell ids.
- `DMAdaptFlag` values are `PETSc.LibPETSc.DM_ADAPT_KEEP` (0),
  `DM_ADAPT_REFINE` (1), and `DM_ADAPT_COARSEN` (2).
- Returned DMs are independent and must be destroyed with `PETSc.destroy!`.
- Adaptation/refinement/repartitioning does **not** rebuild the TopOpt Ferrite
  problem metadata or migrate densities automatically; a custom adaptive
  workflow must transfer fields and rebuild the wrapper.
- Negative repartition overlap fails fast.

## Transient heat reference

### `petsc_dmda_transient_heat`

```julia
result = petsc_dmda_transient_heat(
    prob;
    final_time,
    dt,
    capacity=1.0,
    initial_temperature=0.0,
    load_case=1,
    density=prob.density,
    penalty=1.0,
    xmin=1e-3,
    ts_type=:beuler,
    adapt_type=:none,
    rtol=nothing,
    atol=nothing,
    dt_min=nothing,
    dt_max=nothing,
    max_steps=nothing,
    start_time=0.0,
    initial_solution=nothing,
    monitor=nothing,
    prescribed_function=nothing,
    prescribed_derivative=nothing,
)
```

| Keyword | Default | Description |
|---|---|---|
| `final_time` | required | Absolute final time (must exceed `start_time`) |
| `dt` | required | Initial/fixed step size; positive finite |
| `capacity` | `1.0` | Constant volumetric heat-capacity factor in the consistent mass matrix |
| `initial_temperature` | `0.0` | Uniform initial temperature when `initial_solution` is not supplied |
| `load_case` | `1` | Index into `prob.load_cases` |
| `density`, `penalty`, `xmin` | problem/`1.0`/`1e-3` | SIMP conductivity/capacity scaling |
| `ts_type` | `:beuler` | `:beuler` or `:cn` |
| `adapt_type` | `:none` | `TSAdapt` type (`:basic`, `:cfl`, `:dsp`, `:bdf`, `:grow`, `:trim`, `:size`, ...) |
| `rtol`, `atol` | `nothing` | Local truncation error tolerances |
| `dt_min`, `dt_max` | `nothing` | Adaptive step bounds |
| `max_steps` | adaptive default | Step cap; adaptive default is large enough for `final_time` |
| `start_time` | `0.0` | Absolute initial time for restart |
| `initial_solution` | `nothing` | Local owned nodal vector restart |
| `monitor` | `nothing` | `monitor(step, time, local_solution)` before first and after accepted steps |
| `prescribed_function` | `nothing` | `prescribed_function(node, comp, t)` for time-dependent fixed temperatures |
| `prescribed_derivative` | `nothing` | `prescribed_derivative(node, comp, t)`; finite difference if omitted |

Fixed-step runs require `(final_time - start_time)` to be an integer multiple of
`dt` within tolerance; adaptive runs relax that requirement. `monitor` receives
a copy of the local owned temperature vector. `prescribed_derivative` requires
`prescribed_function`; non-finite values or unsupported adapt/TS names fail
fast.

Result fields:

| Field | Meaning |
|---|---|
| `solution` | Final local owned-node temperature vector |
| `final_time` | Time reached |
| `dt` | Initial/fixed step size |
| `steps` | Accepted TS steps |
| `rejected_steps` | Rejected adaptive attempts |
| `snes_iterations` | Total nonlinear iterations |
| `ksp_iterations` | Total linear iterations |
| `converged_reason` | PETSc `TSConvergedReason` |

### `petsc_dmda_transient_heat_adjoint`

```julia
result = petsc_dmda_transient_heat_adjoint(
    prob;
    final_time,
    dt,
    terminal_gradient,
    capacity=1.0,
    initial_temperature=0.0,
    load_case=1,
    density=prob.density,
    penalty=1.0,
    xmin=1e-3,
    ksp_opts=(; ksp_type="preonly", pc_type="lu"),
)
```

`terminal_gradient` is either a local owned nodal vector or a function
`solution -> q`. The objective is the terminal linear functional
`J = sum(q .* solution)`. Result fields: `solution`, `objective` (global scalar),
`gradient` (local owned-cell `dJ/drho`), `steps`, and `times`.

Scope: backward Euler, static Dirichlet values, linear terminal functional.
Crank-Nicolson and time-dependent Dirichlet adjoints are not yet implemented;
use forward TS sweeps with finite differences or a custom adjoint for those
cases.

## PetscSF and tied constraints

### `PetscSF` helpers

```julia
sf = petsc_sf_graph(local_roots, remote_ranks, remote_indices; comm=MPI.COMM_SELF)
petsc_sf_bcast!(leaves, sf, roots; op=:replace)
petsc_sf_reduce!(roots, sf, leaves; op=:sum)
PETSc.destroy!(sf)
```

| Argument/Option | Meaning |
|---|---|
| `local_roots` | Local root indices owned by this rank, usually `collect(0:nroots-1)` |
| `remote_ranks` | Owning rank of each leaf |
| `remote_indices` | Local root index on the owning rank (0-based PETSc indexing) |
| `comm` | Communicator for the star forest |
| `op` | `:replace`, `:sum`, `:min`, or `:max` |
| `leaves`/`roots` | Vectors matching `handle.nleaves`/`handle.nroots` lengths |

Graph creation calls `PetscSFSetUp`; broadcast/reduce are collective. A
destroyed handle, wrong vector length, or unknown operation throws an
`ArgumentError`/`DimensionMismatch`.

### `petsc_tie_constraints`

```julia
K_reduced, f_reduced, old_to_new = petsc_tie_constraints(
    K, f; master_to_slaves=Dict(master_dof => [slave_dof, ...])
)
```

- Input `K` must be a square `SparseMatrixCSC`; `f` matches its row count.
- Indices are one-based Julia indices within `1:n`.
- Equivalence classes are formed by union-find, so chains merge correctly.
- Self-ties, out-of-range indices, and non-square systems fail fast.
- Output `K_reduced = P' K P`, `f_reduced = P' f`, and `old_to_new` maps each
  original DOF to its reduced column.
- Serial only: this is an algebraic elimination helper, not an automatic
  distributed constraint adapter.

## HDF5 and VTK I/O

### Checkpoint API

| Function | Description |
|---|---|
| `petsc_save_checkpoint(filename, prob[, density_or_result]; field=nothing, field_name=nothing)` | Save `density` plus optional nodal field to parallel HDF5 |
| `petsc_load_checkpoint(filename, prob; field_name=nothing)` | Returns `(; density, field, field_name)` |

Field names default to `"temperature"` for scalar/heat problems and
`"displacement"` for vector/elasticity problems. `field_name="density"` is
reserved. Loading assumes the same communicator size and partitioning.

### Named fields

| Function | Description |
|---|---|
| `petsc_save_fields_hdf5(filename, prob; fields, global_sizes=nothing)` | Write any `NamedTuple`/dictionary of local vectors |
| `petsc_load_fields_hdf5(filename, prob, names; local_sizes)` | Load named datasets into a `NamedTuple` |

`fields` values must have the same local vector layout as forward results. By
default global length is the MPI sum of local lengths; supply `global_sizes`
when fields are partitioned differently. `petsc_load_fields_hdf5` requires
`local_sizes` (integer, dictionary, or `NamedTuple`) so it can allocate vectors
identical to the writer.

### Trajectories

| Function | Description |
|---|---|
| `petsc_save_trajectory(filename, prob, solutions; times=nothing, field_name="temperature")` | Store snapshots as `field_name_0001`, `field_name_0002`, ... plus `times` and `steps` |
| `petsc_load_trajectory(filename, prob; field_name="temperature")` | Returns `(; times, solutions, steps, field_name)` |

`times` defaults to `0.0:(nsteps-1)` and must have one value per snapshot. The
rank-0 `steps`/`times` datasets are broadcast back to all ranks on load.
`field_name` cannot be empty or one of `"density"`, `"times"`, `"steps"`.

### Distributed VTK

`TopOpt.save_mesh(filename, prob, density_or_result; field=nothing,
field_name=nothing)` writes VTK on rank 0 and returns `String[]` on other ranks.
It accepts local density vectors or forward/optimizer results. DMDA cell
connectivity uses the VTK quad/hex corner order (not the FE local corner order).

## Logging, monitors, and diagnostics

- `petsc_log_stage` / `petsc_log_view`: PETSc logging stages and ASCII report.
- `petsc_tao_minimize(...; monitor=(x, f, evals) -> ...)`: objective evaluation
  monitor.
- `petsc_dmda_transient_heat(...; monitor=(step, t, u) -> ...)`: TS monitor.
- PETSc option monitors such as `ksp_monitor=true`, `snes_monitor=true`, or
  `-ts_monitor` can be passed through solver/TS keyword arguments wherever PETSc
  accepts them.
- KSP/SNES objects can be inspected directly with `petsc_ksp(solver)`,
  `petsc_snes(solver)`, and `petsc_pc(solver)`.

## MPI and data-layout checklist

Before launching a distributed workflow with `mpiexec`, verify:

1. **Same communicator everywhere.** Construct problems, filters, and solvers
   with the same `comm` on every rank.
2. **Collective calls match.** Construct/destroy problems and filters, forward
   solves, optimizers, HDF5 writes/reads, DM refinement/repartitioning, and
   `PetscSF` graph setup/broadcast/reduce all must execute on every rank.
3. **Local slices are local.** `prob.density`, `result.solution`,
   `result.gradient`, and `TAO` result `x` are owned local entries. Global
   scalars (`compliance`, `volume_fraction`) are already reduced; custom TAO
   objectives and constraint callbacks must call `MPI.Allreduce` if needed.
4. **Filenames agree.** Never call `tempname()` independently on ranks for a
   shared parallel HDF5 file; broadcast the filename from rank 0.
5. **Partitioning matches on load.** HDF5 checkpoints/fields/trajectories assume
   the same communicator size and data partitioning used to write them.
6. **Rank-0-only outputs.** Distributed VTK `save_mesh` writes on rank 0 and
   returns a path only there.
7. **Serial backends stay serial.** `PETScSolver`, `PETScMatrixFreeSolver`,
   `PETScSNESSolver`, constrained TAO Jacobians/Hessians, and
   `petsc_tie_constraints` are single-rank.
8. **Destroy collectively.** Problems, filters, raw DMs from refinement/adapt/
   repartition, and `PetscSFHandle` objects must be destroyed on every rank.

Local layout reminders:

| Vector | Local length / layout |
|---|---|
| DMDA/DMPlex density | One entry per locally owned cell |
| DMDA nodal solution | `dofs_per_node * owned_nodes`, owned-node order |
| DMPlex nodal solution | `ndof_node * owned_vertices`, owned-vertex order |
| `petsc_load_fields_hdf5` / trajectory inputs | Must match the corresponding forward/optimizer local layout |
| `petsc_tie_constraints` | Serial global vectors |

## Worked recipes

### Recipe 1: switch a TopOpt problem between solvers

```julia
problem = PointLoadCantilever((6, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
solver = FEASolver(
    PETScExt.PETScSolver,
    problem;
    xmin=0.01,
    ksp_type="cg",
    pc_type="gamg",
    ksp_rtol=1e-10,
)
solver.vars .= 0.5
solver()
```

Change the preconditioner later without rebuilding the matrix:

```julia
PETScExt.petsc_set_pc!(solver, :jacobi)
solver()
```

### Recipe 2: field split by displacement component

```julia
solver = FEASolver(PETScExt.PETScSolver, problem; xmin=0.01, ksp_type="cg", pc_type="jacobi")
solver.vars .= 0.5
solver()
n = length(solver.u)
petsc_field_split!(
    solver,
    [collect(1:2:n), collect(2:2:n)];
    names=["x", "y"],
    split_type=:additive,
    sub_ksp_type=:preonly,
    sub_pc_type=:lu,
)
solver()
```

### Recipe 3: nonlinear SNES with a matrix-free Jacobian

```julia
residual!(F, x) = (F .= x .^ 3 .+ x .- [2.0, -3.0])
matvec!(y, v, x) = (y .= (3 .* x .^ 2 .+ 1.0) .* v)
result = petsc_snes_solve(residual!, zeros(2); matvec! = matvec!)
result.x
```

### Recipe 4: exact volume constraint in TAO using TopOpt gradients

```julia
problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
compliance = ComplianceFun(solver)
volume = VolumeFun(solver)

fg(x, g) = begin
    c = compliance(PseudoDensities(x))
    g .= compliance.grad
    return c
end
constraint(x) = [volume(PseudoDensities(x)) - 0.5]
constraint_jacobian(x) = begin
    volume(PseudoDensities(x))
    return sparse(reshape(volume.grad, 1, length(volume.grad)))
end

result = petsc_tao_minimize(
    fg,
    fill(0.5, length(solver.vars));
    constraints=constraint,
    constraint_jacobian=constraint_jacobian,
    lower=0.01,
    upper=1.0,
    tao_type="almm",
    max_iter=30,
)
```

### Recipe 5: transient heat optimization step

```julia
heat = PETScDMDAHeatProblem((4, 2), (1.0, 1.0), 1.0;
    fixed=(node, comp) -> node[1] == 1 || node[1] == 5,
    comm=MPI.COMM_WORLD,
)
forward = petsc_dmda_transient_heat(
    heat; final_time=1.0, dt=0.1, initial_temperature=1.0,
)
adjoint = petsc_dmda_transient_heat_adjoint(
    heat;
    final_time=1.0,
    dt=0.1,
    initial_temperature=1.0,
    terminal_gradient=ones(length(forward.solution)),
)
# Use adjoint.gradient with a projection/OC update, then update heat.density.
```

### Recipe 6: adaptive heat with restart and trajectory output

```julia
early = petsc_dmda_transient_heat(
    heat; final_time=0.5, dt=0.1, initial_temperature=1.0, adapt_type=:basic,
    rtol=1e-6, atol=1e-8,
)
restarted = petsc_dmda_transient_heat(
    heat; start_time=0.5, final_time=1.0, dt=0.1,
    initial_solution=early.solution, initial_temperature=1.0,
)
petsc_save_trajectory("heat.h5", heat, [early.solution, restarted.solution];
    times=[0.5, 1.0], field_name="temperature")
```

### Recipe 7: label-based adaptive mesh inspection

```julia
labels = petsc_dm_labels(dprob)
cells = petsc_dm_label_stratum(dprob, "depth", 0)
petsc_dm_set_label!(dprob, "regions", cells[1], 7)
petsc_dm_label_value(dprob, "regions", cells[1])
# Refine one cell (or all cells) with PETSc adapt flags.
values = fill(Int(PETSc.LibPETSc.DM_ADAPT_KEEP), length(cells))
values[1] = Int(PETSc.LibPETSc.DM_ADAPT_REFINE)
adapted = petsc_dm_adapt_label(dprob, "regions"; points=cells, values=values)
adapted === nothing || PETSc.destroy!(adapted)
```

### Recipe 8: tied DOFs on a sparse matrix

```julia
K_reduced, f_reduced, old_to_new = petsc_tie_constraints(
    K, f; master_to_slaves=Dict(1 => [5], 2 => [4])
)
u_reduced = K_reduced \ f_reduced
u_full = [u_reduced[old_to_new[i]] for i in 1:size(K, 1)]
```

## Advanced distributed TAO, physics, and transfer reference

### Distributed TopOpt TAO drivers

| Function | Description |
|---|---|
| `petsc_tao_dmda_optimize!(prob; volume_fraction=0.5, constraints=(), max_iter=50, penalty=3.0, xmin=1e-3, ksp_opts=..., load_weights=nothing, tao_type="almm", gatol=..., grtol=..., gttol=..., catol=..., crtol=..., max_funcs=10000, monitor=nothing, set_from_options=true)` | Exact-constraint distributed TAO for DMDA compliance/thermal compliance |
| `petsc_tao_dmplex_optimize!(prob; kwargs...)` | Same for DMPlex with original Ferrite cell-id regional masks |

Constraint rows are owned on rank 0 for the TopOpt drivers; objective and
gradient use the existing distributed forward solvers. Regional masks are
disjoint and use `(mask, volume_fraction)` tuples or named tuples. Results
include `compliance`, `volume_fraction`, `region_volume_fractions`,
`iterations`, `converged_reason`, `constraint_norm`, `gradient_norm`,
`function_evaluations`, `history`, `density`, and `local_density`.

General `petsc_tao_minimize` distributed constraints use local constraint
vectors and local-row Jacobian matrices with **global** one-based design
columns; scalar bounds fill all local rows. Explicit Hessian matrices use the
same local-row/global-column layout, and `hessian_vector!` remains available for
matrix-free distributed products.

### Nonlinear/structural transient heating and elasticity

| API | Key options / result |
|---|---|
| `petsc_dmda_transient_heat_nonlinear(prob; final_time, dt, conductivity, conductivity_derivative=nothing, capacity=1.0, initial_temperature=0.0, load_case=1, density=prob.density, penalty=3.0, xmin=1e-3, ts_type=:beuler, adapt_type=:none, rtol, atol, dt_min, dt_max, max_steps, prescribed_function, prescribed_derivative, monitor)` | Cell-average conductivity `conductivity(Tbar)` and consistent tangent; result `solution`, `final_time`, `dt`, `steps`, `rejected_steps`, `snes_iterations`, `ksp_iterations`, `converged_reason` |
| `petsc_dmda_transient_elasticity(prob; final_time, dt, density=prob.density, penalty=1.0, xmin=1e-3, density_mass=1.0, damping_mass=0.0, damping_stiffness=0.0, initial_displacement=0.0, initial_velocity=0.0, load_case=1, ts_type=:beuler, adapt_type=:none, rtol, atol, monitor)` | First-order `[u; v]` structural transient; result `displacement`, `velocity`, `final_time`, `dt`, `steps`, `rejected_steps`, `snes_iterations`, `ksp_iterations`, `converged_reason` |

The heat adjoint accepts `ts_type=:beuler` with time-dependent
`prescribed_function`/`prescribed_derivative`, and `ts_type=:cn` with static
Dirichlet values.

### Monolithic thermoelastic DMDA

`PETScDMDAThermoElasticProblem(nels, sizes, E, nu, k; alpha=1e-5, Tref=0.0,
fixed_u=nothing, fixed_T=nothing, loads=nothing, heat_loads=nothing,
comm=MPI.COMM_WORLD, petsclib=nothing)` builds a coupled Q1 problem with `D`
displacement components plus one temperature component per node.
`petsc_dmda_thermoelastic_forward(prob; density=prob.density, penalty=3.0,
xmin=1e-3, load_case=1, field_split=false, ksp_opts=nothing)` returns
`displacement`, `temperature`, `solution`, `iterations`, and `converged_reason`.
`field_split=true` uses a multiplicative PETSc field split separating
temperature and displacement.

### Monolithic DMPlex thermoelasticity

| Function | Description |
|---|---|
| `PETScDMPlexThermoElasticProblem(problem; k, alpha=1e-5, Tref=0.0, fixed_T=nothing, heat_loads=nothing, comm, petsclib, load_matrix, body_force, tractions)` | Build monolithic DMPlex thermoelastic problem from a structural continuum TopOpt problem; `fixed_T` accepts a predicate, node-id collection, or node=>temperature dictionary, and `heat_loads` accepts a nodal vector, dictionary, or `(node, value)` pairs |
| `petsc_dmplex_thermoelastic_forward(prob; density, penalty=3.0, xmin=1e-3, load_case=1, field_split=false, ksp_opts=nothing)` | Mixed forward solve returning local `solution`, `displacement`, `temperature`, `iterations`, `converged_reason` |
| `petsc_dmplex_thermoelastic_sensitivity(prob; density, penalty=3.0, xmin=1e-3, load_case=1, objective=:total, objective_vector=nothing, field_split=false, ksp_opts=nothing)` | Forward plus adjoint local-cell gradient for `:mechanical`, `:thermal`, `:total`, `:coupled`, or `:custom` |

### DMPlex field migration and device hooks

| Function | Description |
|---|---|
| `petsc_dmplex_transfer_density(source, target, density=source.density; method=:auto)` | Transfer local cell density; `:auto`/`:cell_id` exact ids or `:nearest` centroids |
| `petsc_dmplex_transfer_field(source, target, field; method=:auto)` | Transfer local owned-vertex nodal field; exact node ids or nearest coordinates |
| `petsc_dmplex_transfer_fields(source, target; density, field=nothing, method=:auto)` | Convenience wrapper returning `(; density, field)` |
| `petsc_device_type(::Type{T}=Float64; petsclib=nothing)` | Current device symbol (`:host`, `:cuda`, `:hip`, `:sycl`) |
| `petsc_device_info(::Type{T}=Float64; petsclib=nothing)` | Named tuple `(; type, is_host, is_cuda, is_hip, is_sycl)` |

Device-specific array delivery still depends on PETSc build/hardware; the
query functions are the capability hook for selecting device options.

## Loads, stress, presets, nonlinearity, and workflow reference

### Distributed body forces and tractions

| Constructor / keyword | Meaning |
|---|---|
| `PETScDMDAProblem(...; body_force=nothing, tractions=nothing)` | Structural body force vector function/constant and DMDA boundary tractions |
| `PETScDMDAHeatProblem(...; body_force=nothing, tractions=nothing)` | Scalar volumetric heat source and boundary heat flux |
| `PETScDMPlexProblem(...; body_force=nothing, tractions=nothing)` | Same for DMPlex; structural tractions use Ferrite faceset names or face predicates |

DMDA traction entries are named tuples with `face` and either `value` or
`pressure`. `face` is `:left`, `:right`, `:bottom`, `:top` (plus `:front`/`:back`
in 3D) or a predicate `(center, normal) -> Bool`; `value` is a structural
vector, thermal scalar, or function of physical coordinates; `pressure` applies
`-p * normal` for structural problems. DMPlex `face` is a faceset name such as
`"right"` or `"boundary"`, or a predicate. Structural body forces are scaled by
the SIMP stiffness factor, while tractions and thermal sources are not. Both
forward and optimization sensitivities include distributed loads; the same
keywords also work through `PETScDMDAProblem` transient solvers that build their
load vector with `_dmda_build_rhs`.

### Stress recovery

| Function | Result |
|---|---|
| `petsc_dmda_stress(prob; solution=nothing, density, penalty, xmin, ksp_opts)` | `(; stress, stress_voigt, von_mises, centroids, solution)` local owned-cell average Cauchy stress |
| `petsc_dmplex_stress(prob; solution=nothing, density, penalty, xmin, ksp_opts)` | Same plus `cell_ids` local Ferrite cell ids |

`stress` is `Vector{Matrix{T}}` of dimension `D × D`; `stress_voigt` is the
2D `[xx, yy, xy]` or 3D `[xx, yy, zz, xy, yz, zx]` vector. If `solution` is
omitted a forward solve is performed first. Stress recovery is structural only.

### Solver presets and options

| Function | Description |
|---|---|
| `petsc_solver_preset(preset; ksp_rtol=1e-8, ksp_atol=nothing, max_iter=nothing)` | Return KSP options for `:cg_jacobi`, `:cg_gamg`, `:cg_mg`, `:gmres_jacobi`, `:gmres_ilu`, `:gmres_asm`, `:gmres_bjacobi`, or `:preonly_lu` |
| `petsc_set_solver_preset!(solver, preset; ksp_rtol=nothing)` | Reconfigure cached TopOpt solver KSP/PC |
| `petsc_set_option!(key, value=nothing; petsclib=nothing)` / `petsc_clear_option!(key)` | Set/clear a PETSc global option |
| `petsc_load_options_file(path; comm, require=true, petsclib=nothing)` | Read a PETSc options file into the global options database |
| `petsc_options_prefix!(obj, prefix)` | Set options prefix on a solver with cached state, distributed problem DM, or PETSc object |
| `petsc_apply_options!(obj)` | Call `SetFromOptions` on a cached TopOpt solver or raw PETSc KSP/SNES/TS/PC/Mat/Vec; distributed problem DMs are already set up and are rejected |

### Nonlinear St. Venant-Kirchhoff elasticity

`petsc_dmda_nonlinear_elasticity(prob; density=prob.density, penalty=3.0,
xmin=1e-3, load_case=1, ksp_opts=..., snes_type="newtonls", snes_rtol=1e-9,
snes_atol=1e-11, snes_max_it=30, initial_solution=nothing, petsc_prefix="",
options...)` solves distributed Q1 finite-strain St. Venant-Kirchhoff elasticity
with PETSc SNES. `petsc_dmplex_nonlinear_elasticity` provides the same
distributed SNES/adjoint path on unstructured DMPlex meshes using Ferrite Q1
shape gradients per cell. Both assemble consistent element residual/tangent,
solve the tangent adjoint for compliance sensitivities, and return `solution`,
`compliance`, `gradient` (local owned-cell), `volume_fraction`, `iterations`,
`converged_reason`, and `residual_norm`. External point/traction loads and
SIMP-scaled structural body forces are supported.

### Native transient adjoint and multi-material TAO

| Function | Description |
|---|---|
| `petsc_dmda_transient_heat_adjoint_ts(prob; final_time, dt, terminal_gradient, ts_type=:beuler, capacity=1.0, initial_temperature=0.0, load_case=1, density, penalty=1.0, xmin=1e-3, ksp_opts=..., prescribed_function=nothing, prescribed_derivative=nothing)` | PETSc native `TSAdjoint` sensitivities for static Dirichlet values and backward Euler/Crank-Nicolson; returns `solution`, `objective`, `gradient`, `initial_gradient`, `steps`, `times` |
| `petsc_tao_volume_constraints(prob; volume_fraction=0.5, constraints=())` | Return `(; constraints, constraint_jacobian, constraint_lower, constraint_upper, nconstraints)` for `petsc_tao_minimize` |
| `petsc_tao_dmda_multimaterial_optimize!(prob; Es, densities=nothing, volume_fraction=0.5, constraints=(), max_iter=50, penalty=3.0, xmin=1e-3, design=nothing, lower=-10.0, upper=10.0, ksp_opts=..., load_weights=nothing, tao_type="almm", gatol, grtol, gttol, catol, crtol, max_funcs, monitor, set_from_options)` | Distributed DMDA multi-material compliance optimization with stick-breaking logistic variables and exact mass constraints |
| `petsc_tao_dmplex_multimaterial_optimize!(prob; kwargs...)` | Same multi-material optimizer for a structural `PETScDMPlexProblem`, using the DMPlex cell-graph filter when `filter_rmin` is set |

`petsc_tao_dmda_multimaterial_optimize!` and
`petsc_tao_dmplex_multimaterial_optimize!` use `nmats - 1` variables per local
owned cell, `Es` in the same units as the problem Young's modulus, and optional
`densities` per phase (default linear from 0 to 1). Results include `material_fractions`
(`nlocal_cells × nmats`), `physical_density`, `stiffness_factors`,
`material_moduli`, `compliance`, `volume_fraction`,
`region_volume_fractions`, `design`, standard TAO diagnostics, and `history`.
The final physical density is written to `prob.density`.

### DMDA transfer and adaptive DMPlex migration

| Function | Description |
|---|---|
| `petsc_dmda_transfer_density(source, target, density=source.density; method=:auto)` | Copy or nearest-transfer local cell densities between DMDA grids |
| `petsc_dmda_transfer_field(source, target, field; method=:auto)` | Transfer local owned-node fields in node-major component layout |
| `petsc_dmda_transfer_fields(source, target; density, field=nothing, method=:auto)` | Return `(; density, field)` |
| `petsc_dmplex_adapt_transfer(source, adapted_dm; density=source.density, field=nothing, method=:auto)` | Transfer source density/nodal fields onto a raw adapted/refined/repartitioned DMPlex DM using nearest coordinates; returns `(; dm, density, field, cell_centroids, vertex_coordinates)` |
| `petsc_dmplex_rebuild_problem(problem; comm, petsclib, load_matrix, body_force, tractions, transfer_from=nothing, density=nothing, field=nothing, method=:auto)` | Build a new `PETScDMPlexProblem` and optionally transfer density/field from an existing wrapper; returns `(; problem, density, field)` |

## Stress constraints, thermomechanics, and geometry reference

### Stress-constraint sensitivities

| Function | Description |
|---|---|
| `petsc_dmda_stress_constraint(prob; density, penalty=3.0, xmin=1e-3, load_case=1, solution=nothing, aggregation=:pnorm, p=8.0, normalize=true, gamma=12.0, ksp_opts=...)` | Local DMDA von Mises stress measure and cell-density gradient via adjoint |
| `petsc_dmplex_stress_constraint(prob; kwargs...)` | Same for DMPlex |
| `petsc_stress_constraint(prob; kwargs...)` | Dispatch to DMDA or DMPlex implementation |

`aggregation=:pnorm` computes `(sum σvm^p)^(1/p)` (optionally divided by
`N^(1/p)` with `normalize=true`); `aggregation=:ks` uses
`max + log(sum(exp(gamma*(σvm-max))))/gamma`. Results contain `measure`,
`gradient`, `von_mises`, `stress`, `solution`, and `aggregation`.

### Thermoelastic sensitivities and coupled transients

| Function | Description |
|---|---|
| `petsc_dmda_thermoelastic_sensitivity(prob; density, penalty=3.0, xmin=1e-3, load_case=1, objective=:total, objective_vector=nothing, field_split=false, ksp_opts=nothing)` | Mechanical/thermal/total/coupled/custom compliance objective and local cell gradient for static monolithic thermoelasticity |
| `petsc_dmda_transient_thermoelasticity(prob; final_time, dt, density, penalty=3.0, xmin=1e-3, density_mass=1.0, heat_capacity=1.0, damping_mass=0.0, damping_stiffness=0.0, initial_displacement=0.0, initial_velocity=0.0, initial_temperature=0.0, load_case=1, ts_type=:beuler, ksp_opts=..., monitor=nothing)` | Coupled DMDA transient thermomechanics with state `[u; v; T]` per node |
| `petsc_dmda_transient_thermoelasticity_adjoint(prob; final_time, dt, terminal_gradient, ...)` | Native `TSAdjoint` terminal-functional density sensitivity |

### DMPlex transient heat and workflow geometry

| Function | Description |
|---|---|
| `petsc_dmplex_transient_heat(prob; final_time, dt, capacity=1.0, initial_temperature=0.0, load_case=1, density, penalty=1.0, xmin=1e-3, ts_type=:beuler, ksp_opts=..., start_time=0.0, initial_solution=nothing, monitor=nothing, adapt_type=:none, rtol, atol, dt_min, dt_max, max_steps, prescribed_function, prescribed_derivative, event_function, event_nevents, event_direction, event_terminate, event_postevent, event_tolerance)` | PETSc TS transient heat on DMPlex with static or time-dependent Dirichlet values, adaptive stepping, monitors, and TS events |
| `petsc_dmplex_transient_heat_adjoint_ts(prob; final_time, dt, terminal_gradient, ..., prescribed_function=nothing, prescribed_derivative=nothing)` | Native `TSAdjoint` terminal-functional local-cell gradient, including time-dependent Dirichlet stiffness/capacity lift derivatives |
| `petsc_dmplex_transient_elasticity(prob; final_time, dt, density=prob.density, penalty=1.0, xmin=1e-3, density_mass=1.0, damping_mass=0.0, damping_stiffness=0.0, initial_displacement=0.0, initial_velocity=0.0, load_case=1, ts_type=:beuler, adapt_type=:none, rtol=nothing, atol=nothing, max_steps=nothing, monitor=nothing)` | PETSc TS state-space elastodynamics on a structural DMPlex problem; returns `state`, `displacement`, `velocity`, and TS diagnostics |
| `petsc_dmplex_transient_elasticity_adjoint_ts(prob; final_time, dt, terminal_gradient, ...)` | Native `TSAdjoint` terminal-functional local-cell gradient for DMPlex structural dynamics |
| `petsc_dmda_interpolate_field(prob, field, points)` / `petsc_dmplex_interpolate_field(prob, field, points)` | Q1 finite-element field evaluation at physical points; returns `npoints × ndof` matrix |
| `petsc_dmplex_mark_indicator(prob, indicator; fraction=0.25, label_name="adapt", strategy=:dorfler)` | Global Dörfler marking into a DMLabel (`DM_ADAPT_REFINE`/`DM_ADAPT_KEEP`) |
| `petsc_dmplex_label_faceset(prob, label_name, value; name=nothing, atol=1e-8)` | Map a facet DMLabel stratum to a Ferrite faceset for traction/flux use |
| `petsc_dmplex_faceset_nodes(prob, faceset_name)` | Return global node ids belonging to a faceset |

### Distributed Hessians, nonlinear objectives, and workflow utilities

- `petsc_tao_minimize` accepts distributed local-row/global-column explicit
  `hessian(x)` matrices and distributed matrix-free `hessian_vector!(y, v, x)`.
- `PETScNonlinearComplianceFun(prob; ...)` wraps DMDA or DMPlex finite-strain
  nonlinear elasticity as a TopOpt `AbstractFunction` with an explicit
  `ChainRulesCore.rrule`.
- `petsc_tao_dmda_multimaterial_optimize!` and
  `petsc_tao_dmplex_multimaterial_optimize!` accept `filter_rmin`,
  `filter_ksp_opts`, `projection_beta`, and `projection_eta`; results add
  `filtered_material_fractions` and the projection settings.
- `petsc_has_package(name)` and `petsc_build_capabilities()` query external
  packages and device type.
- `petsc_random_samples(nlocal, total_cells; ncases=1, seed=0, ...)` and
  `petsc_random_field(prob; seed=...)` generate reproducible `PetscRandom`
  samples/fields.
- `petsc_ts_set_events!(ts, indicator; nevents=1, direction=0, terminate=false,
  postevent=nothing, tolerance=nothing)` attaches PETSc TS event handling;
  `petsc_dmda_transient_heat` exposes the corresponding `event_*` keywords.

## Error reference and troubleshooting

| Error / condition | Likely cause and fix |
|---|---|
| `Base.get_extension(TopOpt, :TopOptPETScExt)` returns `nothing` | `using PETSc` was not executed or PETSc is not installed in the active project |
| `PETScSolver ... requires a single MPI rank` | Serial PETSc backends are single-rank; use `PETScDMDAProblem`/`PETScDMPlexProblem` or run one rank |
| `petsc_field_split! requires a cached PETSc KSP` | Run the TopOpt solver once before configuring a split |
| `field split index ... outside valid range` | Indices are one-based global DOF indices by default; pass `zero_based=true` for PETSc numbering |
| `field split names must be unique` / empty | Give each split a unique nonempty name |
| `PETSc.ConvergenceError` | KSP/SNES/TS did not converge; inspect `ksp_converged_reason`/`snes_converged_reason`, raise iteration caps, or change PC/KSP |
| `petsc_snes_solve: jacobian(x) must return an AbstractMatrix` | Return a sparse/dense matrix with matching size and fixed sparsity |
| `petsc_snes_solve: ... sparsity pattern changed` | Preallocate/return a fixed pattern or use `matvec!` |
| `petsc_snes_solve: jacobian has size ...; expected (n_local, global_n)` | Return local rows with global column indices on distributed communicators |
| `petsc_ts_solve: jacobian has size ...; expected (n_local, global_n)` | Return local Jacobian rows with global column indices on distributed runs |
| `petsc_ts_solve: the Jacobian sparsity pattern changed between evaluations` | Preallocate a fixed tangent pattern or use `matvec!` |
| `petsc_tao_minimize: constraints require a constraint_jacobian callback` | Supply `constraint_jacobian` or use the penalty/OC path |
| `TAOALMM expects inequality constraints in the form c(x) >= 0` | Use default bounds (`c >= 0`), equality bounds, or a TAO type supporting two-sided bounds |
| `petsc_tao_minimize: hessian(x) has size ...; expected (n_local, global_n)` | Return local Hessian rows with global column indices on distributed communicators |
| `petsc_dmda_transient_heat ... final_time - start_time must be an integer multiple of dt` | Change `final_time`, `dt`, or use adaptive stepping |
| `prescribed_derivative requires prescribed_function` | Supply both time-dependent callbacks |
| `initial_solution has length ...; expected ...` | Pass a local owned nodal field with the exact layout of `result.solution` |
| `petsc_dmda_transient_heat_adjoint ...` fixed/static BC limitation | The manual Crank-Nicolson adjoint requires static Dirichlet values; native TSAdjoint also supports static values only, while backward Euler supports time-dependent prescribed functions |
| `petsc_dm_label_stratum` points are not Ferrite cell ids | They are local PETSc point numbers; use original one-based cell ids for OC regional masks |
| `DMPlex` adaptation/refinement returns new DM without migrating metadata | Use `petsc_dmplex_adapt_transfer` for raw DM fields and `petsc_dmplex_rebuild_problem` with a new TopOpt problem on the adapted mesh |
| `petsc_load_fields_hdf5`/`petsc_load_trajectory` fails or gives nonsense | Ensure identical communicator size, partitioning, filenames, and local sizes on load |
| `HDF5` file create/open error in MPI | All ranks must pass the same filename; broadcast `tempname()` from rank 0 |
| `PetscSFHandle has been destroyed` | Do not reuse a handle after `PETSc.destroy!` |
| `root vector has length ...; expected ...` | Match `handle.nroots`/`handle.nleaves` local sizes |
| `petsc_tie_constraints` invalid/self-tied DOF | Indices must be one-based within `1:n`; a DOF cannot be tied to itself |
| `PETSc.DMRefine`/`DMAdaptLabel` returns `nothing` | The DM implementation or mesh type does not support that operation; check PETSc support for the chosen DMPlex configuration |
| Stale options after changing global PETSc options | Use `options_at=:each_solve` or rebuild cached state with `destroy_petsc_state!` |
| Leaks or MPI collective hangs at exit | Destroy every collective object on every rank: problems, filters, returned DMs, `PetscSFHandle`; clear serial caches |

## Current limitations and extension points

- TopOpt continuum/truss problem types are linear. `petsc_snes_solve` accepts
  arbitrary nonlinear callbacks, `petsc_dmda_nonlinear_elasticity` and
  `petsc_dmplex_nonlinear_elasticity` provide distributed finite-strain
  St. Venant-Kirchhoff elasticity with adjoint gradients, and
  `PETScNonlinearComplianceFun` exposes either problem as a TopOpt/Nonconvex/
  ChainRules objective. Other nonlinear material laws and general coupled
  multiphysics transients are available through `petsc_snes_solve` and
  `petsc_ts_solve`.
- DMDA supports linear/nonlinear Q1 elasticity, heat, body forces, tractions/
  pressure, multi-load compliance, filters, exact volume/regional constraints,
  stress-constraint gradients, thermoelastic sensitivities, coupled transient
  thermomechanics, and filtered/projected multi-material optimization. DMPlex
  supports linear/nonlinear Q1 elasticity and heat, body forces, faceset/
  predicate tractions, filters, multi-load compliance, transient heat and
  transient structural elasticity with native TSAdjoint, monolithic thermoelastic
  forward/sensitivities, filtered/projected multi-material optimization, FE
  point interpolation, and regional constraints.
- Distributed constrained TAO supports local constraint rows and exact
  volume/regional TopOpt drivers plus multi-material mass constraints on DMDA and
  DMPlex, distributed explicit sparse Hessian matrices, and matrix-free
  Hessian-vector products. Arbitrary non-volume distributed constraints require
  user callbacks.
- Transient support includes nonlinear heat TS, first-order structural
  elastodynamics on DMDA, DMPlex transient heat, backward Euler/Crank-Nicolson
  heat, adaptive stepping, monitors, time-dependent Dirichlet values, restart,
  manual backward-Euler/static-CN adjoints, native `TSAdjoint` for DMDA heat
  (including time-dependent BCs), DMPlex heat, DMPlex structural dynamics, and
  coupled DMDA thermomechanics, and TS event handling.
- DMPlex adaptation/refinement/repartitioning returns raw PETSc DMs.
  `petsc_dmplex_adapt_transfer` maps densities/fields onto raw adapted DMs
  (including FE point interpolation for nodal fields),
  `petsc_dmplex_mark_indicator` provides Dörfler marking, and
  `petsc_dmplex_rebuild_problem` rebuilds a wrapper from a new TopOpt problem,
  but automatic construction of arbitrary TopOpt metadata from a changed
  topology remains application-level work.
- Field-split wrappers configure cached KSP/PC state and monolithic DMDA
  thermoelasticity; a general arbitrary multiphysics assembly/Schur builder is
  not provided.
- GPU/device arrays depend on PETSc's build and hardware support; this extension
  provides device capability queries but no hardware-specific device adapters or
  tests.
