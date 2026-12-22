# Architecture guidance

Guidance for planning, designing, or strategizing before implementation in
this repository.

## Project scope

TopOpt.jl is a topology optimization framework for Julia, built on finite
element analysis (FEA) with automatic differentiation support. It targets
continuum (plane stress, plane strain, and 3D) and truss problems, heat
transfer, density/design-representation formulations, and level-set methods.
Density-based (SIMP-style) formulations use the Nonconvex.jl ecosystem;
`BESO` and `GESO` are implemented in `TopOpt.Algorithms`. `TopOpt.LevelSet`
provides composable level-set formulations on the shared FEA and function API,
while `TopOpt.OpenLSTO` remains a faithful translation of the C++ OpenLSTO
reference.

- **Language**: Julia (≥ 1.10, the current LTS); prefer lower bounds in
  `[compat]` compatible with the LTS where possible.
- See `memory-bank/systemPatterns.md` for the full architecture reference:
  module structure, key design patterns, common problem API, dependencies, and
  usage examples. `memory-bank/` is git-ignored and kept up to date as the
  project evolves.

## Key architectural decisions

- **Modular design**: clear separation between problem definition
  (`TopOptProblems`, `TrussTopOptProblems`), FEA solvers (`FEA`), differentiable
  functions (`Functions`), design representations, filters (`CheqFilters`),
  algorithms (`Algorithms`), and level-set methods (`LevelSet`).
- **Shared design representations**: `AbstractDesignRepresentation` maps design
  variables to an element density/area-fraction field. `DensityRepresentation`
  and `TopOpt.LevelSet.LevelSetRepresentation` compose with the same problems,
  FEA, objectives, constraints, and optimizers; `VolumeFun` respects domain
  masks, and `BESO`/`GESO` accept element-density representations.
- **Canonical continuum problems**: `ElasticityProblem` constructs plane-stress,
  plane-strain, or 3D problems with support/load specifications and optional
  domain masks; `LBeam` supports conforming `mesh=:lshape` and masked
  `mesh=:rectangle` grids. Stress tensors, assembly, and buckling stiffness
  follow the problem's plane-stress/plane-strain setting.
- **Level-set formulations**: `TopOpt.LevelSet` provides
  `LevelSetAreaFractionsFun`, `SignedDistanceDensityMap`, shared-FEA 2D/3D
  boundary-evolution drivers, and `:gauss_least_squares` / `:local_perturbation`
  sensitivity mappings while reusing TopOpt's FEA and function composition.
- **PseudoDensities**: a type-tracked array that tracks interpolation (I),
  penalization (P), and filtering (F) state via type parameters. Preserve this
  design in new code.
- **Physics-based dispatch**: `GenericFEASolver{T,Physics,Solver}` uses
  two-layered dispatch — physics (`LinearElasticity`, `HeatTransfer`) and
  solver (`DirectSolver`, `CGAssemblySolver`, `CGMatrixFreeSolver`). Physics is
  inferred from the problem type via `physics_type(problem)`.
- **Load vector assembly**: penalized loads (`weights`/`fes`) vs non-penalized
  loads (`dloads`/`fixedload`/`cload`). External loads are independent of
  material density — this is a physics requirement, not a convention.
- **Nonconvex.jl integration**: objectives and constraints are
  `AbstractFunction` instances composable via Nonconvex. Includes MMA variants
  (`MMA87`, `MMA02`) and the algorithm wrappers provided by the Nonconvex
  ecosystem.
- **Package extensions**: Makie visualization is a weak-dependency extension
  (`ext/TopOptMakieExt/`), loaded only when Makie is imported.

## Design principles

- **Fail-fast** over silently trying to continue. Surface unexpected
  conditions so they can be inspected and understood.
- Use American spellings. Avoid jargon and metaphors not widely accepted by
  experts in the field. Do not make technical prose sound like a pitch deck.
- Favor **composability**: new functions should extend `AbstractFunction` and
  remain differentiable via Zygote. New solvers should extend
  `AbstractFEASolver` and follow the physics/solver dispatch pattern.
- Prefer **unconstrained type parameters** in `struct` constructors (see
  `code.md` for the full cascade pattern). Do not over-constrain method
  signatures — annotate only as specifically as the implementation requires.
- When adding new packages to the local project, also update the `[compat]`
  section of `Project.toml` to bound the version of the new dependency. After
  editing `Project.toml`, run `Pkg.resolve()`.

## Memory Bank

This project may use a local, git-ignored **Memory Bank** (`memory-bank/`) to
preserve context across agent sessions. When `memory-bank/` exists, read ALL
memory bank files at the start of every task and update `systemPatterns.md`
and `activeContext.md` to reflect architectural decisions; fresh clones and
worktrees may not contain it. See the root `AGENTS.md` for the full structure.
