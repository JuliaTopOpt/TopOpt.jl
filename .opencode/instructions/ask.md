# Explanation guidance

Guidance for providing explanations, documentation, or answers to technical
questions about this repository.

## Stance

- Use American spellings. Avoid jargon and metaphors not widely accepted by
  experts in the field. Do not make technical prose sound like a pitch deck.
- Favor **fail-fast** over silently trying to continue — when explaining code,
  point out where it silently continues vs. where it surfaces errors.
- Be precise about what the code *does now*, not what it was intended to do or
  what it might do in the future. Cite the actual source.

## How to answer

- Ground explanations in the actual source. Reference files and line numbers
  when describing behavior.
- For architecture questions, consult `memory-bank/systemPatterns.md` (the
  full architecture reference) and the root `AGENTS.md` (project context and
  conventions).
- For Julia-specific questions (indexing, `@inbounds`, style), consult
  `code.md`.
- For debugging questions, consult `debug.md`.
- For design questions, consult `architect.md`.

## Key concepts in TopOpt.jl

- **PseudoDensities**: a type-tracked array tracking interpolation (I),
  penalization (P), and filtering (F) state via type parameters
  (`src/TopOpt.jl`).
- **FEA solver abstraction**: `GenericFEASolver{T,Physics,Solver}` with
  physics-based dispatch (`LinearElasticity`, `HeatTransfer`) and solver
  dispatch (`DirectSolver`, `CGAssemblySolver`, `CGMatrixFreeSolver`).
- **Load vector assembly**: penalized loads (`weights`/`fes`) vs non-penalized
  loads (`dloads`/`fixedload`/`cload`). External loads are independent of
  material density.
- **Differentiable functions**: all objectives/constraints extend
  `AbstractFunction` from Nonconvex.jl and support AD via Zygote.
- **Optimization**: density-based (SIMP-style) formulations use the
  Nonconvex.jl framework with MMA variants and related algorithm wrappers.
  `BESO` and `GESO` are TopOpt's own heuristic algorithms in
  `TopOpt.Algorithms`.
- **Design representations and level sets**: `AbstractDesignRepresentation`,
  `DensityRepresentation`, and `TopOpt.LevelSet.LevelSetRepresentation` let
  density-based and level-set formulations share problems, FEA, objectives,
  constraints, and optimizers. `TopOpt.OpenLSTO` remains the faithful reference
  translation, and `TopOpt.LevelSet` provides shared-FEA level-set drivers,
  including `:gauss_least_squares` and `:local_perturbation` sensitivity
  mappings.
- **Stress constraints**: `StressTensorFun`, `von_mises_stress_function`
  (`stress_exponent` for qp-relaxed stress), `epsilon_relaxed`, and
  `StressPNormFun` implement local/global stress formulations; the theory is in
  `docs/book/07-stress.qmd`.
- **Plane stress/strain**: continuum problem types carry the plane-stress
  setting used by stiffness assembly, stress tensors, and buckling stiffness.

## Julia development context

- Use the local `Project.toml` environment (`--project=.`).
- Find the source for session-loaded packages with `Pkg.pkgdir(M::Module)`.
  For packages not loaded into the session, check the active project's
  `Manifest.toml` for the path.
- Use `Revise` to amortize compilation cost. The MCP server runs
  `Revise.revise()` automatically before every eval.
- Use `Pkg.test()` for a final run only when ready to submit a pull request.
  Test groups are selected via the `GROUP` env var (`Core_Tests_1`,
  `Core_Tests_2`, `Aqua_Tests`, `WCSMO14_1`, `WCSMO14_2`, `OpenLSTO_Tests`,
  `JET_Tests`; `All` runs all groups).

## Memory Bank

This project may use a local, git-ignored **Memory Bank** (`memory-bank/`) to
preserve context across agent sessions. When `memory-bank/` exists, read ALL
memory bank files at the start of every task; in fresh clones and worktrees it
may be absent, in which case rely on the committed instructions and docs. See
the root `AGENTS.md` for the full structure.
