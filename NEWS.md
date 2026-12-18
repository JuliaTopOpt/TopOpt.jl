# Release notes

## 0.16.10

### Added

- `CGMatrixFreeSolver` now skips global stiffness assembly for the default
  identity and `DiagonalPreconditioner` paths, assembling only loads and
  matrix-free boundary conditions. Matrix-free element operators are cached
  and `mul!` is allocation-free after setup (#365).
- `MeanComplianceFun` supports nonzero penalized element body loads for exact
  mean compliance and rejects unsupported body-load estimator combinations
  instead of returning inconsistent gradients (#365).
- Added extensive regression and branch coverage tests across FEA, functions,
  filters, algorithms, OpenLSTO, and extensions (#365).

### Fixed

- Fixed direct-solver safe-mode diagonal repair, matrix-free cache handling
  for non-static element matrices, custom penalty conversion, dense
  `GlobalFEAInfo` assembly guards, stale boundary-condition snapshots, and
  `apply_inhomogeneous=false` consistency across assembled/matrix-free solvers
  (#365).
- Corrected `TrussStressFun` documentation/rrule convention, `ElementKFun`
  constructor side effects, probe-matrix validation and mutation, filter
  `gradient!` support for matrix cotangents, and parameter-aware neural
  predictions (#365).
- Fixed `SinhPenaltyFun` zero-exponent handling, multiple-SubDofHandler
  metadata errors, `RectilinearTopology` Float32 output, and `PseudoDensities`
  broadcasting/type behavior (#365).
- Optimized OpenLSTO FEA reassembly, boundary-sensitivity scans, fast marching,
  level-set/marching-cubes workspaces, hole clipping, and optimizer loops
  (#365).
- Reduced Flux neural-network evaluation overhead via batched centroid calls,
  corrected Makie geometry/color/keyword handling, and fixed Flux
  train/predict scaling consistency (#365).

### Changed

- Element assembly now uses exact default quadrature orders, cached
  `metadata.cell_dofs`, single-pass volume accumulation, zero-load fast paths,
  and closed-form two-node truss stiffness (#365).
- Mean/block compliance, stress tensor/Kσ pullbacks, thermal compliance,
  filters, BESO/GESO, and solver pullbacks use cached/batched/analytic paths
  and avoid redundant factorizations or allocations (#365).
- Removed the unused `Einsum` dependency (#365).
- Documentation and tutorials now pass the Documenter build and all Quarto
  tutorial execution jobs after fixing matrix filter gradients and docstrings
  (#365).

## 0.16.9

### Added

- Added regression tests covering solver factorization lifecycle, matrix-free
  boundary conditions, PseudoDensities broadcasts, 3D loads and truss ground
  structures, INP parsing, stress/adjoint gradients, BESO/GESO consistency,
  OpenLSTO geometry and fast marching, extension behavior, and documentation
  examples (#364).
- Exported public FEA abstractions needed for the documented three-argument
  `FEASolver(HeatTransfer, DirectSolver, problem)` form (#364).

### Fixed

- Direct-solver factorizations are built lazily, invalidated when stiffness is
  reassembled, and `reuse_fact=true` fails fast without a valid factorization;
  Float32 problems and iterative solvers no longer construct Float64 identity
  factors (#364).
- Matrix-free CG now uses the penalized mean diagonal, supports inhomogeneous
  Dirichlet BCs consistently, and respects `applyzero=true`; multi-RHS and
  custom RHS paths validate shapes and boundary handling (#364).
- `PseudoDensities` broadcasts preserve output element types and `setindex!`
  returns the wrapper; 3D cantilever/HalfMBB loads select the midpoint
  deterministically and have dimension-correct lengths (#364).
- Fixed 3D truss load direction and `(2k+1)^dim - 1` neighbor counts, TrussGrid
  and TrussProblem validation, cross-section arithmetic, and local-axis
  tolerances (#364).
- Fixed HeatConductionProblem Float32 promotion, gravity sign, LGrid boundary
  and degenerate geometry handling, multi-field node DOFs, multiload sparse
  shapes and 3D directions, and VTK export for Float32/algorithm results (#364).
- INP parsing now handles case-insensitive headings, optional NSET/ELSET,
  whitespace, E/D exponents, leading-decimal numbers, CRLF, densities, multiple
  element blocks, and CPS8/CPS8R serendipity cells with clear validation (#364).
- StressTensorFun reinitializes cell geometry per cell instead of aliasing the
  last CellIterator cache, uses material accessors, and validates tensors;
  AD pullbacks snapshot state and handle zero cotangents, including
  penalized body-force derivatives in compliance and displacement gradients
  (#364).
- Fixed SVD/Hadamard estimator validation and relative rank thresholds, probe
  matrix shape handling, neural prediction shapes, interpolation transforms,
  filter rmin handling, fixed-element masks, VolumeFun state, and penalty
  mixed-precision behavior (#364).
- BESO and GESO report objectives at the returned topology; GESO preserves
  fixed genotypes and excludes fixed elements from crossover; both validate
  volume limits and solver consistency (#364).
- OpenLSTO fixes include 3D volume-fraction clamping, CFL magnitude scaling,
  non-square stress L-beam geometry and area fractions, hole signed distances
  and cut areas, polygon sign conventions, proper 3D Eikonal fast marching,
  narrow-band refresh after hole insertion, and CG/Newton/support/IO guards
  (#364).
- Makie fixes include the missing hexahedron top face, constant cell-color
  handling, heat/truss keyword forwarding and validation, alpha-preserving
  colors, even-dimension guards, and a scoped static-viewer workaround (#364).
- Flux neural networks use consistent Float64 parameters and input scaling
  between training and prediction with clear validation errors (#364).

### Changed

- Documentation and tutorials were corrected for broken examples, JSON schemas,
  boundary-condition descriptions, stale APIs, citations, links,
  filtered-density reporting, and reference completeness; the tutorial
  environment metadata and docs deployment workflows were hardened (#364).
- Clarified that the local Memory Bank is optional in fresh clones and
  worktrees (#364).

## 0.16.8

### Added

- Added `SideHeatFluxRectangle`, a convenience constructor for the side-heated
  rectangle heat-conduction benchmark with input validation, documentation, and
  tutorial coverage (#360, #361).

### Fixed

- Heat-transfer element loads are no longer penalized by density, and heat
  problems now require at least one temperature constraint (#360, #362).
- CG preconditioners refresh after reassembly, and mean/block compliance loops
  reuse an assembled stiffness matrix (#360).
- Metadata node-cell buckets are allocated by node count, and
  `Ferrite.getnnodes(problem)` is available for all problem types (#360).
- Structural element assembly now uses the DofHandler field interpolation, and
  imported C3D20 serendipity hexahedra use the matching interpolation (#362).
- `RectilinearTopology` supports arbitrary 2D element sizes and rejects 3D
  problems explicitly; generated 3D quadratic grids fail fast (#360, #361).
- `assemble_K=false` now rejects changed designs, penalties, or `xmin`, and
  direct thermal adjoint solves reuse the stored factorization (#360, #361,
  #362).
- Duplicate structural and heat VTK methods were consolidated, and invalid
  inputs now raise descriptive `ArgumentError`s instead of string exceptions
  (#360).
- Documentation, tutorials, and source docstrings were corrected for the
  current API (#360, #361, #362).

### Changed

- `MeanComplianceFun` and `BlockComplianceFun` validate `method` and
  `sample_method`; unknown configurations now fail instead of silently using a
  fallback estimator (#362).
- `MeanComplianceFun` no longer accepts and ignores unknown keyword arguments
  (#362).
- Generated 3D quadratic rectilinear grids are rejected with explicit errors;
  imported quadratic meshes remain supported (#360, #361).

## 0.16.7

### Fixed

- Differentiated state functions (`DisplacementFun`, `TemperatureFun`,
  `MeanComplianceFun`, `BlockComplianceFun`, `TrussStressFun`) now keep
  per-evaluation state, so pullbacks are correct when the same function
  object is evaluated at several designs in one expression (#358).

### Changed

- The global-stress tutorial now starts its aggregation formulations from
  feasible designs, demonstrates the iteratively normalized lower-bound KS
  (Verbart et al., 2017), and drives the ε-relaxation with an ε
  continuation under the augmented Lagrangian; all designs are verified
  connected. The stochastic tutorial spreads its load ensemble over the tip
  and verifies loaded-node support and connectivity, and the remaining
  tutorials received feasibility and consistency fixes. The neural network
  tutorials were removed (#358).
## 0.16.6

### Changed

- Use NonconvexAugLagLab in the local stress, simultaneous analysis and design,
  and stochastic optimization tutorials (#356).

### Fixed

- Merge page-specific Quarto assets during documentation assembly while
  rejecting conflicting contents at shared asset paths (#356).
