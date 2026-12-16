# Release notes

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
