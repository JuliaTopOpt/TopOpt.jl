# Release notes

## 0.18.7

### Fixes

- `ElasticityProblem` on Ferrite grids of serendipity cells (8-node
  quadrilaterals, 20-node hexahedra) no longer fails with a `BoundsError`:
  the displacement field uses the cell's own geometric interpolation
  (isoparametric), as the `.inp` path already did. `HelmholtzFilterOperator`
  is fixed the same way. The default quadrature order now comes from the
  cell type, so 6-, 8-, 10- and 20-node cells get the full rule (order 3),
  like 9- and 27-node cells and the `.inp` path (#505).

### Dependencies

- Compat widened to `ForwardDiff = "0.10, 1"` and `TimerOutputs = "0.5, 1"`;
  the resolver now installs ForwardDiff 1.x and TimerOutputs 1.x (#510;
  closes #235, #236).

### Documentation

- Book, *Finite-Element Analysis*: rebuilt as eight steps from the weak form
  to $Ku=f$ (mesh; shape functions and the isoparametric map; $B$; testing
  the weak form; quadrature; assembly; loads; supports, solve and
  reactions). Each step is derived in 1D (bar), 2D (Q4) and 3D (H8), with
  hand checks matched against Ferrite.jl (#508).
- Book: a domain-to-$Ku=f$ pipeline animation computed with TopOpt.jl, shown
  at the start and end of the FEA chapter, with fragments in the matching
  steps (#507, #508).
- Book: every figure and animation reviewed so that it reads without its
  caption (keys, labels, guides for derived values) (#507).
- The README and documentation home-page GIFs and the landing-page video
  are regenerated from the book animations by a committed script,
  `docs/src/assets/gifs/make_gifs.sh` (#508).

## 0.18.6

Documentation-only release: no changes to the package code.

### Documentation

- Restyled landing page at <https://topopt.dev/>: a shorter description,
  call-to-action buttons, icon cards for the documentation, tutorials, theory
  book and source code, dark mode, and the SIMP animation as a small looping
  video (about 60 KB instead of a 1.6 MB GIF) with an instant first-frame
  placeholder.
- Book: clicking outside the **Cite** or **Feedback** dialog closes it.
- Book preface: the arrows in the topology optimization loop figure meet
  their boxes, and the legend and caption say solid arrows include the
  design update.

## 0.18.5

Documentation-only release: no changes to the package code.

### Documentation

- New landing page at <https://topopt.dev/>: a short overview, a version
  selector, and links to the documentation, tutorials and theory book of the
  chosen version. The docs home page intro is trimmed to point there.
- The documentation version menu lists the current releases again (it had
  stopped at v0.11).
- Released book and tutorial pages have a **Feedback** button (next to
  **Cite** in the book). It explains how to report a problem or suggest an
  edit with the **Review** button on the development version, and opens the
  same page there.

## 0.18.4

Documentation-only release: no changes to the package code.

### Documentation

- Theory book, figures and animations reviewed so that each one reads
  without its caption:
  - every symbol, colour and line style is keyed or labelled in the figure;
  - axis labels never sit on their tick labels;
  - animations change one region at a time, and readouts update after the
    motion stops;
  - each video's poster (its final frame) shows the point of the animation.
- Video controls sit below the video and nothing is drawn over its content.
- The design-representation discussion mentions isogeometric analysis and
  says how it differs from density, level-set and feature-mapping methods;
  it is out of scope for the book for now.

## 0.18.3

### New features

- Filters of the literature behind one switch per family (Sigmund 2007
  catalogue). `DensityFilterFun` and `SensFilterFun` take
  `kernel = :two_stage` (default, unchanged), `:cone` (the 88-line filter),
  `:gaussian`, `:constant` or `:helmholtz` (the PDE filter of Lazarov &
  Sigmund 2011, applied with a sparse Cholesky factorization).
  `SensFilterFun` also takes `scheme = :plain` (default), `:sigmund`,
  `:sigmund_volume`, `:borrvall` or `:bilateral`, with the design-dependent
  `gradient!(out, filter, dy, x)`.
- New nonlinear filters: `MorphologyFilterFun` (dilate, erode, open, close,
  close-open, open-close, and open/close mean) and
  `BilateralDensityFilterFun`, and the `ModifiedHeavisideProjectionFun`.
- `BESO` and `GESO` reject the design-dependent sensitivity schemes, which
  divide void-element sensitivities by ε on binary designs.

### Documentation

- New "Choosing a Filter" tutorial; the book's filters chapter has a new
  section and figure on the filter catalogue, computed with TopOpt.jl.
- Theory book:
  - Content relicensed under CC BY-NC 4.0; the code stays MIT.
  - Figure data are computed with TopOpt.jl instead of NumPy
    re-implementations: SIMP, BESO, heat, truss and β-projection figures.
  - New material:
    - a time-dependent FEA chapter;
    - FEM foundations: test functions, quadrature and convergence;
    - nonlinear FEA from the ground up;
    - first-principles derivations in the verification and dynamics chapters;
    - a buckling derivation;
    - a step-by-step account of CG;
    - a more nuanced discussion of choosing an optimizer.
  - New visuals:
    - a history timeline and gallery;
    - AD, eigenfrequency, manufacturability and feature-mapping figures;
    - house-style diagrams redrawn in Manim.
  - Figure math is typeset with LaTeX. Figure text never goes below 16 pt
    and stays inside its boxes. Storyboard figures are rendered at higher
    resolution.
  - Reader interface:
    - a pinned title bar;
    - chapter contents hidden by default;
    - sharper widgets with MathJax;
    - smaller videos with reduced-motion support;
    - a link from the stable site to the dev site for suggesting edits.

## 0.18.2

No changes to the package code; this release publishes the updated stable
documentation site, including the 0.18.1 analytics and documentation updates.

### Documentation

- Documentation, tutorials, and the theory book include search engine
  metadata: canonical URLs, descriptions, social preview cards, favicons, and
  structured data. The site publishes `robots.txt` and `sitemap.xml` on
  topopt.dev.

### Infrastructure

- Deploy jobs check the assembled site result explicitly, so release tag
  pushes deploy stable documentation even when preview-only jobs are skipped.

## 0.18.1

No changes to the package code; this release republishes the stable
documentation and book.

### Documentation

- Book: the Mathematical Background chapter now opens with a short table of
  the basic symbols; the full table of reused symbols and the sign conventions
  moved to a new Notation page, linked from every chapter's Notation table.
- Book: terms and acronyms that were used before the chapter that explains
  them are now explained where they first appear, and the level-set sections
  of Filters and Projections and Other Algorithms have first-reading skip
  notes.

### Infrastructure

- PR documentation previews are removed from `gh-pages` when the PR closes
  (new `Preview Cleanup` workflow, also runnable by hand).
- Documentation, tutorials, and the theory book include Umami analytics on
  topopt.dev.

## 0.18.0

This is a breaking release.

### Breaking

- Level-set keyword names now say what they measure:
  - `band_width` (OpenLSTO drivers, `LevelSet.compliance_minimization`,
    `LevelSet.stress_minimization`) is now `narrow_band_cells`, the integer
    narrow-band width in grid cells. The 3D OpenLSTO keyword and field
    `narrow_band_width` is renamed to `narrow_band_cells` as well.
  - `bandwidth` (`LevelSetAreaFractionsFun`, `SignedDistanceDensityMap`) is now
    `interface_width`, the physical width `b` of the smooth Heaviside; the
    field `LevelSetAreaFractionsFun.bandwidth` is now `interface_width`.
- `TieBeam` constrains the top of the column with a roller (`u_y = 0` on the
  `"toproller"` facet set) again, as in the original benchmark and the
  docstring diagram. The condition had been dropped in 0.17; results for
  `TieBeam` change.
- The capsule feature map `PillFeatureMapping` (added after 0.17.4, never
  released) is named `CapsuleDensityMap`, and its keyword `transition` is now
  `interface_width`, matching `SignedDistanceDensityMap`.

### Added

**Nonlinear mechanics**

- Hyperelastic materials: `StVenantKirchhoff`, `NeoHookean`, `MooneyRivlin`,
  `Yeoh` and `ArrudaBoyce` (subtypes of `AbstractHyperelasticModel`) and the
  bar model `TrussStVenantKirchhoff`, with analytic `strain_energy_density`,
  `first_piola_stress` and `material_tangent`; `PlaneStressHyperelastic(model)`
  for finite-strain plane stress.
- `J2DeformationPlasticity` (J2 deformation-theory plasticity with linear
  hardening) and `HyperelasticDamage` (exponential-softening damage around any
  hyperelastic model), both as total-strain potentials for monotonic loading.
- `NonlinearFEASolver`: total-Lagrangian finite-strain equilibrium for
  continua and trusses with Newton line search, adaptive load stepping,
  springs and body loads (`solve_nonlinear!`, `solve_tangent!`,
  `tangent_matrix`, `NonlinearSolveRecord`); opt-in
  `StrainEnergyInterpolation` (Wang et al. 2014) for low-density elements.
  `ElasticityProblem` supports accept prescribed values.
- Differentiable responses at the nonlinear equilibrium:
  `NonlinearDisplacementFun` (also via `DisplacementFun(nonlinear_solver)`),
  `NonlinearComplianceFun`, the compliant-mechanism objective
  `OutputDisplacementFun`, nonlinear stresses (`stress_measure`,
  `NonlinearStressTensorFun`, `NonlinearVonMisesStressFun`,
  `NonlinearStressPNormFun`, and `NonlinearTrussStressFun` via
  `TrussStressFun(nonlinear_solver)`).
- Nonlinear SAND building blocks: `ElementResidualFun`, `ElementTangentFun`,
  `AssembleResidualFun`, `AssembleTangentFun`, `NonlinearResidualFun`,
  `NonlinearTangentFun` and `NonlinearSANDProblem` (`sand_residual`,
  `sand_tangent`, `expand_state`).
- Stability: `NonlinearStabilityFun`, `SANDStabilityFun`,
  `TangentStabilityFun`, `stability_diagnostics`, `TrussMemberBucklingFun`,
  and limit-point constraints with `nonlinear_critical_load`,
  `NonlinearCriticalLoadResult` and `NonlinearCriticalLoadFun` (analytic fold
  sensitivity).
- A compliant force-inverter benchmark built from these functions.

**Other physics and responses**

- `EigenfrequencyFun` and `element_mass_matrices`: eigenfrequency
  objectives and constraints with consistent mass matrices.
- Robin (convection) boundary conditions for heat conduction
  (`assemble_convection_matrix`, `getconvectiondict`).
- `ThresholdProjectionFun(beta, eta)`, the tanh threshold projection with a
  movable threshold, for continuation and robust formulations.
- `PerimeterFun` (differentiable perimeter regularization),
  `SymmetricDensityRepresentation` (mirror symmetry of the design), and the
  design diagnostics `grayness` and `checkerboard_measure`.

**Design representations**

- `BSplineDensityMap`: density in B-spline space (Qian 2013). The design
  variables are the coefficients of a tensor-product uniform B-spline field of
  any degree over the mesh, and each cell's density is the field at its
  centroid; the knot spacing and degree act as a built-in density filter. 2D
  and 3D, with domain masks, `bspline_control_points` and `bspline_field`.
- `CapsuleDensityMap`: feature mapping with capsules (two end points and a
  radius per feature), with `feature_variable_bounds` and
  `DensityRepresentation(rep)`.
- `MorphableComponentDensityMap`: the moving morphable components (MMC) method
  of Guo et al. (2014) with the ersatz material model of the MMC2d/MMC3d codes
  (Du et al. 2022), in 2D (bars, `[x0, y0, L, t1, t2, θ]`) and 3D (rounded
  cuboids, `[x0, y0, z0, L1, L2, L3, α, β, γ]`), chosen from the problem's
  dimension; `void = true` gives moving morphable voids (MMV). With
  `initial_components`, `component_tdfs`, `nodal_tdf`, `feature_variable_bounds`
  and `DensityRepresentation` support.

**Level sets**

- `OpenLSTO.compliance_minimization` takes a `callback` keyword, called as
  `callback(level_set, iteration)` after every boundary update, so the moving
  boundary can be recorded or animated without re-running the optimization.

**Documentation**

- Theory book: new Mathematical Background, Automatic Differentiation,
  Nonlinear Mechanics, Eigenfrequency, Manufacturability, and History and
  Homogenization chapters; the stress chapter split into theory and
  sensitivities/implementation; the TOBS chapter recomputed from TopOpt.jl
  runs; a Feature Mapping part (capsules, MMC/MMV in
  2D and 3D, densities, level sets and features compared); a section on
  B-spline spaces as built-in filters; chapters reordered into seven parts
  with a chapter-dependency map; computed figures, animations and interactive
  widgets throughout, after a learner review of every chapter.
- Tutorials: hyperelasticity and finite-strain plane stress, nonlinear
  mechanics and the compliant inverter, nonlinear stress constraints,
  nonlinear SAND and stability, eigenfrequency, heat convection,
  manufacturability, feature mapping with capsules, moving morphable
  components and voids, and topology optimization in B-spline space.
- A revamped README and documentation home page.

### Changed

- `Arpack` is a new dependency, used for sparse generalized eigenproblems in
  the nonlinear stability functions.
- The OpenLSTO Swiss-cheese initialisation error now names the minimum mesh
  size (75×75) and explains how to pass `holes` instead.

### Fixed

- Rebuilding the load vector with `assemble_K=false, assemble_f=true` now
  applies the boundary conditions and reuses the assembled matrix and
  preconditioner.
- The matrix-free thermal adjoint initializes its diagonal preconditioner from
  the cached element diagonal instead of the empty global matrix.
- Convection with mean-diagonal and custom right-hand-side boundary
  conditions.

## 0.17.4

### Added

- Added docs-only CI change detection: changes limited to the documentation,
  tutorials, or theory book skip package tests and build only the affected
  documentation component; shared bibliography changes rebuild all three.
- Added an optional, label-gated macOS smoke test; Windows smoke remains
  required.

### Changed

- The theory book title now wraps in the sidebar table of contents instead of
  forcing a single wide line, and the Cite button sits in the bottom-right
  corner.
- Removed the outdated "still under development" note from the documentation
  landing page.
- JET, OpenLSTO, and ParaLeSTO workflows skip docs-only changes, and the
  formatter check runs only when Julia files change.

### Fixed

- Stable documentation deployment is no longer blocked by a cancelled or
  failing macOS smoke job.
- Inline HTML links in the documentation pages are now proper Markdown links
  instead of rendering as literal tags.

## 0.17.3

### Added

- Added automatic branch/release display and PR gating to the Tahrir review
  window: PR creation from a non-default branch or release page asks the
  reviewer to switch to the default branch first.
- Tahrir PR creation now merges reviewer edits with the latest base-branch
  content, syncs forks with upstream, and reports conflicts instead of
  overwriting newer changes.
- Tutorials now include the same local review fallback and review source
  metadata as the theory book.

### Changed

- Moved the theory book disclaimer into the Cite popup and added a close
  button; restyled the Cite popup after the Tahrir window.
- The book Cite button now shows the release version and appears only in
  release builds; review UI remains limited to dev and PR builds.

### Fixed

- Fixed TeX math rendering in ipynb previews by protecting math spans from
  Markdown escaping so matrices and standalone `=` lines render correctly.

## 0.17.2

### Added

- Added static Manim illustrations across the theory book, plus controlled MP4
  animations with poster frames, looping player controls, and a four-second hold
  on the final frame.
- Added responsive controls for the floating table of contents and horizontal
  scrolling for wide tables, and made the book's Review button fall back to
  local editing and issue-reporting links when Tahrir artifacts are unavailable.

### Changed

- Updated citation guidance in README and citation metadata to cite the
  software archive together with the two TopOpt.jl conference papers.
- Replaced the theory book's Mermaid diagrams with static figures so rendered
  previews and CI builds do not depend on browser rasterization.

### Fixed

- Fixed Tahrir review previews for book chapters that reference relative
  figures, and hardened the book preview CI job against orphaned Quarto
  processes and timeouts.

## 0.17.1

### Fixed

- Widened the docs and tutorial environments to accept TopOpt 0.17 and fixed
  the stress theory cross-reference so the documentation build completes.
- Fixed the README DOI badge by using a static Shields.io badge, because the
  Zenodo badge endpoint returns 403 to automated image fetches.

### Changed

- Stable documentation is also published under immutable versioned paths
  (`https://topopt.dev/vX.Y.Z/`), and book/chapter citation URLs now point to
  the versioned book path.
- Removed the superseded `STRESS_CONSTRAINED_TO.md` notes and refreshed the
  agent/instruction documentation for current architecture and release flow.

## 0.17.0

### Breaking changes

- Removed the unused `Einsum` dependency (#365). Code that relied on TopOpt's
  transitive `Einsum` dependency must declare it directly.

### Added

- Added plane-stress and plane-strain support across continuum problem types,
  stiffness assembly, stress tensors, and buckling stiffness (#369).
- Added `LinearPenaltyFun` and `StressPNormFun` (#369).
- Added canonical `ElasticityProblem` construction with support/load
  specifications, optional domain masks, and `LBeam` support for conforming
  `mesh=:lshape` and masked `mesh=:rectangle` grids (#369).
- Added `AbstractDesignRepresentation`, `DensityRepresentation`, and
  `TopOpt.LevelSet.LevelSetRepresentation`, with mask-aware `VolumeFun`, so
  density-based and level-set formulations share the same problems, FEA,
  objectives, constraints, and optimizer composition (#369).
- Added the `TopOpt.LevelSet` module with `LevelSetAreaFractionsFun`,
  `SignedDistanceDensityMap`, signed-distance initialization, grid permutation
  helpers, shared-FEA 2D/3D boundary-evolution drivers, and
  `:gauss_least_squares` and `:local_perturbation` sensitivity mappings (#369).
- Made `BESO` and `GESO` accept element-density design representations and
  respect domain masks (#369).
- `CGMatrixFreeSolver` now skips global stiffness assembly for the default
  identity and `DiagonalPreconditioner` paths, assembling only loads and
  matrix-free boundary conditions. Matrix-free element operators are cached
  and `mul!` is allocation-free after setup (#365).
- `MeanComplianceFun` supports nonzero penalized element body loads for exact
  mean compliance and rejects unsupported body-load estimator combinations
  instead of returning inconsistent gradients (#365).
- Added extensive regression and branch coverage tests across FEA, functions,
  filters, algorithms, OpenLSTO, extensions, and the new level-set and
  design-representation APIs (#365, #369, #371).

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
- Resolved TopOpt-owned JET inference errors in type allocation, element-matrix
  diagonal dispatch, INP set parsing, and Hadamard/coordinate helpers (#371).
- Fixed level-set integration caveats and expanded 2D/3D level-set, shared
  driver, design-representation, and OpenLSTO parity coverage (#369).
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
- Documentation and tutorials now pass the Documenter build and all Quarto
  tutorial execution jobs after fixing matrix filter gradients and docstrings
  (#365).
- Expanded the theory book with the complete topology-optimization curriculum,
  level-set theory, FEA and verification chapters, worked optimizer
  derivations, glossary, and tutorial cross-links (#370, #372).
- Moved documentation to `https://topopt.dev`, integrated Tahrir review
  manifests and the hosted gateway for the book and tutorials, and added
  citation metadata, how-to-cite guidance, and Zenodo release policy (#373,
  #374).
- Updated the TOBS tutorial for `TOBSAlg` with an RHS bound and
  NonconvexTOBS 0.4 (#368).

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
