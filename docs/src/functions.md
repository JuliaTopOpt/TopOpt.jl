# Differentiable functions

All the following functions are defined in a differentiable way and you can use them in the objectives or constraints in topology optimization formulation. In `TopOpt.jl`, you can build arbitrarily complex objective and constraint functions using the following building blocks as lego pieces chaining them in any arbitrary way. The gradient and jacobian of the aggregate Julia function defined is then obtained using [automatic differentiation](https://www.youtube.com/watch?v=UqymrMG-Qi4). Beside the following specific functions, arbitrary differentiable Julia functions such as `LinearAlgebra.norm` and `StatsFuns.logsumexp` are also supported which can for example be used in aggregating constraints.

## Naming convention

Every differentiable callable struct type uses a `Fun` suffix in its name (e.g. `VolumeFun`, `ComplianceFun`, `DensityFilterFun`, `PowerPenaltyFun`). This distinguishes them from plotting types in Makie.jl (such as `Makie.Volume`) and avoids name collisions when both `TopOpt` and a Makie backend are loaded in the same session.

## Design variable inputs

Unless noted otherwise, functions that depend on the design take a
`PseudoDensities` wrapper around the design vector, e.g.
`PseudoDensities(x)`. `PseudoDensities` tracks whether the design has been
interpolated, penalized, and filtered through its type parameters, and filters
and penalties compose with it. For example, when the analysis uses a density
filter, call the objective as `comp(filter(PseudoDensities(x)))`.

## Structural response functions

Four functions evaluate the same structural equilibrium but return different
quantities. They are not interchangeable:

| Function | Return value | Solver and assumptions | Meaning |
|---|---|---|---|
| `ComplianceFun(solver)` | scalar `c(x)` | linear `GenericFEASolver` on `StiffnessTopOptProblem`; homogeneous Dirichlet BCs | Total external work `c(x) = f_extᵀ u(x) = u(x)ᵀ K(x) u(x)` (element form `Σ_e ρ_e u_eᵀ K_e u_e`). Minimizing it maximizes stiffness. |
| `NonlinearComplianceFun(solver)` | scalar `J(x)` | `NonlinearFEASolver` | Finite-deformation external work at equilibrium `J(x) = f_ext(x)ᵀ u*(x)`, including dead loads and penalized body loads at the current load factor. At small strains it approaches `c(x)`; it is the nonlinear stiffness objective. |
| `DisplacementFun(solver)` | vector `u(x)` in a `DisplacementResult` | linear `GenericFEASolver`; for a `NonlinearFEASolver`, returns `NonlinearDisplacementFun` | Full nodal displacement vector `u(x)` from the equilibrium solve. It is a vector-valued response used to build stresses, buckling matrices, and arbitrary differentiable functions of `u`; it is not itself a scalar compliance objective. |
| `OutputDisplacementFun(solver; output_dofs, output_weights=nothing, sign=-1, scale=1)` | scalar `J(x)` | either linear or nonlinear solver | Selected weighted output displacement `J(x) = sign/scale * Σ_i output_weights[i] * u[output_dofs[i]](x)`. With default `sign=-1`, minimizing `J` maximizes the weighted output displacement. This is the compliant-mechanism objective, not compliance. |

In particular, "compliant" in **compliant mechanism** refers to elastic
deformation that transmits motion; it does not mean minimizing compliance.
`ComplianceFun` rewards stiffness (small displacement under the applied load)
and can be a poor design for motion transmission. `OutputDisplacementFun`
rewards a selected output component even when the structure is flexible and
its total compliance is large; the output motion can even be opposite to the
input load (a displacement inverter). The volume constraint, input load,
supports, and optional input/output springs belong to the problem or solver
setup, not to the objective function.

## Design representations

A design representation maps an optimizer's design variables to a full
`PseudoDensities` element-density field, so the same objectives, constraints,
and optimizer machinery work for element-density and level-set formulations:

- `DensityRepresentation(problem)` — element densities are the design
  variables; excluded cells from `getdomainmask(problem)` are held at zero
  density with zero gradient.
- `SymmetricDensityRepresentation(problem; axes)` — inspired by openCFS's
  symmetry constraints, design variables are cell orbits under reflections
  across the mesh bounding-box midplane(s); excluded cells from the mask are
  held at zero density with zero gradient.
- `BSplineDensityMap(problem; degree=2, spans)` — the coefficients of a
  tensor-product B-spline field over the mesh's bounding box are the design
  variables (Qian 2013), and each cell's density is the field at its centroid,
  `ρ = N c` with a constant sparse matrix `N`. The basis functions are
  nonnegative and sum to one, so coefficients in `[0, 1]` give densities in
  `[0, 1]`. Each basis function spans `degree + 1` knot intervals, so the
  B-spline space acts as a built-in density filter: fewer `spans` or a higher
  `degree` give smoother designs with thicker members, without a separate
  filter. 2D and 3D; `bspline_control_points(rep)` gives the coefficient
  locations and `bspline_field(rep, c, x)` evaluates the field anywhere.
- `TopOpt.LevelSet.SignedDistanceDensityMap(problem; interface_width)` — nodal
  signed-distance values are the design variables and map differentiably to
  element area fractions, with the same domain-mask behavior.
- `CapsuleDensityMap(problem; nfeatures, interface_width)` — capsule/pill geometry
  variables (two endpoints and a radius per feature, plus an optional existence
  variable `alpha`) map differentiably to element densities through a smooth
  boundary transition and `:max` or `:pnorm` overlap combination. The variable
  layout is `[P..., Q..., r]`, or `[P..., Q..., r, a]` when `alpha=true`.
  `feature_variable_bounds(rep)` returns optimizer bounds in that layout.
  This capsule feature-mapping formulation is inspired by openCFS's
  `FeatureMappingDesign`, reimplemented on TopOpt's design-representation API.
- `MorphableComponentDensityMap(problem; ncomponents, void=false)` — moving
  morphable components (MMC) or, with `void=true`, moving morphable voids
  (MMV). Each component is a bar in 2D (`[x0, y0, L, t1, t2, θ]`) or a
  rounded cuboid in 3D (`[x0, y0, z0, L1, L2, L3, α, β, γ]`), chosen from the
  problem's dimension. The component topology description functions are
  united by a Kreisselmeier–Steinhauser function and mapped to element
  densities by a smoothed Heaviside of half-width `interface_width` at the
  nodes, averaged over each cell. `initial_components(rep; grid, half_length,
  half_width, angle)` builds the crossing-pair start layout of the MMC codes,
  and `component_tdfs`/`nodal_tdf` return the nodal topology description
  functions.

For truss problems (`TrussProblem`) the design variables are the member
cross-sectional areas of the ground structure, scaled to `[0, 1]` and passed to
the solver like element densities; level-set and feature maps apply to
continuum problems only.

All feature maps follow the conventions of `SignedDistanceDensityMap`: the
spatial dimension comes from the problem, `interface_width` sets the width of
the smooth boundary, an `initial_*` helper builds a start design, and
`DensityRepresentation(rep)` converts to element densities.

`design_dimension(rep)` returns the number of design variables. Compose a
representation with any `AbstractFunction` by calling it on a design vector:
`obj = x -> comp(rep(x))`, `constr = x -> vol(rep(x)) - V_max`.
`DensityRepresentation(rep)` converts any representation to an equivalent
element-density representation preserving its problem and domain mask; a
`DensityRepresentation` is returned unchanged.

```julia
rep = CapsuleDensityMap(problem; nfeatures=2, interface_width=0.5, alpha=true)
lower, upper = feature_variable_bounds(rep)
rho = rep(0.5 .* (lower .+ upper))
```

## Density filter
  - **Function name**: `DensityFilterFun`
  - **Description**: Density checkerboard filter with radius `rmin`. Each element's filtered density is a weighted average of neighboring element densities using the BESO weights `max(rmin - dist, 0)`. Implemented as a differentiable sparse linear operator.
  - **Input(s)**: Unfiltered design wrapped as `x::PseudoDensities`
  - **Output**: Filtered design wrapped as `PseudoDensities{I,P,true}`; the filtered vector is `y.x`
  - **Constructor example**: `flt = DensityFilterFun(solver; rmin = 3.0)`
  - **Usage example**: `y = flt(PseudoDensities(x))`

## Sensitivity filter
  - **Function name**: `SensFilterFun`
  - **Description**: Sensitivity checkerboard filter with radius `rmin`. The forward call returns the design unchanged; the filter is applied in the reverse-mode AD pullback, so it smooths the gradient with respect to the design without changing function values.
  - **Input(s)**: Design wrapped as `x::PseudoDensities`
  - **Output**: The same design values wrapped as `PseudoDensities` (gradient is filtered in the backward pass)
  - **Constructor example**: `flt = SensFilterFun(solver; rmin = 3.0)`
  - **Usage example**: `y = flt(PseudoDensities(x))`

## Heaviside projection
  - **Function name**: `HeavisideProjectionFun`
  - **Description**: One-sided Heaviside projection with steepness `β`: `H_β(x) = 1 - exp(-β x) + x exp(-β)`. It fixes `H_β(0) = 0` and `H_β(1) = 1`; for large `β` it is asymmetric and maps most interior values toward 1. This is not the symmetric thresholded Heaviside projection. It works on plain arrays or `PseudoDensities`.
  - **Input(s)**: Design `x` (array or `PseudoDensities`)
  - **Output**: Projected design
  - **Constructor example**: `proj = HeavisideProjectionFun(5.0)`
  - **Usage example**: `y = proj(x)`

## Threshold projection
  - **Function name**: `ThresholdProjectionFun`
  - **Description**: Normalized tanh threshold projection of Wang, Lazarov and Sigmund (2011), `T_{β,η}(x) = (tanh(βη) + tanh(β(x-η))) / (tanh(βη) + tanh(β(1-η)))`. It maps `0` to `0` and `1` to `1`, and exposes the threshold `η` for eroded/dilated and robust formulations. `β` and `η` are mutable for continuation. Compose it with `ProjectedDensityFilterFun` or `ProjectedPenaltyFun`.
  - **Input(s)**: Design `x` (array or `PseudoDensities`)
  - **Output**: Projected design
  - **Constructor example**: `proj = ThresholdProjectionFun(8.0, 0.5)` or `ThresholdProjectionFun(; beta=8.0, eta=0.5)`
  - **Usage example**: `y = proj(x)`

## ComplianceFun
  - **Function name**: `ComplianceFun`
  - **Description**: Scalar linear compliance for a linear structural solver. It applies the penalty and interpolation, solves `K(x)u(x)=f`, and returns the total external work `c(x) = f_extᵀ u(x) = u(x)ᵀ K(x) u(x)`, including penalized body loads when present. With homogeneous Dirichlet BCs and density-independent loads this is twice the stored elastic strain energy; minimizing it maximizes stiffness. Only valid for `StiffnessTopOptProblem` with homogeneous Dirichlet boundary conditions; the constructor throws an `ArgumentError` for inhomogeneous prescribed displacements. For finite-deformation external work use `NonlinearComplianceFun`; for the compliant-mechanism objective use `OutputDisplacementFun`, which maximizes selected output displacement instead of minimizing compliance.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Compliance value `comp::Real`
  - **Constructor example**: `compf = ComplianceFun(solver)`
  - **Usage example**: `comp = compf(PseudoDensities(x))`

## VolumeFun
  - **Function name**: `VolumeFun`
  - **Description**: Volume or volume fraction function depending on the value of the parameter `fraction` (default is `true`). When the problem has a domain mask (`getdomainmask(problem)`), excluded cells are omitted from the volume and the denominator, so volume fractions are relative to the active design domain.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Volume or volume fraction `vol::Real`
  - **Constructor example**: `volf = VolumeFun(solver)`
  - **Usage example**: `vol = volf(PseudoDensities(x))`

## Symmetric density representation
  - **Representation name**: `SymmetricDensityRepresentation`
  - **Description**: Symmetry-constrained element-density representation inspired by openCFS's symmetry handling, implemented natively as a TopOpt design representation. Design variables are cell orbits under reflection across the domain bounding-box midplane along each requested axis; multiple axes combine into multi-fold symmetry (for example `axes=(1, 2)` gives four-fold symmetry in 2D). Each cell centroid is matched to its mirror partner(s), and a missing or ambiguous partner throws an `ArgumentError`. Excluded cells from the domain mask are held at zero density and receive zero gradient in the reverse-mode pullback, which sums cotangents over the active cells of each orbit.
  - **Input(s)**: Design vector with length `design_dimension(rep)` (one value per cell orbit)
  - **Output**: `PseudoDensities` in Ferrite cell order
  - **Constructor example**: `rep = SymmetricDensityRepresentation(problem; axes=(1, 2))`
  - **Usage example**: `ρ = rep(x)` and `obj = x -> vol(rep(x))`

## Perimeter regularization
  - **Function name**: `PerimeterFun`
  - **Description**: Differentiable discrete total-variation perimeter over shared cell facets, inspired by openCFS's perimeter-based manufacturability regularization and implemented natively on TopOpt's Ferrite grids and `AbstractFunction` API. Each shared interior facet contributes its measure (edge length in 2D, area in 3D) times `φ(ρ_i - ρ_j)` with the smooth absolute value `φ(d) = sqrt(d^2 + eps^2) - eps` and derivative `d / sqrt(d^2 + eps^2)`. With `normalize=true` (default), the sum is divided by the total weight of the counted interior facets so uniform fields give zero and values are weighted mean jumps; with `normalize=false` the raw weighted sum is returned. Facets incident to cells excluded by the domain mask are omitted from both the value and gradient.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Scalar perimeter value `::Real`
  - **Constructor example**: `perim = PerimeterFun(solver; eps=1e-3, normalize=true)`
  - **Usage example**: `P = perim(PseudoDensities(x))`

## Manufacturability diagnostics
  - **Function name**: `grayness`
  - **Description**: Normalized average grayness diagnostic `mean(4 * t * (1 - t))` with `t = (x - lower) / (upper - lower)`, in the spirit of openCFS's grayness diagnostics. Binary fields have grayness zero and a uniform midpoint field has grayness one. Accepts plain arrays and `PseudoDensities`.
  - **Input(s)**: Density array or `PseudoDensities`, with optional `lower` and `upper` bounds
  - **Output**: Grayness value `::Real`
  - **Usage example**: `g = grayness(PseudoDensities(x))`
  - **Function name**: `checkerboard_measure`
  - **Description**: openCFS-style interior neighbor checkerboard measure. For every interior matrix entry, an isolated peak contributes `s = max(0, v - max(l, r), v - max(t, b))` when `s > tol` and `s > w`, and an isolated valley contributes `w = max(0, min(l, r) - v, min(t, b) - v)` when `w > tol` and `w >= s`; the sum is divided by the number of interior entries. The problem overload accepts a cell density vector on a 2D `RectilinearGrid` problem, maps cells to a matrix with one row per y-cell and one column per x-cell, and fails fast for non-rectilinear or non-2D grids.
  - **Input(s)**: Density matrix, or a 2D `RectilinearGrid` problem and a plain vector or `PseudoDensities`
  - **Output**: Checkerboard measure `::Real`
  - **Usage example**: `c = checkerboard_measure(problem, x; tol=0.1)`

## Nodal displacements
  - **Function name**: `DisplacementFun`
  - **Description**: Differentiable vector-valued nodal displacement response. Solves the FEA system and returns a `DisplacementResult` wrapping the full nodal displacement vector `u(x)` (one entry per DOF). For a `NonlinearFEASolver`, `DisplacementFun(solver)` returns `NonlinearDisplacementFun`, which solves the nonlinear equilibrium. It is a response used to set displacement constraints, compute stresses and buckling matrices, or build arbitrary differentiable functions of `u`; it is not itself a scalar compliance objective. Use `OutputDisplacementFun` for a scalar weighted output displacement, or `ComplianceFun`/`NonlinearComplianceFun` for scalar compliance. The linear adjoint supports homogeneous and inhomogeneous Dirichlet boundary conditions.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: `DisplacementResult` (array-like; access the underlying vector with `u.u`)
  - **Constructor example**: `disp = DisplacementFun(solver)`
  - **Usage example**: `u = disp(PseudoDensities(x))`

## Nodal temperature
  - **Function name**: `TemperatureFun`
  - **Description**: Nodal temperature function for heat-conduction problems. Solves the thermal FEA system and returns the temperature at every node, analogous to `DisplacementFun` for linear elasticity. Works with homogeneous and inhomogeneous (prescribed) temperature boundary conditions.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Nodal temperature `T::TemperatureResult` (array-like; access the underlying vector with `T.data`)
  - **Constructor example**: `tf = TemperatureFun(solver)`
  - **Usage example**: `T = tf(PseudoDensities(x))`

## Cell-averaged temperature
  - **Function name**: `cell_temperature`
  - **Description**: Averages a nodal temperature field over each cell's nodes to produce a per-cell temperature vector, suitable for coloring a heat-problem visualization with `visualize(problem; cell_colors=...)`.
  - **Input(s)**: A `TemperatureResult` (or plain vector) and a `HeatTransferTopOptProblem`
  - **Output**: Per-cell temperature `::Vector{<:Real}`
  - **Usage example**: `cellT = cell_temperature(T, problem)`

## Element-wise microscopic stress tensor
  - **Function name**: `StressTensorFun`
  - **Description**: A function computing the element-wise microscopic stress tensor which is useful in stress-constrained optimization and machine learning for topology optimization. The microscopic stress tensor uses the base Young's modulus to compute the stiffness tensor and calculate the stress tensor from the strain tensor. For 2D problems the constitutive law follows `getplanestress(problem)`: plane strain gives a 3×3 tensor with nonzero `σzz`, while plane stress sets `σzz = 0`.
  - **Input(s)**: Nodal displacements as `u::DisplacementResult`, computed by `DisplacementFun`
  - **Output**: Element-wise microscopic stress tensor `σ::Vector{<:Matrix{<:Real}}`. This is a vector of symmetric 3×3 matrices, one matrix for each element.
  - **Constructor example**: `σf = StressTensorFun(solver)`
  - **Usage example**: `σ = σf(disp(PseudoDensities(x)))`

## Element-wise microscopic von Mises stress
  - **Function name**: `von_mises_stress_function`
  - **Description**: A function which applies the penalty and interpolation, solves the finite element analysis, and computes the microscopic von Mises stress value for each element. The microscopic von Mises stress uses the base Young's modulus to compute the stiffness tensor and calculate the stress tensor from the strain tensor. With the keyword `stress_exponent = q > 0` (e.g. `q = 0.5`), the relaxed stress `σ̃_e = ρ_e^q σ_e` is returned instead, which vanishes at zero density and thereby removes the stress-singularity problem (Le et al., 2010; Bruggi, 2008).
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Element-wise von Mises stress values `σv::Vector{<:Real}`
  - **Constructor example**: `σvf = von_mises_stress_function(solver; stress_exponent=0.5)`
  - **Usage example**: `σv = σvf(PseudoDensities(x))`

## p-norm von Mises stress aggregation
  - **Function name**: `StressPNormFun`
  - **Description**: Differentiable p-norm aggregation of element von Mises stress, `J = (Σ_e (ρ_e^q σ_vm,e)^p)^(1/p)`, where `q = weight_exponent`. The design `ρ` enters as element weights, with `area_threshold` omitting elements with `ρ_e ≤ area_threshold`. Works for 2D and 3D stiffness problems. With `p = 6`, `weight_exponent = 1`, and `area_threshold = 0.1`, it reproduces OpenLSTO's p-norm stress objective on the same area fractions. It uses the adjoint of `DisplacementFun` and the element stress maps of `StressTensorFun`. Malformed parameters (`p ≤ 0`, negative `weight_exponent`, negative `area_threshold`) throw an `ArgumentError`.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Scalar p-norm stress `J::Real`
  - **Constructor example**: `spf = StressPNormFun(solver; p=6.0, weight_exponent=1.0, area_threshold=0.1)`
  - **Usage example**: `J = spf(PseudoDensities(x))`

## ε-relaxed stress constraints
  - **Function name**: `epsilon_relaxed`
  - **Description**: Element-wise ε-relaxed stress constraint values `g_e = ρ_e (σ_e / σ_lim - 1) - ε` (each must be ≤ 0), the relaxation of Cheng & Guo (1997) and Duysinx & Bendsøe (1998) that makes singular optima reachable by gradient-based optimizers. Pass the raw (filtered) densities as `ρ`; the values are signed, so aggregate them with a signed-safe smooth maximum such as `logsumexp(γ .* g) / γ` (KS function), not a p-norm.
  - **Input(s)**: element stresses `σv`, densities `ρ`, stress limit `σlim`, relaxation `ε`
  - **Output**: Constraint values `g::Vector{<:Real}`, one per element
  - **Usage example**: `g = epsilon_relaxed(σv, x̃, σlim, 0.1)`

See [Stress Constraints](https://topopt.dev/stable/book/07-stress.html) in the theory book for a review
of stress-constrained topology optimization (singularity, relaxation,
aggregation) and how these functions fit into it.

## Buckling-constrained optimization

The following functions are building blocks for buckling-constrained topology
optimization. The workflow is:

1. Use `DisplacementFun` to solve for `u` (a `DisplacementResult`) under the current design.
2. Use `ElementKFun` to compute per-element stiffness matrices `Kes` from the
   design (`Kes = kesf(PseudoDensities(x))`), then `AssembleKFun` to assemble them into the global stiffness matrix
   `K`. Apply Dirichlet BCs with `apply_boundary_with_meandiag!` (preserves
   non-singularity).
3. Use `TrussElementKσFun` (truss) or `ContinuumElementKσFun` (continuum) to compute per-element
   geometric stiffness matrices `Kσs` from `u` and the design, then `AssembleKFun`
   to assemble them into `Kσ`. Apply Dirichlet BCs with
   `apply_boundary_with_zerodiag!`. The non-differentiable helpers `get_Kσs`
   and `buckling` in `TopOptProblems` provide the same continuum computation
   for analysis.
4. Form the combined matrix `K + c·Kσ` and enforce it as a semidefinite
   constraint (`K + c·Kσ ≽ 0`) via `Nonconvex.add_sd_constraint!` with
   `SDPBarrierAlg`. `c` is the buckling load multiplier.

See the buckling example for a complete
end-to-end demonstration.

## Element stiffness matrices
  - **Function name**: `ElementKFun`
  - **Description**: A function which computes the element stiffness matrices from the input design variables. The function applies the penalty and interpolation on inputs followed by computing the element stiffness matrices using a quadrature approximation of the discretized integral. This function is useful in buckling-constrained optimization.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Element-wise stiffness matrices `Kes::Vector{<:Matrix{<:Real}}`. This is a vector of symmetric positive (semi-)definite matrices, one matrix for each element.
  - **Constructor example**: `Kesf = ElementKFun(solver)`
  - **Usage example**: `Kes = Kesf(PseudoDensities(x))`

## Matrix assembly
  - **Function name**: `AssembleKFun`
  - **Description**: A function which assembles the element-wise matrices to a global sparse matrix. This function is useful in buckling-constrained optimization.
  - **Input(s)**: Element-wise matrices `Kes::Vector{<:Matrix{<:Real}}`. This is a vector of symmetric matrices, one matrix for each element.
  - **Output**: Global assembled sparse matrix `K::SparseMatrixCSC{<:Real}`.
  - **Constructor example**: `assemble = AssembleKFun(problem)`
  - **Usage example**: `K = assemble(Kes)`

## Applying Dirichlet boundary conditions with zeroing
  - **Function name**: `apply_boundary_with_zerodiag!`
  - **Description**: A function which zeroes out the columns and rows corresponding to degrees of freedom constrained by a Dirichlet boundary condition. This function is useful in buckling-constrained optimization. Mutates and returns the matrix.
  - **Input(s)**: Global assembled sparse matrix `Kin::SparseMatrixCSC{<:Real}` without boundary conditions applied.
  - **Output**: Global assembled sparse matrix with the boundary conditions applied (also mutates `Kin`).
  - **Constructor example**: NA
  - **Usage example**: `Kout = apply_boundary_with_zerodiag!(Kin, problem.ch)`

## Applying Dirichlet boundary conditions without causing singularity
  - **Function name**: `apply_boundary_with_meandiag!`
  - **Description**: A function which zeroes out the columns and rows corresponding to degrees of freedom constrained by a Dirichlet boundary condition followed by filling the zeroed diagonal entries with the mean diagonal. This function applies the boundary conditions while maintaining the non-singularity of the output matrix. Mutates and returns the matrix.
  - **Input(s)**: Global assembled sparse matrix `Kin::SparseMatrixCSC{<:Real}` without boundary conditions applied.
  - **Output**: Global assembled sparse matrix with the boundary conditions applied (also mutates `Kin`).
  - **Constructor example**: NA
  - **Usage example**: `Kout = apply_boundary_with_meandiag!(Kin, problem.ch)`

## Macroscopic truss element stress/geometric stiffness matrices
  - **Function name**: `TrussElementKσFun`
  - **Description**: A function which computes the element-wise stress/geometric stiffness matrices for truss domains. This is useful in buckling-constrained truss optimization.
  - **Input(s)**: (1) `u::DisplacementResult` computed by `DisplacementFun`, and (2) the filtered and optionally projected design wrapped as `ρ::PseudoDensities`; penalty and interpolation are applied internally.
  - **Output**: The macroscopic element-wise stress/geometric stiffness matrices, `Kσs::Vector{<:Matrix{<:Real}}`. This is a vector of symmetric matrices, one matrix for each element.
  - **Constructor example**: `Kσsf = TrussElementKσFun(problem, solver)`
  - **Usage example**: `u = disp(PseudoDensities(x)); Kσs = Kσsf(u, PseudoDensities(x))`

## Continuum element stress/geometric stiffness matrices
  - **Function name**: `ContinuumElementKσFun`
  - **Description**: A function which computes the element-wise geometric stiffness matrices for continuous (2D/3D) domains from the nodal displacements. The constitutive law matches the stiffness assembly (3D isotropic, plane strain in 2D), and each element matrix is scaled by its penalized density. Useful in buckling-constrained continuum optimization.
  - **Input(s)**: (1) `u::DisplacementResult` computed by `DisplacementFun`, and (2) the filtered and optionally projected design wrapped as `ρ::PseudoDensities`; penalty and interpolation are applied internally.
  - **Output**: Element-wise geometric stiffness matrices `Kσs::Vector{<:Matrix{<:Real}}`, one symmetric matrix per element.
  - **Constructor example**: `Kσsf = ContinuumElementKσFun(problem, solver)`
  - **Usage example**: `u = disp(PseudoDensities(x)); Kσs = Kσsf(u, PseudoDensities(x))`

## Neural network re-parameterization
  - **Function name**: `NeuralNetworkFun`
  - **Description**: A function which re-parameterizes the design in terms of a neural network's weights and biases. This requires loading `Flux` so that the `TopOptFluxExt` extension is active. The input to the neural network model is the coordinates of the centroid of an element. The output is the design variable associated with this element (from 0 to 1). The model is called once for each element in "prediction mode". When using the model in training however, the inputs to the training function will be the parameters of the model (to be optimized) and the elements' centroids' coordinates will be conditioned upon. The output of the training function will be a `PseudoDensities` wrapper around the vector of element-wise design variables which can be passed on to any of the above functions, e.g. `VolumeFun`, `DensityFilterFun`, etc. In the constructor example below, `nn` can be an almost arbitrary [`Flux.jl`](https://github.com/FluxML/Flux.jl) neural network model, `train_func` is what needs to be used to define the objective or constraints in the re-parameterized topology optimization formulation and `p0` is a vector of the neural network's initial weights and biases which can be used to initialize the optimization. The neural network `nn` used must be one that can take 2 (or 3) input coordinates in the first layer for 2D (or 3D) problems and returns a scalar between 0 and 1 from the last layer. In prediction mode, this model will be called on each element using the centroid's coordinates as the input to neural network's first layer to compute the element's design variable.
  - **Input(s)**: `train_func` below takes the vector of neural network weights and biases, `p::Vector{<:Real}`, as input.
  - **Output**: `train_func` below returns the element-wise design variables wrapped as `PseudoDensities`.
  - **Constructor example**:
  ```
  nn_model = NeuralNetworkFun(nn, problem)
  train_func = TrainFunctionFun(nn_model)
  p0 = nn_model.init_params
  ```
  - **Usage example**: `x = train_func(p)`

## Thermal compliance
  - **Function name**: `ThermalComplianceFun`
  - **Description**: Thermal compliance function for heat-conduction problems. Applies the penalty and interpolation, solves the heat-transfer FEA system, and calculates the thermal compliance `J = Qᵀ T`. `Q` includes non-penalized heat fluxes, concentrated heat sources, and fixed convective ambient boundary loads, and the system matrix includes the fixed convective boundary conductance. Used as the objective in heat-sink, heat-tree, and convection topology optimization.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Thermal compliance value `J::Real`
  - **Constructor example**: `comp = ThermalComplianceFun(solver)`
  - **Usage example**: `J = comp(PseudoDensities(x))`

## Eigenfrequency

- **Function name**: `EigenfrequencyFun`
- **Description**: Differentiable eigenfrequency objective for linear-elasticity problems, inspired by openCFS's eigenfrequency optimization. For a design `x`, it assembles the reduced stiffness and consistent mass matrices on the free DOFs, solves the generalized symmetric eigenproblem `Kff φ = λ Mff φ`, normalizes the selected mode shape so `φᵀ Mff φ = 1`, and returns the requested quantity: the eigenvalue `λ` (`quantity=:eigenvalue`), angular frequency `sqrt(λ)` (`:angular_frequency`, default), or cyclic frequency `sqrt(λ)/(2π)` (`:frequency`). The element mass matrices use the same interpolation and quadrature as stiffness and are built by `element_mass_matrices`; the mass material factor uses `mass_penalty` (default `LinearPenaltyFun`) and the base `mass_density`. The analytic gradient is propagated through a ChainRules `rrule`. Only homogeneous Dirichlet boundary conditions and a positive definite reduced mass matrix are supported; invalid modes, quantities, densities, or non-SPD mass matrices fail fast with `ArgumentError`.
- **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
- **Output**: Selected modal quantity `::Real`
- **Constructor example**: `eigf = EigenfrequencyFun(solver; mode=1, mass_penalty=PowerPenaltyFun(2.0), mass_density=1.0, quantity=:angular_frequency)`
- **Usage example**: `ω = eigf(PseudoDensities(x))`

## Multi-load mean compliance
  - **Function name**: `MeanComplianceFun`
  - **Description**: Mean compliance over multiple load cases. Wraps `ComplianceFun` for each load case and returns the average. Useful when a structure must be optimized against several load scenarios. Supported `method` values are `:exact`, `:exact_svd`, `:trace`/`:approx`, and `:approx_svd`/`:svd_trace`. The `sample_method=:hadamard` sampler requires `nv` to equal the number of sample-matrix rows (the number of load cases for `:trace`, or the SVD rank for `:approx_svd`) and that row count to be a power of two; other shapes throw an `ArgumentError`.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Mean compliance value `::Real`
  - **Constructor example**: `meancomp = MeanComplianceFun(problem, solver; method=:exact_svd)` where `problem` is a `MultiLoad`
  - **Usage example**: `J = meancomp(PseudoDensities(x))`

## Block compliance
  - **Function name**: `BlockComplianceFun`
  - **Description**: Per-load-case compliance vector for multi-load problems. Returns a vector of compliance values, one per load case, instead of the scalar mean. Useful when each load case has its own constraint. Supported `method` values are `:exact`, `:exact_svd`, and `:approx`; `:trace`, `:approx_svd`, and `:svd_trace` are approximate aliases.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Vector of compliance values `::Vector{<:Real}`
  - **Constructor example**: `blockcomp = BlockComplianceFun(problem, solver; method=:exact)` where `problem` is a `MultiLoad`
  - **Usage example**: `J = blockcomp(PseudoDensities(x))`

## Truss macroscopic stress
  - **Function name**: `TrussStressFun` / `NonlinearTrussStressFun`
  - **Description**: Element-wise macroscopic axial stress for truss problems. For a linear solver, `TrussStressFun` computes the small-strain axial stress from the solved nodal displacements and unpenalized member stiffness. For a `NonlinearFEASolver`, `TrussStressFun(solver)` returns `NonlinearTrussStressFun`, which evaluates the finite-deformation nominal (first Piola) stress `∂W/∂λ` with an adjoint gradient through the nonlinear equilibrium. Compressive stress is negative and tensile stress is positive.
  - **Input(s)**: Filtered and optionally projected design wrapped as `x::PseudoDensities`
  - **Output**: Element-wise axial stresses `σ::Vector{<:Real}`
  - **Constructor example**: `σf = TrussStressFun(solver; maxfevals=10^8)`
  - **Usage example**: `σ = σf(PseudoDensities(x))`

## Material interpolation
  - **Function name**: `MaterialInterpolationFun`
  - **Description**: Maps per-material fractions (or wrapped per-material decision variables) to a physical material property (e.g. Young's modulus or density) by applying `penalty` to each fraction and taking the dot product with `values`. Used in multi-material topology optimization where each cell may be one of several candidate materials (plus void).
  - **Input(s)**: Per-cell, per-material fractions as `PseudoDensities` of size `(ncells, nmats)`, or a `MultiMaterialVariablesFun` wrapper (which is converted with `tounit`)
  - **Output**: `PseudoDensities` of the interpolated material property
  - **Constructor example**: `interp = MaterialInterpolationFun(Es, penalty)`
  - **Usage example**: `_E = interp(MultiMaterialVariablesFun(y, nmats))`

## Multi-material variables
  - **Function name**: `MultiMaterialVariablesFun`
  - **Description**: Wraps the raw per-cell, per-material decision variables and exposes them in a form `MaterialInterpolationFun` can consume. Use `tounit` to convert the result to unit-sum densities via stick-breaking logistic fractions: for a row `x` of `nmats - 1` variables and `n = nmats`, `z_i = 1 / (1 + exp(-(x_i - log(n - i))))`, `y_i = z_i * s_i` with `s_1 = 1` and `s_{i+1} = s_i * (1 - z_i)`, and the final fraction is `y_n = s_n`. This is not a softmax; the fractions still sum to one and lie in `[0, 1]`.
  - **Input(s)**: `y::Vector{<:Real}`, `nmats::Int`
  - **Output**: A `MultiMaterialVariablesFun` wrapper
  - **Constructor example**: `mv = MultiMaterialVariablesFun(y, nmats)`
  - **Usage example**: `x = tounit(mv)`

## Fixed element projection
  - **Function name**: `get_fixed_element_projector`
  - **Description**: Builds a `FixedElementProjectorFun` that maps a reduced vector of free design variables to a full element density vector, with black (solid, density = 1) and white (void, density = 0) elements held fixed. This lets you exclude fixed elements from the optimization variables while keeping the full density vector that the solver and objective functions expect. The projector is differentiable (a `ChainRulesCore.rrule` propagates gradients only through the free elements), so it composes with the other functions on this page.
  - **Input(s)**: A problem (e.g. `PointLoadCantilever`, `HalfMBB`) or an element count `nel::Int`, followed by `black_cells` and `white_cells` — vectors of element indices to fix solid and void.
  - **Output**: A `FixedElementProjectorFun` `p` such that `ρ = p(x_free)` returns the full density vector.
  - **Constructor example**:
  ```
  projector = get_fixed_element_projector(problem, black_cells, white_cells)
  ```
  - **Usage example**:
  ```
  x_free = fill(0.5, get_free_variable_count(projector))
  ρ = projector(x_free)
  ```

## Nonlinear mechanics and SAND

`NonlinearFEASolver(problem; model=..., penalty=..., xmin=...)` solves the
total-Lagrangian equilibrium `R(x,u)=0` for hyperelastic continua
(`StVenantKirchhoff`, `NeoHookean`, `MooneyRivlin`, `Yeoh`, `ArrudaBoyce`) or
finite-deformation trusses (`TrussStVenantKirchhoff`), using Newton line search
and adaptive load stepping. `J2DeformationPlasticity` provides a
path-independent J2 deformation-theory potential with bilinear hardening, and
`HyperelasticDamage(base; critical_energy, max_damage)` degrades a base
hyperelastic energy with a consistent softening tangent; both work through the
same solver and differentiable functions for monotonic loading. Model `nothing`
selects problem material data; use the same `PseudoDensities` design pipeline
and `VolumeFun` as the linear solver.

The nonlinear structural response functions are distinct:

- **`DisplacementFun(nonlinear_solver)` / `NonlinearDisplacementFun`** — returns
  the vector-valued nodal displacement field `u*(x)` at the nonlinear
  equilibrium; a response/building block, not a scalar objective.
- **`NonlinearComplianceFun(solver)`** — returns the scalar finite-deformation
  external work `J(x) = f_ext(x)ᵀ u*(x)` with an adjoint gradient. It is the
  nonlinear counterpart of `ComplianceFun` and the stiffness-oriented
  objective; at small strains it approaches linear compliance.
- **`OutputDisplacementFun(solver; output_dofs, output_weights=nothing,
  sign=-1, scale=1)`** — returns the scalar
  `J(x) = sign/scale * Σ_i output_weights[i] * u[output_dofs[i]](x)` for both
  linear and nonlinear solvers through `DisplacementFun` and its adjoint rule.
  With the default `sign=-1`, minimizing `J` maximizes the weighted output
  displacement; this is the compliant-mechanism objective, not compliance.
  `output_dofs` are 1-based global displacement DOFs, `output_weights` default
  to all ones, and `scale` must be positive. Elastic input/output springs are
  added through the solver constructor's `springs` keyword.

The nonlinear stress functions are `NonlinearStressTensorFun`,
`NonlinearVonMisesStressFun`, and `NonlinearStressPNormFun`. All of these keep
`PseudoDensities` and explicit ChainRulesCore `rrule`s.

- **Usage example**:
  `sn = NonlinearFEASolver(problem; model=StVenantKirchhoff(1.0,0.3), load_steps=10)`;
  `comp = NonlinearComplianceFun(sn)`, `out = OutputDisplacementFun(sn; output_dofs=[dof])`.

The nonlinear SAND layer exposes `ElementResidualFun(solver)(u, x)`,
`ElementTangentFun(solver)(u, x)`, `AssembleResidualFun(problem)`,
`AssembleTangentFun(problem)`, `NonlinearResidualFun(solver; reduced=true)`,
`NonlinearTangentFun(solver; reduced=true)`, and `NonlinearSANDProblem(solver)`
with `sand_residual`, `sand_tangent`, and `expand_state`. Free-DOF reduction is
used for Dirichlet constraints; derivatives with respect to state and design
are explicit reverse rules. See [Simultaneous Analysis and Design](https://topopt.dev/dev/tutorials/simultaneous.html)
and the [nonlinear mechanics chapter](https://topopt.dev/dev/book/nonlinear-mechanics.html).

- **Function names**: `NonlinearStabilityFun`, `SANDStabilityFun`,
  `TangentStabilityFun`, `stability_diagnostics`, `TrussMemberBucklingFun`,
  `nonlinear_critical_load`, `NonlinearCriticalLoadFun`
- **Description**: `NonlinearStabilityFun` enforces `λ_min(K_T) ≥ margin` at
  equilibrium via `:min`, conservative `:ks`, or `:pnorm` eigenvalue
  aggregation, with optional pseudo-mass generalized eigenproblem filtering;
  `TangentStabilityFun` returns the PSD matrix `K_T - margin I/M`;
  `TrussMemberBucklingFun` enforces per-bar Euler compression limits; and
  `nonlinear_critical_load` traces the path to the first limit point/fold.
- **Usage example**:
  `stab = NonlinearStabilityFun(sn; modes=3, aggregate=:ks, margin=1e-3)`;
  `crit = nonlinear_critical_load(sn; initial_step=0.1, tol=1e-4)`.
