# Level-set algorithms and their relationship

TopOpt.jl contains two mathematically distinct level-set formulations and two
implementations of the first formulation. All of them use the same signed
level-set function `φ(x)` to describe the material domain,

```math
\Omega(\phi) = \{ x : \phi(x) > 0 \}, \qquad
\Gamma(\phi) = \{ x : \phi(x) = 0 \},
```

with positive values inside the solid and `Γ` the material boundary. Implicit
level-set representations and their evolution by Hamilton–Jacobi equations
originate in [OsherSethian1988](@cite); see
[OsherFedkiw2003](@cite) for a comprehensive treatment. For structural
topology optimization, the level-set method was introduced by
[WangWangGuo2003](@cite) and developed with adjoint shape sensitivities in
[AllaireJouveToader2004](@cite); see
[vanDijk2013](@cite) and [SigmundMaute2013](@cite) for reviews that compare
level-set and density-based formulations. The formulations below differ in how
the structural equations depend on `φ`, how `φ` is updated, and which
optimization machinery drives it.

## Material interpolation shared by all level-set paths

The structural analysis in every level-set path uses a linear ersatz-material
model. Each element `e` has an area (or volume) fraction `α_e ∈ [0, 1]`, and
its stiffness is proportional to that fraction:

```math
K_e = \alpha_e K_e^0,
```

where `K_e^0` is the element stiffness of solid material. This linear
area-fraction weighting is a standard ersatz-material model in level-set
structural optimization [WangWangGuo2003](@cite);
[AllaireJouveToader2004](@cite); [vanDijk2013](@cite). In TopOpt.jl,
`LinearPenaltyFun` with `xmin = 0` realizes this weighting exactly; the
structural drivers use a small positive `xmin` or area-fraction floor so that
the tangent stiffness remains nonsingular in void regions. The faithful
`TopOpt.OpenLSTO` translation uses the same linear area-fraction weighting in
its own finite element assembly [Kambampati2018OpenLSTO](@cite);
[Jauregui2023](@cite). The structural response, compliance, and element
stresses therefore depend on the level set only through the vector `α(φ)` (up
to the regularization floor). The paths below differ in how `α(φ)` is obtained
and how the derivative of the objective with respect to `φ` is used.

## 1. Boundary evolution: Hamilton–Jacobi level set (OpenLSTO)

`TopOpt.OpenLSTO` is a faithful translation of the C++ OpenLSTO method
[Kambampati2018OpenLSTO](@cite); [Jauregui2023](@cite). OpenLSTO implements
the M2DO level-set topology optimization method; the large-scale level-set
implementation is described in [Kambampati2020](@cite), and Caroline
Jauregui's dissertation focuses on large-scale multi-physics level-set
topology optimization [Jauregui2026](@cite). Its level set is an explicit
signed-distance field on the finite element grid, maintained close to
`|∇φ| = 1`.

1. **Geometry and analysis.** The zero contour is discretized into boundary
   points and segments (`discretise!`), and the element area fractions `α_e`
   are computed geometrically from that boundary (`compute_area_fractions!`).
   The structural problem is solved with `α_e` as the linear material
   weighting [Kambampati2018OpenLSTO](@cite).
2. **Shape derivative.** For an objective `J` and a volume constraint, the
   adjoint solution gives a shape derivative on the boundary
   [AllaireJouveToader2004](@cite); [Kambampati2018OpenLSTO](@cite). Its
   normal component defines the boundary normal velocity `V_n` that decreases
   `J`; a set of boundary sensitivities is also used to enforce the volume
   constraint through a Lagrange multiplier and a move limit
   [Kambampati2018OpenLSTO](@cite); [Jauregui2023](@cite). The compliance
   and p-norm von Mises stress objectives available here include the stress
   aggregation of [DuysinxSigmund1998](@cite) and [Le2010](@cite).
3. **Velocity extension.** The boundary velocity is extended into the narrow
   band around `Γ` by a weighted interpolation and a fast marching sweep, so
   that every active grid node receives a consistent normal velocity
   [AdalsteinssonSethian1999](@cite); [Kambampati2018OpenLSTO](@cite).
4. **Hamilton–Jacobi update.** The level-set field is advanced by the
   first-order equation
   ```math
   \frac{\partial \phi}{\partial t} + V_n |\nabla \phi| = 0,
   ```
   using an upwind, fifth-order Hamilton–Jacobi WENO gradient on the narrow
   band and a CFL/move-limit time step
   [OsherSethian1988](@cite); [JiangPeng2000](@cite);
   [Kambampati2018OpenLSTO](@cite). This moves the existing boundary while
   preserving the implicit representation.
5. **Reinitialization.** Because the discrete update does not preserve
   `|∇φ| = 1`, the field is periodically reinitialized by solving the Eikonal
   equation with the fast marching method
   [Sethian1996](@cite); [AdalsteinssonSethian1995](@cite). The narrow-band
   discretization and reinitialization are standard level-set techniques
   [AdalsteinssonSethian1995](@cite); [OsherFedkiw2003](@cite).
6. **Topology changes.** Moving `Γ` can merge boundaries or split regions.
   Because smooth boundary motion alone cannot create a new hole inside the
   solid, OpenLSTO adds a hole-nucleation step: a secondary level-set function
   built from extrapolated nodal sensitivities identifies candidate regions
   and inserts new holes into the primary level-set field
   [Kambampati2018OpenLSTO](@cite); [Jauregui2026](@cite). Related
   topological-derivative approaches for hole insertion in level-set topology
   optimization are developed in [AmstutzAndrae2006](@cite) and
   [SokolowskiZochowski1999](@cite).

In this formulation, `φ` is an evolving geometric field rather than a vector
of optimization variables. The feasible designs are level-set functions; the
optimization moves the boundary along a descent direction in shape space. A
gradient step is a projection of the shape derivative onto boundary motion
[AllaireJouveToader2004](@cite), and the FMM reinitialization is part of the
algorithm rather than an optimization constraint.

### Shared-FEA OpenLSTO-compatible drivers

`TopOpt.LevelSet.compliance_minimization`, `stress_minimization`, and
`compliance_minimization_3d` implement the same Hamilton–Jacobi boundary
algorithm, but replace the self-contained OpenLSTO finite element solve and
array-layout hand-coded sensitivities with TopOpt's shared
`StiffnessTopOptProblem`/`FEASolver` and `LevelSetSensitivityAnalysis`. The
geometry, boundary discretization, narrow-band WENO update, fast marching, and
hole nucleation remain the OpenLSTO primitives
[Kambampati2018OpenLSTO](@cite); [Jauregui2023](@cite). Because both paths
evaluate the same shape derivative and update the same level-set
representation, they are expected to produce matching objective and
area-fraction histories; the shared-FEA path is the one that accepts a
canonical `ElasticityProblem` or benchmark problem.

## 2. Design parameterization: diffuse level set on a fixed grid

`TopOpt.LevelSet.LevelSetRepresentation` treats level-set optimization as a
finite-dimensional differentiable parameterization, in the spirit of
parameterized level-set methods that replace the free level-set function by a
finite set of design variables [WangWang2006](@cite);
[vanDijk2013](@cite). The design vector `φ = (φ_1, ..., φ_N)` contains nodal
values on the grid, interpolated by the element shape functions `N_a` to a
continuous field `φ_h(x)`. The element area fraction is computed by quadrature
of a smooth Heaviside of that field,

```math
\alpha_e(\phi_h) =
  \sum_q w_q \, H_b(\phi_h(x_q)),
\qquad
H_b(t) = \frac{1}{2}\left(1 + \tanh\!\left(\frac{t}{b}\right)\right),
```

where `w_q` are normalized quadrature weights and `b > 0` is the interface
bandwidth (`bandwidth`). Positive `φ_h` is solid, and the zero contour is the
same geometric interface as in the boundary formulation. For finite `b` the
interface is diffuse in the analysis: elements near `φ_h = 0` receive
intermediate area fractions. Diffuse-interface and ersatz-material
formulations are reviewed in [vanDijk2013](@cite) and
[SigmundMaute2013](@cite). In the sharp-interface limit `b → 0`, `H_b`
approaches the indicator of the solid phase and `α_e` approaches the geometric
area fraction.

Given any objective or constraint that is differentiable in the element
densities, such as `ComplianceFun`, `StressPNormFun`, or `VolumeFun`, the
parameterized problem is

```math
\min_{\phi} \; \tilde J(\phi)
  = J(\alpha(\phi))
\quad \text{subject to} \quad
V(\phi) = V_{\max},
```

with box bounds on the nodal values. Its gradient is obtained by the chain rule
from the discrete element sensitivity,

```math
\frac{\partial \tilde J}{\partial \phi}
  = \left(\frac{\partial \alpha}{\partial \phi}\right)^{\!T}
    \frac{\partial J}{\partial \alpha},
```

where `∂J/∂α` comes from the shared adjoint sensitivity of the structural
function and `∂α/∂φ` is the derivative of the quadrature/Heaviside map. TopOpt
then solves the constrained problem with its standard optimizer stack (MMA for
the `ersatz_*` and `level_set_*` drivers
[Svanberg1987](@cite)). No Hamilton–Jacobi time step, fast marching, or
explicit reinitialization appears: the nodal values are optimized directly,
and the volume constraint is a smooth equality/inequality in `φ`.

Two consequences distinguish this parameterization from the boundary method:

- **No eikonal constraint.** `φ` is only an optimization variable. It is not
  required to remain a signed-distance function; the scale of `φ` relative to
  `b` sets the diffuse-interface profile. The same zero contour can be
  represented by different nodal fields with different interface widths
  [vanDijk2013](@cite).
- **Smooth topology changes.** Because `H_b` is smooth and positive
  everywhere, the map has a finite derivative everywhere, including where
  contours merge or split. The optimizer can in principle create or remove
  material anywhere the gradient of `J` transmitted through `H_b'` is
  nonzero. Since $H_b'(t) = \frac{1}{2b}\operatorname{sech}^2(t/b)$ decays
  exponentially away from the interface band, `b` controls how far from the
  zero contour the parameterization can respond; feature size is also limited
  by the grid resolution. This regularized-interface behavior is part of the
  parameterized level-set and diffuse-interface formulations discussed in
  [vanDijk2013](@cite); [SigmundMaute2013](@cite).

The no-parameterization level-set representation `DensityRepresentation` is
the element-wise limit of the same material model: one independent density per
element instead of nodal values passed through `H_b`. It shares the same
`LinearPenaltyFun` analysis and mask handling, but has neither a nodal
level-set field nor an interface width
[BendsoeSigmund2003](@cite); [SigmundMaute2013](@cite).

## How the formulations relate

| | OpenLSTO / shared-FEA boundary drivers | `LevelSetRepresentation` |
|---|---|---|
| Design description | implicit signed-distance field `φ`; boundary `Γ = {φ = 0}` | nodal parameter vector `φ`; zero contour `{φ_h = 0}` |
| Analysis densities | geometric area fractions from discretized boundary | quadrature average of `H_b(φ_h)` |
| Sensitivity | boundary shape derivative `dJ/dV_n` from adjoint | chain rule `(∂α/∂φ)ᵀ (∂J/∂α)` with discrete adjoint |
| Update | Hamilton–Jacobi PDE + velocity extension + FMM reinitialization | standard constrained optimizer step (e.g. MMA) on nodal variables |
| Distance constraint | maintained by reinitialization | none; `b` sets diffuse width |
| Topology change | boundary motion plus hole nucleation | smooth nodal updates through `H_b` |
| Volume constraint | boundary-area Lagrange multiplier and move limit inside the level-set update | differentiable `VolumeFun` constraint in the optimizer |

The two formulations agree on the geometric and structural limits. Both use the
same linear ersatz stiffness `K_e = α_e K_e^0` (up to the driver regularization
floor), so for the same area-fraction field `α` they compute the same
compliance and stress response [WangWangGuo2003](@cite);
[AllaireJouveToader2004](@cite). As `b → 0`, `α_e(φ)` in the design
parameterization approaches the sharp interface area fraction used by the
geometric method. In the sharp-interface limit, the chain-rule gradient
`(∂α/∂φ)ᵀ (∂J/∂α)` becomes concentrated on the zero contour and is the
regularized discrete counterpart of the boundary shape derivative `∂J/∂V_n`
used by the geometric method [AllaireJouveToader2004](@cite);
[vanDijk2013](@cite). A small gradient-descent step on `φ` with an appropriate
inner product therefore moves the zero contour in the normal direction
determined by that shape derivative, which is the direction used by the
Hamilton–Jacobi update. An optimizer such as MMA instead solves a sequence of
convex separable approximating subproblems with moving asymptotes and a
different step rule [Svanberg1987](@cite), so the two paths are related but
not numerically identical. The finite bandwidth `b` is the regularization that
makes the parameterized formulation differentiable at topology events,
whereas the boundary formulation handles those events through the implicit
representation, reinitialization, and hole nucleation
[vanDijk2013](@cite); [Kambampati2018OpenLSTO](@cite).

Practical use follows from this distinction:

- Use `TopOpt.OpenLSTO` for the faithful reference workflow and for
  reproducing OpenLSTO benchmark histories
  [Kambampati2018OpenLSTO](@cite); [Jauregui2023](@cite).
- Use the shared-FEA `TopOpt.LevelSet` boundary drivers when a crisp
  level-set boundary, narrow-band evolution, and optional hole nucleation are
  wanted on a TopOpt problem with shared finite element solvers.
- Use `LevelSetRepresentation` (or `DensityRepresentation`) when level-set
  design variables should compose directly with TopOpt's shared objectives,
  constraints, masks, and gradient-based optimizers, including the
  representation-aware BESO/GESO workflows.

## Where to see the implementations

- Faithful reference translation: [`TopOpt.OpenLSTO`](reference/OpenLSTO.md)
- Shared-FEA boundary drivers and design-representation drivers:
  [`TopOpt.LevelSet`](reference/LevelSet.md)
- Runnable examples: [Tutorials](tutorials/index.md), in particular
  [Level-Set as a Design Representation](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/levelset_representations.html)
  and [Level-Set Topology Optimization (OpenLSTO)](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/levelset.html)
