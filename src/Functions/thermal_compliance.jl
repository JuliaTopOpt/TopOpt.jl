"""
    ThermalComplianceFun{T, TS<:AbstractFEASolver, TC<:AbstractVector{T}, TG<:AbstractVector{T}}

Thermal compliance objective function for heat transfer topology optimization.

# Mathematical Formulation

For steady-state heat conduction with Dirichlet temperature `v` on Γ_D and
heat flux `q` on Γ_N:
    -∇·(k(ρ)∇T) = 0    in Ω
    T = v              on Γ_D
    k∇T·n = q          on Γ_N

where `k(ρ) = k_min + ρ^p (k_0 - k_min)` (SIMP interpolation) and the heat
source `q` is independent of `ρ`.

Thermal compliance is `J = Q^T T` where `Q` is the assembled load vector (the
heat flux contribution on the free degrees of freedom) and `T` is the solved
temperature. With homogeneous Dirichlet BCs (`v = 0`), `J = T^T K(ρ) T`; with
inhomogeneous Dirichlet BCs the two differ and only `Q^T T` is the correct
compliance (the `T^T K T` form leaks the prescribed-temperature energy).

Gradient (adjoint method): solve the condensed system `K_cond λ = -Q_cond`
where `Q_cond` is `Q` zeroed on prescribed DOFs, then
    dJ/dx_e = (λ_e^T Ke T_e) · dρ_e/dx_e

`Q` is independent of `ρ`, so the standard adjoint applies; the only caveat is
that the adjoint state `λ` is not `-T` when the Dirichlet values are nonzero
(because the Dirichlet lift `K(ρ) v` enters the forward residual). With
homogeneous Dirichlet BCs the adjoint is exactly `λ = -T`, so no second solve
is needed.

The forward call evaluates only the objective. The adjoint gradient is computed
lazily on the first nonzero pullback, using the forward factorization and
preallocated workspace.

See [BendsoeSigmund2003](@cite) §1.3 and §4.1 for thermal topology
optimization, and [Iga2009](@cite) for SIMP-based heat conduction
optimization.

# Usage

```julia
heatflux = Dict{String,Float64}("top" => 100.0)  # heat flux on boundary (W/m²)
problem = HeatConductionProblem(nels, sizes, k; Tleft=0.0, Tright=0.0, heatflux=heatflux)
solver = FEASolver(DirectSolver, problem; xmin=0.001)
comp = ThermalComplianceFun(solver)
val = comp(PseudoDensities(ones(length(solver.vars))))
```
"""
mutable struct ThermalComplianceFun{
    T,TS<:AbstractFEASolver,TC<:AbstractVector{T},TG<:AbstractVector{T}
} <: AbstractFunction{T}
    solver::TS
    cell_comp::TC
    grad::TG
    # Preallocated workspace for the adjoint solve.
    adjoint_rhs::TC
    adjoint_sol::TC
end

Utilities.getpenalty(tc::ThermalComplianceFun) = getpenalty(getsolver(tc))
function Utilities.setpenalty!(tc::ThermalComplianceFun, p)
    return setpenalty!(getsolver(tc), p)
end
Nonconvex.NonconvexCore.getdim(::ThermalComplianceFun) = 1

getsolver(tc::ThermalComplianceFun) = tc.solver

function ThermalComplianceFun(solver::AbstractFEASolver)
    solver.problem isa HeatTransferTopOptProblem || throw(
        ArgumentError(
            "ThermalComplianceFun can only be used with HeatTransferTopOptProblem. Got $(typeof(solver.problem))",
        ),
    )
    solver isa GenericFEASolver{<:Any,HeatTransfer} || throw(
        ArgumentError(
            "ThermalComplianceFun requires a HeatTransfer solver, got $(typeof(solver)).",
        ),
    )
    T = eltype(solver.vars)
    nel = getncells(solver.problem.ch.dh.grid)
    cell_comp = zeros(T, nel)
    grad = copy(cell_comp)
    n = ndofs(solver.problem.ch.dh)
    adjoint_rhs = zeros(T, n)
    adjoint_sol = zeros(T, n)
    Q = solver.elementinfo.fixedload
    adjoint_rhs .= .-Q
    for d in solver.problem.ch.prescribed_dofs
        adjoint_rhs[d] = zero(T)
    end
    return ThermalComplianceFun(solver, cell_comp, grad, adjoint_rhs, adjoint_sol)
end

function (tc::ThermalComplianceFun)(x::AbstractVector)
    @warn "A vector input was passed in to the thermal compliance function. It will be assumed to be the filtered, unpenalised and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return tc(PseudoDensities(x))
end

function (tc::ThermalComplianceFun{T})(x::PseudoDensities) where {T}
    solver = getsolver(tc)
    length(x.x) == length(solver.vars) || throw(
        DimensionMismatch(
            "ThermalComplianceFun: expected $(length(solver.vars)) design variables, got $(length(x.x)).",
        ),
    )
    solver.vars .= x.x
    solver()
    return dot(solver.elementinfo.fixedload, solver.u)
end

function ChainRulesCore.rrule(tc::ThermalComplianceFun{T}, x::PseudoDensities) where {T}
    solver = getsolver(tc)
    out = tc(x)
    state = _snapshot_solver_state(solver)
    design = state.design
    penalty = state.penalty
    xmin = state.xmin
    u_fwd = copy(solver.u)
    grad_cache = Ref{Union{Nothing,Vector{T}}}(nothing)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        if grad_cache[] === nothing
            _restore_solver_state!(solver, state)
            grad = Vector{T}(undef, length(design))
            _compute_thermal_gradient!(tc, solver, design, u_fwd, penalty, xmin, grad)
            grad_cache[] = grad
        end
        grad = grad_cache[]::Vector{T}
        return (NoTangent(), Tangent{typeof(x)}(; x=Δ .* grad))
    end
end

"""
    _thermal_has_homogeneous_dirichlet(ch)

Return `true` when all Dirichlet constraints prescribe zero values.
"""
function _thermal_has_homogeneous_dirichlet(ch)
    return all(iszero, ch.inhomogeneities)
end

function _compute_thermal_gradient!(
    tc::ThermalComplianceFun{T},
    solver,
    design,
    u_fwd,
    penalty,
    xmin,
    grad::AbstractVector{T},
) where {T}
    elementinfo = solver.elementinfo
    Kes = elementinfo.Kes
    cell_dofs = solver.problem.metadata.cell_dofs
    ch = solver.problem.ch
    if _thermal_has_homogeneous_dirichlet(ch)
        # Homogeneous Dirichlet: K_cond T = Q => adjoint λ = -T.
        λ = u_fwd
        gradient_sign = -one(T)
    else
        solve_adjoint!(solver, tc.adjoint_sol, tc.adjoint_rhs)
        λ = tc.adjoint_sol
        gradient_sign = one(T)
    end
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        cell_energy = convert(T, _element_bilinear_energy(Ke, cell_dofs, i, λ, u_fwd))
        _, dρe = get_ρ_dρ(design[i], penalty, xmin)
        tc.cell_comp[i] = cell_energy
        grad[i] = gradient_sign * dρe * cell_energy
    end
    return grad
end

"""
    compute_thermal_compliance!(tc, solver)

Compute thermal compliance `J = Q^T T` and its adjoint gradient.

`Q` is the non-penalized load vector (`elementinfo.fixedload`), available
before `apply!` modifies the assembled RHS. `T` is the solved temperature
(`solver.u`). Only the free DOFs contribute to `J` because `Q` is zero on
prescribed DOFs (heat flux is a Neumann BC; Dirichlet DOFs carry no entry in
`Q`), so `Q^T T` over all DOFs equals `Q_f^T T_f`.

Gradient: the adjoint solve `K_cond λ = -Q_cond` (`Q_cond` = `Q` zeroed on
prescribed DOFs) gives `λ`, then `grad_e = (λ_e^T Ke T_e) · dρ_e/dx_e`.

For homogeneous Dirichlet BCs, `λ = -T` and this reduces to the familiar
`grad_e = -dρ_e/dx_e · T_e^T Ke T_e` without a second solve. The general form
is required whenever the prescribed temperatures are nonzero.
"""
function compute_thermal_compliance!(tc::ThermalComplianceFun, solver)
    obj = dot(solver.elementinfo.fixedload, solver.u)
    _compute_thermal_gradient!(
        tc, solver, solver.vars, solver.u, getpenalty(tc), solver.xmin, tc.grad
    )
    return obj
end

"""
    solve_adjoint!(solver, lhs, rhs)

Solve the condensed system `K_cond lhs = rhs` using the same linear solver as
the forward pass. `K_cond` is the already-assembled, boundary-condition-applied
matrix stored in `solver.globalinfo` (for `DirectSolver` and
`CGAssemblySolver`); for `CGMatrixFreeSolver` the matrix-free operator is
rebuilt and solved with CG.
"""
function solve_adjoint! end

function solve_adjoint!(
    solver::GenericFEASolver{T,Physics,DirectSolver}, lhs, rhs
) where {T,Physics}
    fact = TopOpt.FEA._ensure_direct_factorization!(solver, solver.globalinfo.K)
    if applicable(ldiv!, lhs, fact, rhs)
        ldiv!(lhs, fact, rhs)
    else
        lhs .= fact \ rhs
    end
    return nothing
end

function solve_adjoint!(
    solver::GenericFEASolver{T,Physics,CGAssemblySolver}, lhs, rhs
) where {T,Physics}
    K = solver.globalinfo.K
    _K = K isa Symmetric ? K.data : K
    op = MatrixOperator(_K, rhs, solver.conv)
    cg_solve!(solver, op, rhs, lhs, _K; initially_zero=true)
    return nothing
end

function solve_adjoint!(
    solver::GenericFEASolver{T,Physics,CGMatrixFreeSolver}, lhs, rhs
) where {T,Physics}
    @unpack elementinfo, meandiag, vars, xes, fixed_dofs, free_dofs = solver
    penalty = getpenalty(solver)
    operator = MatrixFreeOperator(
        rhs,
        elementinfo,
        meandiag,
        vars,
        xes,
        fixed_dofs,
        free_dofs,
        solver.xmin,
        penalty,
        solver.conv,
    )
    _K = solver.globalinfo.K
    _K = _K isa Symmetric ? _K.data : _K
    cg_solve!(solver, operator, rhs, lhs, _K; initially_zero=true)
    return nothing
end

function solve_adjoint!(solver::AbstractFEASolver, lhs, rhs)
    return throw(
        ArgumentError(
            "ThermalComplianceFun: solve_adjoint! is not implemented for solver type $(typeof(solver)); supported solvers are DirectSolver, CGAssemblySolver, and CGMatrixFreeSolver.",
        ),
    )
end

export ThermalComplianceFun
