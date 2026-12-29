"""
    ComplianceFun(solver::AbstractFEASolver)

Differentiable scalar linear compliance for a linear `GenericFEASolver` on a
`StiffnessTopOptProblem`. Evaluating `comp(PseudoDensities(x))` solves the
linear equilibrium `K(x) u(x) = f` and returns the total external work

    c(x) = f_extᵀ u(x) = Σ_e ρ_e u_eᵀ K_e u_e,

where `f_ext` contains the applied point and distributed loads and penalized
body loads assembled by the solver, `K_e` is the element stiffness for the base
material, and `ρ_e` is the penalized, interpolated density. With homogeneous
Dirichlet boundary conditions and density-independent loads this is twice the
stored elastic strain energy, `uᵀ K u`; minimizing `c` maximizes stiffness.

`ComplianceFun` is the linear stiffness objective. Use
[`NonlinearComplianceFun`](@ref) for the finite-deformation external work
`f_ext(x)ᵀ u*(x)` of a `NonlinearFEASolver`, and
[`OutputDisplacementFun`](@ref) for the compliant-mechanism objective, which
maximizes a selected weighted output displacement instead of minimizing
compliance.

The constructor rejects `StiffnessTopOptProblem`s with nonzero prescribed
displacements because the closed-form gradient would be wrong. The gradient

    ∂c/∂x_e = dρ_e/dx_e * (2 f_eᵀ u_e - u_eᵀ K_e u_e)

(with `f_e = 0` when there are no penalized body loads) is propagated by a
`ChainRulesCore.rrule`. Call as `comp(PseudoDensities(x))`, where `x` is the
filtered, optionally projected design.

See [BendsoeSigmund2003](@cite) §2.1 for compliance minimization and
[BendsoeSigmund1999](@cite) for the SIMP interpolation used in the stiffness
assembly.
"""
mutable struct ComplianceFun{
    T,TS<:AbstractFEASolver,TC<:AbstractVector{T},TG<:AbstractVector{T}
} <: AbstractFunction{T}
    solver::TS
    cell_comp::TC
    grad::TG
    has_body_force::Bool
end
Utilities.getpenalty(c::ComplianceFun) = getpenalty(getsolver(c))
Utilities.setpenalty!(c::ComplianceFun, p) = setpenalty!(getsolver(c), p)
Nonconvex.NonconvexCore.getdim(::ComplianceFun) = 1
getsolver(c::ComplianceFun) = c.solver

function _has_body_force(fes)
    fes === nothing && return false
    for fe in fes
        for value in fe
            iszero(value) || return true
        end
    end
    return false
end

function ComplianceFun(solver::AbstractFEASolver)
    solver.problem isa StiffnessTopOptProblem || throw(
        ArgumentError(
            "ComplianceFun can only be used with StiffnessTopOptProblem (structural mechanics). Got $(typeof(solver.problem))",
        ),
    )
    # The closed-form compliance gradient `dJ/dx_e = -dρ_e/dx_e · u_e^T Ke u_e`
    # is only valid for homogeneous Dirichlet BCs. Fail fast on inhomogeneous
    # prescribed displacements rather than silently returning a wrong answer.
    ch = solver.problem.ch
    if any(!=(0), ch.inhomogeneities)
        throw(
            ArgumentError(
                "ComplianceFun assumes homogeneous Dirichlet BCs (prescribed displacement = 0), " *
                "but this problem has nonzero prescribed displacements. The closed-form " *
                "compliance gradient is wrong in that case; use an adjoint-based objective " *
                "or remove the inhomogeneous Dirichlet BCs.",
            ),
        )
    end
    T = eltype(solver.vars)
    cell_comp = zeros(T, getncells(solver.problem.ch.dh.grid))
    grad = copy(cell_comp)
    has_body_force = _has_body_force(solver.elementinfo.fes)
    return ComplianceFun(solver, cell_comp, grad, has_body_force)
end

function (o::ComplianceFun)(x::AbstractVector)
    @warn "A vector input was passed in to the compliance function. It will be assumed to be the filtered, unpenalised and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return o(PseudoDensities(x))
end
function (o::ComplianceFun{T})(x::PseudoDensities)::T where {T}
    @unpack cell_comp, solver, grad, has_body_force = o
    @unpack elementinfo, u, xmin = solver
    @unpack metadata, Kes, fes = elementinfo
    @unpack cell_dofs = metadata

    penalty = getpenalty(o)
    solver.vars .= x.x
    solver()
    element_loads = (has_body_force || _has_body_force(fes)) ? fes : nothing
    return compute_compliance(
        cell_comp, grad, cell_dofs, Kes, u, solver.vars, penalty, xmin, element_loads
    )
end

function ChainRulesCore.rrule(comp::ComplianceFun, x::PseudoDensities)
    out = comp(x)
    out_grad = copy(comp.grad)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        return (NoTangent(), Tangent{typeof(x)}(; x=out_grad * Δ))
    end
end

"""
    compute_compliance(cell_comp, grad, cell_dofs, Kes, u, x, penalty, xmin, fes=nothing)

Computes structural compliance: J = F^T U = Σ ρ_e * u_e^T Ke u_e
where ρ_e is the penalized density (material stiffness).

Gradient including penalized body-force loads `fes`:
`dJ/dx_e = dρ_e/dx_e * (2 f_eᵀ u_e - u_eᵀ Ke u_e)`

Note: x is the full density vector (after projection if using FixedElementProjectorFun).
Uses the shared compute_element_energy kernel.
"""
function compute_compliance(
    cell_comp::AbstractVector{T}, grad, cell_dofs, Kes, u, x, penalty, xmin, fes=nothing
) where {T}
    return compute_element_energy(cell_comp, grad, cell_dofs, Kes, u, x, penalty, xmin, fes)
end

function compute_inner(inner, u1, u2, solver)
    @unpack elementinfo, u, xmin = solver
    @unpack metadata, Kes = elementinfo
    @unpack cell_dofs = metadata
    penalty = getpenalty(solver)
    return compute_inner(inner, u1, u2, cell_dofs, Kes, solver.vars, penalty, xmin)
end
function compute_inner(
    inner::AbstractVector{T}, u1, u2, cell_dofs, Kes, x, penalty, xmin
) where {T}
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        cell_comp = _element_bilinear_energy(Ke, cell_dofs, i, u1, u2)
        ρe, dρe = get_ρ_dρ(x[i], penalty, xmin)
        inner[i] = -dρe * cell_comp
    end

    return inner
end
