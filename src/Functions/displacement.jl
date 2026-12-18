"""
    DisplacementFun(solver::AbstractFEASolver)

Differentiable nodal displacement function. Solves the FEA system and returns
the displacement vector `u`. Useful for displacement-constrained optimization
and as input to stress functions.

Construct with `DisplacementFun(solver)`. Call as `u = disp(PseudoDensities(x))`.

The adjoint-based gradient solves `K λ = Δ` (reusing the factorization) and
computes `du/dx_e = -dρ_e/dx_e · u_eᵀ K_e λ`. See [BendsoeSigmund2003](@cite)
§2.1 for the adjoint method in topology optimization.
"""
mutable struct DisplacementFun{
    T,Td<:AbstractVector{T},Ts<:AbstractFEASolver,Tg<:AbstractVector{<:Integer}
} <: AbstractFunction{T}
    dudx_tmp::Td # directional derivative
    solver::Ts
    global_dofs::Tg
    fevals::Int
    maxfevals::Int
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::DisplacementFun)
    return println(io, "TopOpt displacement function")
end

struct DisplacementResult{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    u::A
end

Base.length(u::DisplacementResult) = length(u.u)
Base.size(u::DisplacementResult, i...) = size(u.u, i...)
Base.getindex(u::DisplacementResult, i::Integer...) = u.u[i...]
Base.getindex(u::DisplacementResult, i::CartesianIndex) = u.u[i]
Base.sum(u::DisplacementResult) = sum(u.u)

"""
    DisplacementFun(solver)

Construct the DisplacementFun function struct.
"""
function DisplacementFun(solver::AbstractFEASolver; maxfevals=10^8)
    # DisplacementFun is only valid for structural (LinearElasticity) problems
    solver.problem isa StiffnessTopOptProblem || throw(
        ArgumentError(
            "DisplacementFun can only be used with StiffnessTopOptProblem (structural mechanics). Got $(typeof(solver.problem))",
        ),
    )
    T = eltype(solver.u)
    dh = solver.problem.ch.dh
    k = ndofs_per_cell(dh)
    global_dofs = zeros(Int, k)
    dudx_tmp = zeros(T, length(solver.vars))
    return DisplacementFun(dudx_tmp, solver, global_dofs, 0, maxfevals)
end

"""
# Arguments
`x` = design variables

# Returns
displacement vector `u`
"""
function (dp::DisplacementFun{T})(x::PseudoDensities) where {T}
    @unpack solver, global_dofs = dp
    @unpack penalty, problem, xmin = solver
    dp.fevals >= dp.maxfevals && throw(
        ArgumentError(
            "DisplacementFun: maximum number of function evaluations ($(dp.maxfevals)) exceeded.",
        ),
    )
    dp.fevals += 1
    length(global_dofs) == ndofs_per_cell(solver.problem.ch.dh) || throw(
        DimensionMismatch(
            "DisplacementFun: global_dofs length $(length(global_dofs)) != ndofs_per_cell $(ndofs_per_cell(solver.problem.ch.dh))",
        ),
    )
    solver.vars .= x.x
    solver()
    return DisplacementResult(copy(solver.u))
end

"""
rrule for autodiff.
    
du/dxe = -K^-1 * dK/dxe * u
d(u)/d(x_e) = - K^-1 * d(K)/d(x_e) * u
            = - K^-1 * (Σ_ei d(ρ_ei)/d(x_e) * K_ei) * u
            = - K^-1 * [d(ρ_e)/d(x_e) * K_e * u]
d(u)/d(x_e)' * Δ = -d(ρ_e)/d(x_e) * u' * K_e * (K^-1 * Δ)

where d(u)/d(x) ∈ (nDof x nCell); d(u)/d(x)^T * Δ = (nCell x nDof) * (nDof x 1) -> nCell x 1
"""
function ChainRulesCore.rrule(dp::DisplacementFun, x::PseudoDensities)
    @unpack dudx_tmp, solver, global_dofs = dp
    @unpack penalty, problem, u, xmin = solver
    dh = getdh(problem)
    @unpack Kes = solver.elementinfo
    # Forward-pass
    # Cholesky factorisation
    u = dp(x)
    design = copy(x.x)
    penalty = copy(penalty)
    return u,
    Δ -> begin # v
        # Each pullback belongs to its forward design, even after another solve.
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        solver.vars .= design
        solver.penalty = copy(penalty)
        solver.xmin = xmin
        if hasproperty(Δ, :u)
            solver.rhs .= Δ.u
        else
            solver.rhs .= Δ
        end
        solver(false; assemble_f=false, rhs=solver.rhs, apply_inhomogeneous=false)
        dudx_tmp .= 0
        fes = solver.elementinfo.fes
        for e in eachindex(design)
            _, dρe = get_ρ_dρ(design[e], penalty, xmin)
            celldofs!(global_dofs, dh, e)
            # Use the full element stiffness matrix (not the BC-zeroed
            # `bcmatrix`) so the lift term K_fp·u_p enters the gradient when
            # the prescribed displacements are nonzero (see TemperatureFun).
            λ_e = solver.lhs[global_dofs]
            Keu = rawmatrix(Kes[e]) * u.u[global_dofs]
            # Penalized body forces contribute through dF/dx_e = dρ_e f_e.
            dudx_tmp[e] = dρe * (dot(fes[e], λ_e) - dot(Keu, λ_e))
        end
        # Copy: `dudx_tmp` is a reusable workspace buffer of `dp` and is
        # overwritten by the next evaluation/pullback.
        return NoTangent(), Tangent{typeof(x)}(; x=copy(dudx_tmp)) # J1' * v, J2' * v
    end
end
