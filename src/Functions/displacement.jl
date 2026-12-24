"""
    DisplacementFun(solver::AbstractFEASolver)

Differentiable vector-valued nodal displacement response. Evaluating
`u = disp(PseudoDensities(x))` sets the solver design to `x`, solves the
equilibrium problem, and returns a `DisplacementResult` wrapping the full
displacement vector `u(x)` (one entry per degree of freedom).

For a linear `GenericFEASolver`, the linear system `K(x) u = f` is solved.
For a `NonlinearFEASolver`, `DisplacementFun(solver)` returns a
[`NonlinearDisplacementFun`](@ref) that solves the nonlinear equilibrium
`R(x, u) = 0`. The result is a vector-valued response used to build stress and
buckling quantities (`StressTensorFun`, `TrussStressFun`,
`ContinuumElementKσFun`, ...) and arbitrary differentiable functions of the
displacement. It is not itself a scalar objective: use [`ComplianceFun`](@ref)
(linear) or [`NonlinearComplianceFun`](@ref) (nonlinear) for scalar external
work, or [`OutputDisplacementFun`](@ref) for a scalar weighted output
displacement.

The adjoint-based gradient solves `K λ = Δu` (reusing the forward
factorization, or the converged tangent for a nonlinear solver) and computes
`du/dx_e = -dρ_e/dx_e · u_eᵀ K_e λ`. See [BendsoeSigmund2003](@cite) §2.1 for
the adjoint method in topology optimization.
"""
mutable struct DisplacementFun{T,Ts<:AbstractFEASolver} <: AbstractFunction{T}
    solver::Ts
    fevals::Int
    maxfevals::Int
    has_body_force::Bool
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
    has_body_force = _has_body_force(solver.elementinfo.fes)
    return DisplacementFun{T,typeof(solver)}(solver, 0, maxfevals, has_body_force)
end

"""
# Arguments
`x` = design variables

# Returns
displacement vector `u`
"""
function (dp::DisplacementFun{T})(x::PseudoDensities) where {T}
    @unpack solver = dp
    dp.fevals >= dp.maxfevals && throw(
        ArgumentError(
            "DisplacementFun: maximum number of function evaluations ($(dp.maxfevals)) exceeded.",
        ),
    )
    dp.fevals += 1
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "DisplacementFun: expected $ncells design variables, got $(length(x.x))."
        ),
    )
    solver.vars .= x.x
    solver()
    return DisplacementResult(copy(solver.u))
end

"""
Snapshot the solver state needed to rerun a solve for a forward design without
reassembling or refactorizing the stiffness matrix.

The snapshot keeps the design variables, penalty state, assembled-matrix
metadata, and the forward factorization (`DirectSolver`) or assembled matrix
values (`CGAssemblySolver`). `CGMatrixFreeSolver` rebuilds its operator from the
restored design variables.
"""
function _snapshot_solver_state(solver)
    return (
        design=copy(solver.vars),
        penalty=copy(solver.penalty),
        xmin=solver.xmin,
        K_assembled=solver.K_assembled,
        K_assembled_vars=copy(solver.K_assembled_vars),
        K_assembled_penalty=copy(solver.K_assembled_penalty),
        K_assembled_xmin=solver.K_assembled_xmin,
        cholK=solver.globalinfo.cholK,
        qrK=solver.globalinfo.qrK,
        K_nzval=_snapshot_K_nzval(solver),
    )
end

_snapshot_K_nzval(::Any) = nothing
function _snapshot_K_nzval(solver::GenericFEASolver{<:Any,<:Any,CGAssemblySolver})
    K = solver.globalinfo.K
    _K = K isa Symmetric ? K.data : K
    return _K isa SparseMatrixCSC ? copy(_K.nzval) : copy(vec(_K))
end

function _restore_solver_state!(solver, state)
    state.K_assembled || throw(
        ArgumentError(
            "Cannot restore forward solver state: the forward solve did not record an assembled stiffness system.",
        ),
    )
    length(solver.vars) == length(state.design) || throw(
        DimensionMismatch(
            "Cannot restore forward solver state: design length changed from $(length(state.design)) to $(length(solver.vars)).",
        ),
    )
    copyto!(solver.vars, state.design)
    Utilities._restore_penalty!(solver.penalty, state.penalty)
    solver.xmin = state.xmin

    if solver isa GenericFEASolver{<:Any,<:Any,DirectSolver}
        if solver.qr
            state.qrK === nothing && throw(
                ArgumentError(
                    "Cannot restore forward solver state: no QR factorization was recorded.",
                ),
            )
        else
            state.cholK === nothing && throw(
                ArgumentError(
                    "Cannot restore forward solver state: no Cholesky factorization was recorded.",
                ),
            )
        end
        solver.globalinfo.cholK = state.cholK
        solver.globalinfo.qrK = state.qrK
    elseif solver isa GenericFEASolver{<:Any,<:Any,CGAssemblySolver}
        state.K_nzval === nothing && throw(
            ArgumentError(
                "Cannot restore forward solver state: no assembled matrix snapshot was recorded.",
            ),
        )
        K = solver.globalinfo.K
        _K = K isa Symmetric ? K.data : K
        if _K isa SparseMatrixCSC
            length(_K.nzval) == length(state.K_nzval) || throw(
                DimensionMismatch(
                    "Cannot restore forward solver state: sparse matrix storage length changed.",
                ),
            )
            copyto!(_K.nzval, state.K_nzval)
        else
            length(vec(_K)) == length(state.K_nzval) || throw(
                DimensionMismatch(
                    "Cannot restore forward solver state: matrix storage length changed.",
                ),
            )
            copyto!(vec(_K), state.K_nzval)
        end
    end

    length(solver.K_assembled_vars) == length(state.K_assembled_vars) || throw(
        DimensionMismatch(
            "Cannot restore forward solver state: assembled design length changed."
        ),
    )
    copyto!(solver.K_assembled_vars, state.K_assembled_vars)
    Utilities._restore_penalty!(solver.K_assembled_penalty, state.K_assembled_penalty)
    solver.K_assembled_xmin = state.K_assembled_xmin
    solver.K_assembled = true
    if !(solver.preconditioner === identity)
        solver.preconditioner_initialized[] = false
    end

    ok =
        solver.K_assembled &&
        solver.vars == solver.K_assembled_vars &&
        solver.xmin == solver.K_assembled_xmin &&
        TopOpt.FEA._same_penalty_state(solver.penalty, solver.K_assembled_penalty)
    ok || throw(
        ArgumentError(
            "Failed to restore forward solver state consistently; refusing to solve an adjoint system with a mismatched operator.",
        ),
    )
    return solver
end

function _solve_restored_state!(solver, rhs)
    if solver isa GenericFEASolver{<:Any,<:Any,DirectSolver}
        solver(true; assemble_K=false, assemble_f=false, rhs=rhs, apply_inhomogeneous=false)
    else
        solver(
            false; assemble_K=false, assemble_f=false, rhs=rhs, apply_inhomogeneous=false
        )
    end
    return solver.lhs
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
function ChainRulesCore.rrule(dp::DisplacementFun{T}, x::PseudoDensities) where {T}
    solver = dp.solver
    u = dp(x)
    state = _snapshot_solver_state(solver)
    design = state.design
    penalty = state.penalty
    xmin = state.xmin
    problem = solver.problem
    cell_dofs = problem.metadata.cell_dofs
    Kes = solver.elementinfo.Kes
    raw_fes = solver.elementinfo.fes
    fes = (dp.has_body_force || _has_body_force(raw_fes)) ? raw_fes : nothing
    return u,
    Δ -> begin
        # Each pullback belongs to its forward design, even after another solve.
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        rhs = hasproperty(Δ, :u) ? Δ.u : Δ
        rhs isa AbstractVector || throw(
            ArgumentError(
                "DisplacementFun rrule: expected an AbstractVector cotangent, got $(typeof(rhs)).",
            ),
        )
        _restore_solver_state!(solver, state)
        _solve_restored_state!(solver, rhs)
        λ = solver.lhs
        dudx = similar(design)
        for e in axes(cell_dofs, 2)
            _, dρe = get_ρ_dρ(design[e], penalty, xmin)
            Ke = rawmatrix(Kes[e])
            stiff_term = zero(T)
            load_term = zero(T)
            for v in axes(Ke, 1)
                lv = λ[cell_dofs[v, e]]
                if fes !== nothing
                    load_term += fes[e][v] * lv
                end
                for w in axes(Ke, 2)
                    stiff_term += lv * Ke[v, w] * u.u[cell_dofs[w, e]]
                end
            end
            # Use the full element stiffness matrix (not the BC-zeroed
            # `bcmatrix`) so the lift term K_fp·u_p enters the gradient when
            # the prescribed displacements are nonzero.
            dudx[e] = dρe * (load_term - stiff_term)
        end
        return NoTangent(), Tangent{typeof(x)}(; x=dudx)
    end
end
