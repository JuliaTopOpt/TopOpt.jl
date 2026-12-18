"""
    SolverResult

Abstract type for the result returned by an FEA solver.
"""
abstract type SolverResult end

# ============================================================================
# New Two-Layered Dispatch System
# ============================================================================

# Physics types - dispatch to different element matrix/assembly functions
"""
    AbstractPhysics

Abstract type for the physics model dispatched on by `GenericFEASolver`.
Subtypes: `LinearElasticity` (structural mechanics, `dim` DOFs/node) and
`HeatTransfer` (heat conduction, 1 DOF/node).
"""
abstract type AbstractPhysics end
"""
    LinearElasticity

Physics tag for structural-mechanics problems. Selects linear-elasticity
element matrices and assembly (dim DOFs per node).
"""
struct LinearElasticity <: AbstractPhysics end      # Structural mechanics (dim DOFs/node)
"""
    HeatTransfer

Physics tag for heat-conduction problems. Selects heat-transfer element
matrices and assembly (1 DOF per node).
"""
struct HeatTransfer <: AbstractPhysics end          # Heat conduction (1 DOF/node)

# Linear solver algorithm types
"""
    AbstractLinearSolver

Abstract type for the linear-system algorithm used inside `GenericFEASolver`.
Subtypes: `DirectSolver` (factorization), `CGAssemblySolver` (CG with an
assembled sparse matrix), `CGMatrixFreeSolver` (matrix-free CG).
"""
abstract type AbstractLinearSolver end
"""
    DirectSolver

Direct linear solver using Cholesky (or QR) factorization. The most robust
option for small to medium problems.
"""
struct DirectSolver <: AbstractLinearSolver end           # Factorization-based (Cholesky/QR)
"""
    CGAssemblySolver

Conjugate-gradient solver with an assembled sparse matrix. Suitable for larger
problems where a factorization is too expensive in memory.
"""
struct CGAssemblySolver <: AbstractLinearSolver end       # CG with assembled matrix
"""
    CGMatrixFreeSolver

Matrix-free conjugate-gradient solver. Applies element matrices on the fly and
supports homogeneous and inhomogeneous Dirichlet BCs with penalized mean
diagonal scaling. The global stiffness matrix is not assembled for the default
identity preconditioner or a `DiagonalPreconditioner`; other matrix-based
preconditioners assemble it on demand for their setup.
"""
struct CGMatrixFreeSolver <: AbstractLinearSolver end     # Matrix-free CG

# Export new abstractions
export AbstractPhysics, LinearElasticity, HeatTransfer
export AbstractLinearSolver, DirectSolver, CGAssemblySolver, CGMatrixFreeSolver

# ============================================================================
# Unified GenericFEASolver with Two-Layered Dispatch
# ============================================================================

# CGStateVariables type alias for cleaner code
const CGSV{T,V} = CGStateVariables{T,V}

# Unified solver type with orthogonal physics and linear solver parameters
"""
    GenericFEASolver

Unified FEA solver with orthogonal physics and linear-solver dispatch. Use the
`FEASolver` factory constructor instead of constructing this directly.
"""
mutable struct GenericFEASolver{
    T,
    Physics<:AbstractPhysics,
    Solver<:AbstractLinearSolver,
    TP1<:AbstractPenalty{T},
    TP2<:AbstractTopOptProblem,
    TG<:GlobalFEAInfo{T},
    TE<:ElementFEAInfo,
    Tu<:AbstractVector{T},
    Tc1<:Integer,
    Tc2<:CGSV{T,Tu},
    Tp2,
    Tc3,
} <: AbstractFEASolver
    problem::TP2
    globalinfo::TG
    elementinfo::TE
    u::Tu           # solution vector
    lhs::Tu
    rhs::Tu
    vars::Tu        # design variables
    penalty::TP1
    prev_penalty::TP1
    xmin::T
    qr::Bool        # use QR instead of Cholesky for Direct solver
    # CG-specific fields
    cg_max_iter::Tc1
    abstol::T
    cg_statevars::Tc2
    preconditioner::Tp2
    preconditioner_initialized::Base.RefValue{Bool}
    K_assembled::Bool
    K_assembled_vars::Vector{T}
    K_assembled_xmin::T
    K_assembled_penalty::TP1
    conv::Tc3
    # Matrix-free specific fields
    meandiag::T
    fixed_dofs::Vector{Int}
    free_dofs::Vector{Int}
    xes::Vector{Vector{T}}
end

export GenericFEASolver, cg_solve!

# Linear solver algorithm dispatch
# These functions dispatch on the linear solver type to solve the system

function _direct_factorization!(
    solver::GenericFEASolver{T,Physics,DirectSolver}, K; reuse_fact::Bool
) where {T,Physics}
    _K = K isa Symmetric ? K.data : K
    if solver.qr
        if reuse_fact
            fact = solver.globalinfo.qrK
            fact === nothing && throw(
                ArgumentError(
                    "reuse_fact=true requested but no valid QR factorization exists; solve once without reuse_fact after assembly, or use assemble_K=false to reuse the previous factorization.",
                ),
            )
            return fact
        end
        fact = qr(_K)
        solver.globalinfo.qrK = fact
        return fact
    else
        if reuse_fact
            fact = solver.globalinfo.cholK
            fact === nothing && throw(
                ArgumentError(
                    "reuse_fact=true requested but no valid Cholesky factorization exists; solve once without reuse_fact after assembly, or use assemble_K=false to reuse the previous factorization.",
                ),
            )
            return fact
        end
        cholK = cholesky(Symmetric(K); check=false)
        if issuccess(cholK)
            solver.globalinfo.cholK = cholK
            return cholK
        else
            @warn "The global matrix is not positive definite. Please check your boundary conditions."
            solver.globalinfo.cholK = nothing
            return nothing
        end
    end
end

function _ensure_direct_factorization!(
    solver::GenericFEASolver{T,Physics,DirectSolver}, K
) where {T,Physics}
    if solver.qr
        if solver.globalinfo.qrK === nothing
            _K = K isa Symmetric ? K.data : K
            solver.globalinfo.qrK = qr(_K)
        end
        return solver.globalinfo.qrK
    else
        if solver.globalinfo.cholK === nothing
            _direct_factorization!(solver, K; reuse_fact=false)
        end
        fact = solver.globalinfo.cholK
        fact === nothing && throw(
            ArgumentError(
                "solve_adjoint!: Cholesky factorization failed; the matrix is not positive definite.",
            ),
        )
        return fact
    end
end

# Direct solver (factorization-based)
function solve_system!(
    ::Type{DirectSolver},
    solver::GenericFEASolver{T,Physics,DirectSolver},
    K,
    f,
    lhs;
    reuse_fact=false,
    safe=false,
) where {T,Physics}
    if safe
        m = meandiag(K)
        modified = false
        for i in axes(K, 1)
            if K[i, i] ≈ zero(T)
                K[i, i] = m
                modified = true
            end
        end
        modified && TopOptProblems._invalidate_factorization!(solver.globalinfo)
    end
    fact = _direct_factorization!(solver, K; reuse_fact=reuse_fact)
    if fact === nothing
        lhs .= T(NaN)
        return true
    end
    lhs .= fact \ f
    return false
end

# Shared preconditioned-CG solve. Used by the assembled and matrix-free
# `solve_system!` methods (forward pass) and by the thermal adjoint
# `solve_adjoint!` in `Functions` so the CG setup (preconditioner init, lhs
# zeroing, and the `cg!` call) is written once.
"""
    cg_solve!(solver, op, rhs, lhs, precond_matrix; initially_zero=true)

Solve the linear system with the solver's preconditioned conjugate-gradient
settings, writing the solution into `lhs`.
"""
function cg_solve!(
    solver::GenericFEASolver{T,Physics,Solver},
    op,
    rhs,
    lhs,
    precond_matrix;
    initially_zero=true,
) where {T,Physics,Solver}
    @unpack cg_max_iter, abstol, cg_statevars, conv = solver
    @unpack preconditioner, preconditioner_initialized = solver
    if !(preconditioner === identity)
        if !preconditioner_initialized[]
            UpdatePreconditioner!(preconditioner, precond_matrix)
            preconditioner_initialized[] = true
        end
    end
    if initially_zero
        fill!(lhs, zero(T))
    end
    if conv isa EnergyCriteria
        conv.energy = zero(conv.energy)
        return _cg_solve_with_energy_criterion!(
            solver,
            op,
            rhs,
            lhs,
            preconditioner;
            cg_max_iter=cg_max_iter,
            abstol=abstol,
            cg_statevars=cg_statevars,
            initially_zero=initially_zero,
        )
    end
    if preconditioner === identity
        return cg!(
            lhs,
            op,
            rhs;
            abstol=abstol,
            maxiter=cg_max_iter,
            log=false,
            statevars=cg_statevars,
            initially_zero=initially_zero,
        )
    else
        return cg!(
            lhs,
            op,
            rhs;
            abstol=abstol,
            maxiter=cg_max_iter,
            log=false,
            statevars=cg_statevars,
            initially_zero=initially_zero,
            Pl=preconditioner,
        )
    end
end

# IterativeSolvers 0.9's `cg_iterator!` terminates as soon as its built-in
# residual criterion holds, so an energy test layered on top of that iterator
# can never delay termination (and thus cannot affect stopping). Run the
# preconditioned conjugate-gradient recurrence directly and stop only when
# both the residual criterion and the energy test hold.
function _cg_solve_with_energy_criterion!(
    solver, op, rhs, lhs, preconditioner; cg_max_iter, abstol, cg_statevars, initially_zero
)
    T = eltype(lhs)
    conv = solver.conv
    x = lhs
    r = cg_statevars.r
    p = cg_statevars.u
    Ap = cg_statevars.c
    if initially_zero
        fill!(x, zero(T))
    end
    copyto!(r, rhs)
    if !initially_zero
        mul!(Ap, op, x)
        r .-= Ap
    end
    residual = norm(r)
    tol = max(sqrt(eps(real(T))) * residual, abstol)
    residual == zero(residual) && return nothing

    fill!(p, zero(T))
    has_preconditioner = !(preconditioner === identity)
    prev_residual = residual
    rho_prev = zero(real(T))
    iteration = 0
    while iteration < cg_max_iter
        if has_preconditioner
            ldiv!(Ap, preconditioner, r)
            rho = dot(Ap, r)
            beta = iteration == 0 ? zero(T) : rho / rho_prev
            p .= Ap .+ beta .* p
            mul!(Ap, op, p)
            denom = dot(p, Ap)
            isfinite(denom) && !iszero(denom) || throw(
                ArgumentError(
                    "EnergyCriteria CG breakdown: p'Ap = $denom is zero or non-finite."
                ),
            )
            alpha = rho / denom
            x .+= alpha .* p
            r .-= alpha .* Ap
            rho_prev = rho
        else
            beta = iteration == 0 ? zero(T) : (residual / prev_residual)^2
            p .= r .+ beta .* p
            mul!(Ap, op, p)
            denom = dot(p, Ap)
            isfinite(denom) && !iszero(denom) || throw(
                ArgumentError(
                    "EnergyCriteria CG breakdown: p'Ap = $denom is zero or non-finite."
                ),
            )
            alpha = residual^2 / denom
            x .+= alpha .* p
            r .-= alpha .* Ap
        end
        iteration += 1
        prev_residual = residual
        residual = norm(r)
        energy_ok = _energy_criterion_converged(op, x, r, tol, conv)
        residual_ok = residual ≤ tol
        if energy_ok && residual_ok
            break
        end
    end
    return nothing
end

# CG with assembled matrix
function solve_system!(
    ::Type{CGAssemblySolver},
    solver::GenericFEASolver{T,Physics,CGAssemblySolver},
    K,
    f,
    lhs;
    safe=false,
    initially_zero=true,
    kwargs...,
) where {T,Physics}
    if safe
        m = meandiag(K)
        for i in axes(K, 1)
            if K[i, i] ≈ zero(T)
                K[i, i] = m
            end
        end
    end

    _K = K isa Symmetric ? K.data : K
    # `initially_zero=true` tells IterativeSolvers' cg! that `iszero(lhs)` so
    # it can skip one matvec when forming the initial residual. The caller
    # reuses `solver.u` as `lhs`, which holds the previous solution, so the
    # assumption is violated and CG silently accumulates the new solution on
    # top of the old one. Zero `lhs` to honor the contract.
    op = MatrixOperator(_K, f, solver.conv)
    return cg_solve!(solver, op, f, lhs, _K; initially_zero=initially_zero)
end

# Mean diagonal of the penalized assembled stiffness matrix (the value
# Ferrite's `apply!` uses on prescribed rows).
function _penalized_meandiag(solver::GenericFEASolver{T,Physics}) where {T,Physics}
    elementinfo = solver.elementinfo
    vars = solver.vars
    penalty = getpenalty(solver)
    xmin = solver.xmin
    total = zero(T)
    for i in eachindex(elementinfo.Kes)
        px = if PENALTY_BEFORE_INTERPOLATION
            density(penalty(vars[i]), xmin)
        else
            penalty(density(vars[i], xmin))
        end
        total += px * sumdiag(rawmatrix(elementinfo.Kes[i]))
    end
    return abs(total) / length(solver.u)
end
function _matrix_free_meandiag(
    solver::GenericFEASolver{T,Physics,CGMatrixFreeSolver}
) where {T,Physics}
    return _penalized_meandiag(solver)
end

function _matrix_free_condensed_diagonal(
    solver::GenericFEASolver{T,Physics,CGMatrixFreeSolver}
) where {T,Physics}
    @unpack elementinfo, vars, xmin, fixed_dofs = solver
    cell_dofs = elementinfo.metadata.cell_dofs
    penalty = getpenalty(solver)
    diag = zeros(T, length(solver.u))
    for i in eachindex(elementinfo.Kes)
        px = if PENALTY_BEFORE_INTERPOLATION
            density(penalty(vars[i]), xmin)
        else
            penalty(density(vars[i], xmin))
        end
        Ke = bcmatrix(elementinfo.Kes[i])
        for local_dof in axes(Ke, 1)
            diag[cell_dofs[local_dof, i]] += px * Ke[local_dof, local_dof]
        end
    end
    M = _penalized_meandiag(solver)
    for dof in fixed_dofs
        diag[dof] = M
    end
    return diag
end

function _matrix_free_operator(
    solver::GenericFEASolver{T,Physics,CGMatrixFreeSolver}, f, meandiag
) where {T,Physics}
    @unpack elementinfo, vars, xmin, fixed_dofs, free_dofs, xes = solver
    return MatrixFreeOperator(
        f,
        elementinfo,
        meandiag,
        vars,
        xes,
        fixed_dofs,
        free_dofs,
        xmin,
        getpenalty(solver),
        solver.conv,
    )
end

function solve_system!(
    ::Type{CGMatrixFreeSolver},
    solver::GenericFEASolver{T,Physics,CGMatrixFreeSolver},
    K,
    f,
    lhs;
    initially_zero=true,
    kwargs...,
) where {T,Physics}
    _K = K isa Symmetric ? K.data : K
    meandiag = _matrix_free_meandiag(solver)
    solver.meandiag = meandiag

    if solver.preconditioner isa Preconditioners.DiagonalPreconditioner &&
        !solver.preconditioner_initialized[]
        diagonal = Diagonal(_matrix_free_condensed_diagonal(solver))
        UpdatePreconditioner!(solver.preconditioner, diagonal)
        solver.preconditioner_initialized[] = true
    end

    operator = _matrix_free_operator(solver, f, meandiag)
    return cg_solve!(solver, operator, f, lhs, _K; initially_zero=initially_zero)
end

function _reset_preconditioner!(solver::GenericFEASolver)
    if !(solver.preconditioner === identity)
        solver.preconditioner_initialized[] = false
    end
    return nothing
end

function _same_penalty_state(a, b)
    typeof(a) === typeof(b) || return false
    a === b && return true
    if a isa Number ||
        a isa Symbol ||
        a isa AbstractString ||
        a isa AbstractArray ||
        a isa AbstractDict ||
        a === nothing
        return a == b
    end
    for field in fieldnames(typeof(a))
        _same_penalty_state(getfield(a, field), getfield(b, field)) || return false
    end
    return true
end

function _record_assembly!(solver::GenericFEASolver)
    copyto!(solver.K_assembled_vars, solver.vars)
    solver.K_assembled_xmin = solver.xmin
    solver.K_assembled_penalty = deepcopy(solver.penalty)
    solver.K_assembled = true
    return nothing
end

function _can_skip_global_K_assembly(
    solver::GenericFEASolver{T,Physics,Solver}
) where {T,Physics,Solver}
    Solver === CGMatrixFreeSolver || return false
    preconditioner = solver.preconditioner
    return preconditioner === identity ||
           preconditioner isa Preconditioners.DiagonalPreconditioner
end

function _ensure_global_matrix_pattern!(
    solver::GenericFEASolver{T,Physics,Solver}
) where {T,Physics,Solver}
    Solver === CGMatrixFreeSolver || return nothing
    K = solver.globalinfo.K
    Kdata = K isa Symmetric ? K.data : K
    if nnz(Kdata) == 0
        solver.globalinfo.K = TopOptProblems.initialize_K(solver.problem)
    end
    return nothing
end

function _apply_matrix_free_bcs!(f::AbstractVector, s, apply_inhomogeneous::Bool)
    ch = s.problem.ch
    if apply_inhomogeneous && any(x -> !iszero(x), ch.inhomogeneities)
        M = _penalized_meandiag(s)
        matrix_free_apply2f!(
            f, s.elementinfo, M, s.vars, s.problem, getpenalty(s), s.xmin, false
        )
    else
        apply_zero!(f, ch)
    end
    return f
end

function _apply_custom_rhs_bcs!(rhs::AbstractVector, s, apply_inhomogeneous::Bool)
    return _apply_matrix_free_bcs!(copy(rhs), s, apply_inhomogeneous)
end

function _assemble_step!(
    s::GenericFEASolver, assemble_K::Bool, assemble_f::Bool, apply_inhomogeneous::Bool
)
    assemble_K || return nothing
    if _can_skip_global_K_assembly(s)
        if assemble_f
            assemble_f!(
                s.globalinfo.f, s.problem, s.elementinfo, s.vars, getpenalty(s), s.xmin
            )
            _apply_matrix_free_bcs!(s.globalinfo.f, s, apply_inhomogeneous)
        end
    else
        _ensure_global_matrix_pattern!(s)
        assemble!(
            s.globalinfo,
            s.problem,
            s.elementinfo,
            s.vars,
            getpenalty(s),
            s.xmin;
            assemble_f=assemble_f,
        )
    end
    _reset_preconditioner!(s)
    _record_assembly!(s)
    return nothing
end

"""
    (s::GenericFEASolver)(reuse_fact::Bool=false, Val{safe}=Val(false);
        assemble_K=true, assemble_f=true, rhs=nothing, lhs=nothing,
        apply_inhomogeneous=true, kwargs...)

Solve the FEA system for the current design variables `s.vars`. `reuse_fact=true`
reuses the existing factorization or preconditioner and fails fast when no valid
factorization exists. `assemble_K=false` skips stiffness assembly and requires a
prior solve with `assemble_K=true` and an unchanged design. When
`assemble_f=false`, an explicit `rhs` keyword (for example `solver.rhs`) must be
supplied so that no stale right-hand side is solved silently. Custom right-hand
sides enforce the problem's boundary conditions; with `apply_inhomogeneous=true`
(nonzero Dirichlet values) the inhomogeneous lift is applied consistently, while
`apply_inhomogeneous=false` solves with homogeneous (zero) prescribed values
(the tangent/adjoint convention). For `CGMatrixFreeSolver` with the identity or
a diagonal preconditioner, `assemble_K=true` assembles only the load vector and
boundary conditions; the global stiffness matrix is not assembled.
"""
function (s::GenericFEASolver{T,Physics,Solver})(
    reuse_fact::Bool=false,
    (::Type{Val{safe}})=Val{false};
    assemble_K=true,
    assemble_f=true,
    rhs=nothing,
    lhs=nothing,
    apply_inhomogeneous::Bool=true,
    kwargs...,
) where {T,Physics,Solver,safe}
    if !assemble_K
        if !s.K_assembled
            throw(
                ArgumentError(
                    "assemble_K=false requires a prior solve with assemble_K=true; the system has not been set up yet.",
                ),
            )
        end
        if s.vars != s.K_assembled_vars ||
            s.xmin != s.K_assembled_xmin ||
            !_same_penalty_state(s.penalty, s.K_assembled_penalty)
            throw(
                ArgumentError(
                    "assemble_K=false requires the design variables, xmin, and penalty to be unchanged since the last assembly. Call with assemble_K=true to reassemble.",
                ),
            )
        end
    end

    if rhs === nothing
        if assemble_f
            rhs = s.globalinfo.f
        else
            throw(
                ArgumentError(
                    "assemble_f=false requires an explicit rhs keyword (for example rhs=solver.rhs); refusing to solve a potentially stale right-hand side.",
                ),
            )
        end
    end
    n = length(s.u)

    if ndims(rhs) == 2
        size(rhs, 1) == n || throw(
            DimensionMismatch(
                "rhs has $(size(rhs, 1)) rows; expected $n (number of DOFs)."
            ),
        )
        size(rhs, 2) >= 1 ||
            throw(DimensionMismatch("rhs must have at least one column; got $(size(rhs))."))
        if lhs === nothing
            lhs = assemble_f ? s.u : s.lhs
        end
        if lhs isa AbstractMatrix
            size(lhs) == size(rhs) || throw(
                DimensionMismatch(
                    "lhs has size $(size(lhs)); expected $(size(rhs)) to match rhs."
                ),
            )
        elseif lhs isa AbstractVector
            size(rhs, 2) == 1 || throw(
                ArgumentError(
                    "Matrix rhs with $(size(rhs, 2)) columns requires a matrix lhs of size ($n, $(size(rhs, 2))); got a vector lhs of length $(length(lhs)).",
                ),
            )
            length(lhs) == n || throw(
                DimensionMismatch(
                    "lhs has length $(length(lhs)); expected $n (number of DOFs)."
                ),
            )
        else
            throw(
                ArgumentError(
                    "lhs must be an AbstractVector or AbstractMatrix, got $(typeof(lhs))."
                ),
            )
        end
        custom_rhs = rhs !== s.globalinfo.f
        _assemble_step!(s, assemble_K, assemble_f, apply_inhomogeneous)

        first_col = first(axes(rhs, 2))
        for j in axes(rhs, 2)
            rhs_j = if custom_rhs
                _apply_custom_rhs_bcs!(rhs[:, j], s, apply_inhomogeneous)
            else
                copy(rhs[:, j])
            end
            lhs_j = lhs isa AbstractMatrix ? @view(lhs[:, j]) : lhs
            if Solver === DirectSolver
                solve_system!(
                    Solver,
                    s,
                    s.globalinfo.K,
                    rhs_j,
                    lhs_j;
                    reuse_fact=(j > first_col || reuse_fact),
                    safe=safe,
                )
            else
                fill!(lhs_j, zero(T))
                solve_system!(
                    Solver,
                    s,
                    s.globalinfo.K,
                    rhs_j,
                    lhs_j;
                    reuse_fact=(j > first_col || reuse_fact),
                    safe=safe,
                    kwargs...,
                )
            end
        end
        return nothing
    elseif ndims(rhs) == 1
        length(rhs) == n || throw(
            DimensionMismatch(
                "rhs has length $(length(rhs)); expected $n (number of DOFs)."
            ),
        )
        if lhs === nothing
            lhs = assemble_f ? s.u : s.lhs
        end
        if lhs isa AbstractVector
            length(lhs) == n || throw(
                DimensionMismatch(
                    "lhs has length $(length(lhs)); expected $n (number of DOFs)."
                ),
            )
            lhs_vec = lhs
        elseif lhs isa AbstractMatrix
            size(lhs) == (n, 1) || throw(
                DimensionMismatch(
                    "lhs has size $(size(lhs)); expected ($n, 1) for a vector rhs."
                ),
            )
            lhs_vec = @view lhs[:, 1]
        else
            throw(
                ArgumentError(
                    "lhs must be an AbstractVector or AbstractMatrix, got $(typeof(lhs))."
                ),
            )
        end
        custom_rhs = rhs !== s.globalinfo.f
        if custom_rhs
            rhs = _apply_custom_rhs_bcs!(rhs, s, apply_inhomogeneous)
        end
        _assemble_step!(s, assemble_K, assemble_f, apply_inhomogeneous)

        solve_system!(
            Solver,
            s,
            s.globalinfo.K,
            rhs,
            lhs_vec;
            reuse_fact=reuse_fact,
            safe=safe,
            kwargs...,
        )
        return nothing
    else
        throw(
            ArgumentError(
                "rhs must be an AbstractVector or AbstractMatrix, got an array with $(ndims(rhs)) dimensions.",
            ),
        )
    end
end

# Show methods
function Base.show(
    io::IO,
    ::MIME{Symbol("text/plain")},
    ::GenericFEASolver{T,LinearElasticity,DirectSolver},
) where {T}
    return println(io, "TopOpt direct structural solver (GenericFEASolver)")
end
function Base.show(
    io::IO, ::MIME{Symbol("text/plain")}, ::GenericFEASolver{T,HeatTransfer,DirectSolver}
) where {T}
    return println(io, "TopOpt direct heat transfer solver (GenericFEASolver)")
end
function Base.show(
    io::IO,
    ::MIME{Symbol("text/plain")},
    ::GenericFEASolver{T,LinearElasticity,CGAssemblySolver},
) where {T}
    return println(io, "TopOpt CG with assembly structural solver (GenericFEASolver)")
end
function Base.show(
    io::IO,
    ::MIME{Symbol("text/plain")},
    ::GenericFEASolver{T,HeatTransfer,CGAssemblySolver},
) where {T}
    return println(io, "TopOpt CG with assembly heat transfer solver (GenericFEASolver)")
end
function Base.show(
    io::IO,
    ::MIME{Symbol("text/plain")},
    ::GenericFEASolver{T,LinearElasticity,CGMatrixFreeSolver},
) where {T}
    return println(io, "TopOpt matrix-free CG structural solver (GenericFEASolver)")
end
function Base.show(
    io::IO,
    ::MIME{Symbol("text/plain")},
    ::GenericFEASolver{T,HeatTransfer,CGMatrixFreeSolver},
) where {T}
    return println(io, "TopOpt matrix-free CG heat transfer solver (GenericFEASolver)")
end

Utilities.getpenalty(solver::AbstractFEASolver) = solver.penalty
function Utilities.setpenalty!(solver::AbstractFEASolver, p)
    solver.prev_penalty = deepcopy(solver.penalty)
    if p isa AbstractPenalty
        solver.penalty = p
    elseif p isa Number
        setpenalty!(solver.penalty, p)
    else
        throw(ArgumentError("Unsupported penalty value $p."))
    end
    solver.K_assembled = false
    return solver
end
Utilities.getprevpenalty(solver::AbstractFEASolver) = solver.prev_penalty

default_quad_order(::TrussProblem) = 1

function default_quad_order(problem)
    if TopOptProblems.getdim(problem) == 2 &&
       TopOptProblems.nnodespercell(problem) in (3, 6) ||
        TopOptProblems.getdim(problem) == 3 &&
       TopOptProblems.nnodespercell(problem) in (4, 10)
        return 3
    end
    if TopOptProblems.getgeomorder(problem) == 2
        return 6
    else
        return 4
    end
end

# ============================================================================
# Physics Type Inference from Problem Type
# ============================================================================

# Trait function to infer physics type from problem type
physics_type(::StiffnessTopOptProblem) = LinearElasticity
physics_type(::HeatTransferTopOptProblem) = HeatTransfer

# ============================================================================
# Unified FEASolver Factory with Two-Layered Dispatch
# ============================================================================

# New unified constructor with physics and solver type parameters
"""
    FEASolver(Physics, Solver, problem; kwargs...) -> GenericFEASolver
    FEASolver(Solver, problem; kwargs...) -> GenericFEASolver

Factory constructor for the unified FEA solver. The second form infers the
physics type from the problem type. Keyword arguments: `quad_order`, `xmin`,
`penalty`, `prev_penalty`, `qr`, `cg_max_iter`, `abstol`, `preconditioner`,
`conv`.
"""
function FEASolver(
    ::Type{Physics},
    ::Type{Solver},
    problem::AbstractTopOptProblem;
    quad_order=default_quad_order(problem),
    xmin=nothing,
    penalty=nothing,
    prev_penalty=nothing,
    qr=false,
    # CG options
    cg_max_iter=700,
    abstol=nothing,
    preconditioner=identity,
    # Matrix-free options
    conv=DefaultCriteria(),
    kwargs...,
) where {Physics<:AbstractPhysics,Solver<:AbstractLinearSolver}
    T = TopOptProblems.floattype(problem)
    _xmin = xmin === nothing ? T(1) / 1000 : T(xmin)
    _penalty = penalty === nothing ? PowerPenaltyFun{T}(1) : penalty
    _prev_penalty = prev_penalty === nothing ? deepcopy(_penalty) : prev_penalty
    _abstol = abstol === nothing ? T(1e-7) : T(abstol)

    # Build element matrices based on physics type
    elementinfo = ElementFEAInfo(problem, quad_order, Val{:Static})

    if Solver === CGMatrixFreeSolver
        n = ndofs(problem.ch.dh)
        globalinfo = GlobalFEAInfo(Symmetric(spzeros(T, n, n)), zeros(T, n))
    else
        globalinfo = GlobalFEAInfo(problem)
    end

    u = zeros(T, ndofs(problem.ch.dh))
    lhs = similar(u)
    rhs = similar(u)
    # vars stores the full density vector (length = number of elements)
    # Use FixedElementProjectorFun to map free variables to this full vector
    vars = fill(one(T), getncells(problem.ch.dh.grid))

    # Build CG state variables for CG-based solvers
    cg_statevars = CGStateVariables{T,typeof(u)}(copy(u), similar(u), similar(u))

    # Matrix-free solvers recompute `meandiag` from the penalized element
    # matrices on every solve (see `_matrix_free_meandiag`), matching the mean
    # diagonal Ferrite's `apply!` uses for prescribed rows.
    if Solver === CGMatrixFreeSolver
        meandiag = zero(T)
        xes = deepcopy(elementinfo.fes)
        fixed_dofs = problem.ch.prescribed_dofs
        free_dofs = setdiff(eachindex(u), fixed_dofs)
    else
        meandiag = zero(T)
        xes = Vector{Vector{T}}[]
        fixed_dofs = Int[]
        free_dofs = Int[]
    end

    return GenericFEASolver{
        T,
        Physics,
        Solver,
        typeof(_penalty),
        typeof(problem),
        typeof(globalinfo),
        typeof(elementinfo),
        typeof(u),
        typeof(cg_max_iter),
        typeof(cg_statevars),
        typeof(preconditioner),
        typeof(conv),
    }(
        problem,
        globalinfo,
        elementinfo,
        u,
        lhs,
        rhs,
        vars,
        _penalty,
        _prev_penalty,
        _xmin,
        qr,
        cg_max_iter,
        _abstol,
        cg_statevars,
        preconditioner,
        Ref(false),
        false,
        copy(vars),
        _xmin,
        deepcopy(_penalty),
        conv,
        meandiag,
        fixed_dofs,
        free_dofs,
        xes,
    )
end

# ============================================================================
# Physics-Inferred FEASolver Constructors
# ============================================================================
# These constructors automatically infer the physics type from the problem type

# Direct solver with physics inferred from problem type
function FEASolver(::Type{DirectSolver}, problem::AbstractTopOptProblem; kwargs...)
    return FEASolver(physics_type(problem), DirectSolver, problem; kwargs...)
end

# CG MatrixFree solver with physics inferred from problem type
function FEASolver(::Type{CGAssemblySolver}, problem::AbstractTopOptProblem; kwargs...)
    return FEASolver(physics_type(problem), CGAssemblySolver, problem; kwargs...)
end

function FEASolver(::Type{CGMatrixFreeSolver}, problem::AbstractTopOptProblem; kwargs...)
    return FEASolver(physics_type(problem), CGMatrixFreeSolver, problem; kwargs...)
end

# Physics-inferred constructor for a user-defined linear solver (any subtype of
# `AbstractLinearSolver`). The concrete constructors above are more specific and
# take precedence; this fallback lets custom solvers be built with the same
# `FEASolver(Solver, problem)` call form.
function FEASolver(
    ::Type{S}, problem::AbstractTopOptProblem; kwargs...
) where {S<:AbstractLinearSolver}
    return FEASolver(physics_type(problem), S, problem; kwargs...)
end

# Export new FEASolver methods
export FEASolver

# simulate convenience wrapper
struct LinearElasticityResult{Tc,Tu}
    comp::Tc
    u::Tu
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::LinearElasticityResult)
    return println(io, "TopOpt linear elasticity result")
end

"""
    simulate(solver, x)

Run a forward FEA solve for the design `x` and return the displacement/temperature
field. Convenience wrapper around the solver call operator.
"""
function simulate(
    problem::StiffnessTopOptProblem,
    topology=ones(getncells(TopOptProblems.getdh(problem).grid));
    round=true,
    hard=true,
    xmin=0.001,
    safe=true,
)
    if round
        if hard
            solver = FEASolver(DirectSolver, problem; xmin=0.0)
        else
            solver = FEASolver(DirectSolver, problem; xmin=xmin)
        end
    else
        solver = FEASolver(DirectSolver, problem; xmin=xmin)
    end
    vars = solver.vars
    fill_vars!(vars, topology; round=round)
    solver(false, Val{safe})
    comp = dot(solver.u, solver.globalinfo.f)
    return LinearElasticityResult(comp, copy(solver.u))
end

function fill_vars!(vars::Array, topology; round)
    if round
        vars .= Base.round.(topology)
    else
        copyto!(vars, topology)
    end
    return vars
end

export simulate
