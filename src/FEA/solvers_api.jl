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

Matrix-free conjugate-gradient solver. Avoids assembling the global stiffness
matrix entirely, applying element matrices on the fly. Does not yet support
inhomogeneous Dirichlet BCs.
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
        for i in axes(K, 1)
            if K[i, i] ≈ zero(T)
                K[i, i] = m
            end
        end
    end
    if !reuse_fact
        if solver.qr
            solver.globalinfo.qrK = qr(K.data)
        else
            cholK = cholesky(Symmetric(K); check=false)
            if issuccess(cholK)
                solver.globalinfo.cholK = cholK
            else
                @warn "The global matrix is not positive definite. Please check your boundary conditions."
                lhs .= T(NaN)
                return true
            end
        end
    end
    fact = solver.qr ? solver.globalinfo.qrK : solver.globalinfo.cholK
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

# IterativeSolvers 0.9's `cg!`/`cg_iterator!` stop on the built-in residual
# criterion only (`done(it, i) = i ≥ maxiter || it.residual ≤ it.tol`); the
# `isconverged` hook that `EnergyCriteria` extends is never consulted. Drive
# the iteration manually and test the energy-based stopping test after every
# iteration so that `conv=EnergyCriteria()` has an actual effect.
function _cg_solve_with_energy_criterion!(
    solver, op, rhs, lhs, preconditioner; cg_max_iter, abstol, cg_statevars, initially_zero
)
    if preconditioner === identity
        iterable = IterativeSolvers.cg_iterator!(
            lhs,
            op,
            rhs;
            abstol=abstol,
            maxiter=cg_max_iter,
            statevars=cg_statevars,
            initially_zero=initially_zero,
        )
    else
        iterable = IterativeSolvers.cg_iterator!(
            lhs,
            op,
            rhs,
            preconditioner;
            abstol=abstol,
            maxiter=cg_max_iter,
            statevars=cg_statevars,
            initially_zero=initially_zero,
        )
    end
    for (iteration, residual) in enumerate(iterable)
        # Consult the energy-based test (which also updates `conv.energy`).
        # Break early only when *both* the energy test and the built-in
        # residual test hold: the energy change per CG iteration scales like
        # ‖r‖², so the energy test alone can fire far earlier than a
        # residual-based stopping rule and would degrade the solution. With
        # the conjunction the energy criterion can only tighten convergence,
        # never loosen it relative to the default criterion.
        IterativeSolvers.isconverged(iterable) &&
            IterativeSolvers.converged(iterable) &&
            break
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

# Matrix-free CG
function solve_system!(
    ::Type{CGMatrixFreeSolver},
    solver::GenericFEASolver{T,Physics,CGMatrixFreeSolver},
    K,
    f,
    lhs;
    initially_zero=true,
    kwargs...,
) where {T,Physics}
    @unpack elementinfo, meandiag, vars, xmin, fixed_dofs, free_dofs, xes = solver

    _K = K isa Symmetric ? K.data : K

    # Build matrix-free operator
    penalty = getpenalty(solver)
    operator = MatrixFreeOperator(
        f,
        elementinfo,
        meandiag,
        vars,
        xes,
        fixed_dofs,
        free_dofs,
        xmin,
        penalty,
        solver.conv,
    )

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

"""
    (s::GenericFEASolver)(reuse_fact::Bool=false, Val{safe}=Val(false);
        assemble_K=true, assemble_f=true, rhs=..., lhs=..., kwargs...)

Solve the FEA system for the current design variables `s.vars`. `reuse_fact=true`
reuses the existing factorization or preconditioner. `assemble_K=false` skips
stiffness assembly and requires a prior solve with `assemble_K=true` and an
unchanged design; it is intended for internal multi-RHS loops.
"""
function (s::GenericFEASolver{T,Physics,Solver})(
    reuse_fact::Bool=false,
    (::Type{Val{safe}})=Val{false};
    assemble_K=true,
    assemble_f=true,
    rhs=assemble_f ? s.globalinfo.f : s.rhs,
    lhs=assemble_f ? s.u : s.lhs,
    kwargs...,
) where {T,Physics,Solver,safe}
    if !assemble_K
        if !s.K_assembled
            throw(
                ArgumentError(
                    "assemble_K=false requires a prior solve with assemble_K=true; the stiffness matrix has not been assembled yet.",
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

    # Handle matrix RHS by solving for each column. A single-column matrix is
    # solved column-wise too; only genuine vectors take the vector path below.
    if ndims(rhs) == 2 && size(rhs, 2) >= 1
        # Multiple RHS columns - solve each one
        # Assemble stiffness matrix (and force vector if assemble_f=true)
        if assemble_K
            assemble!(
                s.globalinfo,
                s.problem,
                s.elementinfo,
                s.vars,
                getpenalty(s),
                s.xmin;
                assemble_f=assemble_f,
            )
            _reset_preconditioner!(s)
            _record_assembly!(s)
        end

        # Solve for each column of the matrix RHS
        for j in axes(rhs, 2)
            # Get the RHS for this column - use the provided matrix columns
            # Apply boundary conditions to the column
            rhs_j = copy(rhs[:, j])
            apply_zero!(rhs_j, s.problem.ch)

            # Get the view of lhs for this column using @view macro
            lhs_j = @view lhs[:, j]

            # Pass initially_zero only for CG solvers
            if Solver === DirectSolver
                solve_system!(
                    Solver,
                    s,
                    s.globalinfo.K,
                    rhs_j,
                    lhs_j;
                    reuse_fact=(j > 1 || reuse_fact),
                    safe=safe,
                )
            else
                # For CG solvers, start from zero initial guess for each column
                lhs_j .= zero(T)
                solve_system!(
                    Solver,
                    s,
                    s.globalinfo.K,
                    rhs_j,
                    lhs_j;
                    reuse_fact=(j > 1 || reuse_fact),
                    safe=safe,
                    kwargs...,
                )
            end
        end
        return nothing
    end

    # Single RHS case (original behavior)
    if assemble_K
        assemble!(
            s.globalinfo,
            s.problem,
            s.elementinfo,
            s.vars,
            getpenalty(s),
            s.xmin;
            assemble_f=assemble_f,
        )
        _reset_preconditioner!(s)
        _record_assembly!(s)
    end

    # Apply boundary conditions to rhs if needed (only for vectors)
    if !assemble_f && rhs !== s.globalinfo.f && ndims(rhs) == 1
        rhs = copy(rhs)
        apply_zero!(rhs, s.problem.ch)
    end

    # Solve system (physics-independent, solver-algorithm dependent)
    solve_system!(
        Solver, s, s.globalinfo.K, rhs, lhs; reuse_fact=reuse_fact, safe=safe, kwargs...
    )
    return nothing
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

    globalinfo = GlobalFEAInfo(problem)

    u = zeros(T, ndofs(problem.ch.dh))
    lhs = similar(u)
    rhs = similar(u)
    # vars stores the full density vector (length = number of elements)
    # Use FixedElementProjectorFun to map free variables to this full vector
    vars = fill(one(T), getncells(problem.ch.dh.grid))

    # Build CG state variables for CG-based solvers
    cg_statevars = CGStateVariables{T,typeof(u)}(copy(u), similar(u), similar(u))

    # Compute meandiag and xes for matrix-free solvers
    if Solver === CGMatrixFreeSolver
        # The matrix-free operator approximates each prescribed-DOF row with
        # `meandiag * x[dof]`, so `meandiag` must equal the value Ferrite's
        # `apply!` places on the prescribed diagonal: the mean of the absolute
        # diagonal of the fully assembled K (`meandiag(K) = sum|diag(K)| / n`).
        # The element-diagonal sum equals the exact assembled diagonal, and
        # the SPD element stiffness matrices have positive diagonals, so the
        # absolute value is a no-op. With the mean in place, prescribed DOFs
        # solve to their inhomogeneous values exactly as in the assembled
        # path (`f_p = inhom * meandiag` from `apply!`).
        f = x -> sumdiag(rawmatrix(x).data)
        meandiag = mapreduce(f, +, elementinfo.Kes; init=zero(T)) / length(u)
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
