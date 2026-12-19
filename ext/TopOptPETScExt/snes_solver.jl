mutable struct PETScSNESState
    solver_type::DataType
    signature::Any
    matrix::Any
    snes::Any
    residual::Any
    nullspace::Any
    nullspace_vectors::Vector{Any}
    pattern_colptr::Vector{Int}
    pattern_rowval::Vector{Int}
    nrows::Int
    ncols::Int
    comm::Any
    owned::Bool
end

function PETScSNESState(
    solver_type,
    signature,
    matrix,
    snes,
    residual,
    nullspace,
    nullspace_vectors,
    pattern_colptr,
    pattern_rowval,
    nrows,
    ncols,
    comm,
)
    return PETScSNESState(
        solver_type,
        signature,
        matrix,
        snes,
        residual,
        nullspace,
        nullspace_vectors,
        pattern_colptr,
        pattern_rowval,
        nrows,
        ncols,
        comm,
        true,
    )
end

function _destroy_petsc_state!(state::PETScSNESState)
    state.owned || return nothing
    state.snes === nothing || PETSc.destroy!(state.snes)
    state.residual === nothing || PETSc.destroy!(state.residual)
    state.matrix === nothing || PETSc.destroy!(state.matrix)
    _destroy_nullspace!(state.nullspace, state.nullspace_vectors)
    state.snes = nothing
    state.residual = nothing
    state.matrix = nothing
    state.nullspace = nothing
    empty!(state.nullspace_vectors)
    state.owned = false
    return nothing
end

"""
    petsc_snes(solver)

Return the PETSc `SNES` cached for `solver`, or `nothing` if it has not solved
yet or its state was destroyed.
"""
function petsc_snes(solver::GenericFEASolver)
    state = get(_PETSC_SOLVER_STATES, solver, nothing)
    return state isa PETScSNESState ? state.snes : nothing
end

"""
    PETScSNESSolver <: TopOpt.FEA.AbstractLinearSolver

PETSc SNES backend for the existing serial TopOpt problem/solver API. The
current TopOpt linear system is solved as `K u = f` with a SNES Newton callback,
which provides the same integration pattern used for future nonlinear residuals
and Jacobians. Options, prefixes, nullspace controls, and cached state follow
the same conventions as [`PETScSolver`](@ref).
"""
struct PETScSNESSolver <: AbstractLinearSolver end

function _create_snes_state(pc, S, signature, opts, prefix, options_at, ns_const, basis)
    colptr = Vector{Int}(S.colptr)
    rowval = Vector{Int}(S.rowval)
    rows, cols = _csc_coo(S)
    M = PETSc.PetscMat(pc, size(S, 1), size(S, 2); type=:seqaij)
    snes = nothing
    residual = nothing
    ns = nothing
    ns_vecs = PETSc.PetscVec[]
    try
        comm = PETSc.comm(M)
        PETSc.set_preallocation_coo!(M, rows, cols)
        PETSc.set_values_coo!(M, _petsc_values(pc, S.nzval))
        PETSc.assemble!(M)
        ns, ns_vecs = _make_petsc_nullspace_from_basis(pc, comm, basis, ns_const)
        ns === nothing || PETSc.set_nullspace!(M, ns)
        residual = PETSc.PetscVec(pc, comm, zeros(PETSc.scalartype(pc), size(S, 1)))
        state = PETScSNESState(
            PETScSNESSolver,
            signature,
            M,
            nothing,
            residual,
            ns,
            Any[ns_vecs...],
            colptr,
            rowval,
            size(S, 1),
            size(S, 2),
            comm,
        )
        function residual!(fx, _snes, x)
            mul!(fx, state.matrix, x)
            return nothing
        end
        function jacobian!(J, _snes, _x)
            return nothing
        end
        snes = PETSc.SNES(pc, comm; prefix, options_at, opts...)
        PETSc.set_function!(residual!, snes, residual)
        PETSc.set_snes_jacobian!(jacobian!, snes, M)
        state.snes = snes
        return state
    catch
        snes === nothing || PETSc.destroy!(snes)
        residual === nothing || PETSc.destroy!(residual)
        PETSc.destroy!(M)
        _destroy_nullspace!(ns, ns_vecs)
        rethrow()
    end
end

function TopOpt.FEA.solve_system!(
    ::Type{PETScSNESSolver},
    solver::GenericFEASolver,
    K,
    f,
    lhs;
    reuse_fact=false,
    safe=false,
    kwargs...,
)
    T = eltype(lhs)
    pc = _ensure_petsc_initialized!(_petsc_lib(T))
    _petsc_comm_for_serial_problem(MPI.COMM_WORLD)
    if safe
        _repair_zero_diagonal!(K, T)
    end
    S = K isa Symmetric ? K.data : K
    S isa SparseMatrixCSC || throw(
        ArgumentError(
            "PETScSNESSolver requires a SparseMatrixCSC stiffness matrix, got $(typeof(S)).",
        ),
    )
    n = length(f)
    size(S, 1) == n || throw(
        DimensionMismatch(
            "stiffness matrix has $(size(S, 1)) rows, but rhs has length $n."
        ),
    )
    defaults = (;
        snes_type="newtonls",
        snes_rtol=1.0e-10,
        snes_atol=0.0,
        snes_max_it=20,
        ksp_type="cg",
        pc_type="jacobi",
        ksp_rtol=float(solver.abstol),
        ksp_atol=0.0,
    )
    opts, prefix, options_at, ns_const, ns_vecs = _split_petsc_options(kwargs, defaults)
    signature, basis = _petsc_solver_signature(
        pc, n, opts, prefix, options_at, ns_const, ns_vecs
    )
    state = get(_PETSC_SOLVER_STATES, solver, nothing)
    if state !== nothing && (
        !_petsc_state_matches(state, PETScSNESSolver, signature, size(S, 1), size(S, 2)) ||
        state.pattern_colptr != S.colptr ||
        state.pattern_rowval != S.rowval
    )
        delete!(_PETSC_SOLVER_STATES, solver)
        _destroy_petsc_state!(state)
        state = nothing
    end
    if state === nothing
        state = _create_snes_state(
            pc, S, signature, opts, prefix, options_at, ns_const, basis
        )
        _PETSC_SOLVER_STATES[solver] = state
    else
        PETSc.set_values_coo!(state.matrix, _petsc_values(pc, S.nzval))
        PETSc.assemble!(state.matrix)
    end
    bvec = PETSc.PetscVec(pc, state.comm, Vector{T}(f))
    xvec = PETSc.PetscVec(pc, state.comm, zeros(T, n))
    try
        PETSc.solve!(xvec, state.snes, bvec)
        copyto!(lhs, xvec[:])
    finally
        PETSc.destroy!(xvec)
        PETSc.destroy!(bvec)
    end
    return nothing
end
