function _petsc_lib(::Type{T}) where {T}
    for pc in PETSc.petsclibs
        PETSc.LibPETSc.scalartype(pc) === T && return pc
    end
    return throw(
        ArgumentError(
            "TopOptPETScExt: no PETSc library with scalar type $T is available; " *
            "available scalar types are $(map(PETSc.LibPETSc.scalartype, PETSc.petsclibs)).",
        ),
    )
end

function _ensure_petsc_initialized!(pc)
    PETSc.isinitialized(pc) || PETSc.initialize(pc)
    return pc
end

function _petsc_comm_for_serial_problem(comm)
    MPI.Comm_size(comm) == 1 || throw(
        ArgumentError(
            "PETScSolver for serial TopOpt problems requires a single MPI rank " *
            "(got $(MPI.Comm_size(comm))). Use PETScDMDAProblem for distributed MPI runs.",
        ),
    )
    return comm
end

const _PETSC_RESERVED_OPTIONS = (
    :petsc_prefix, :options_at, :nullspace_constant, :nullspace_vectors
)

function _prefix_petsc_options(options, prefix)
    isempty(prefix) && return options
    names = Tuple(
        begin
            name = String(k)
            Symbol(startswith(name, prefix) ? name : prefix * name)
        end for k in keys(options)
    )
    if length(unique(names)) != length(names)
        throw(
            ArgumentError(
                "Duplicate PETSc option after applying prefix '$prefix': $(names). " *
                "Specify each option either with or without the prefix, not both.",
            ),
        )
    end
    return NamedTuple{names}(Tuple(values(options)))
end

function _split_petsc_options(kwargs, defaults)
    raw_kwargs = (; kwargs...)
    merged = merge(defaults, raw_kwargs)
    prefix = String(get(merged, :petsc_prefix, ""))
    options_at = Symbol(get(merged, :options_at, :first_solve))
    nullspace_constant = Bool(get(merged, :nullspace_constant, false))
    nullspace_vectors = get(merged, :nullspace_vectors, nothing)
    kwarg_names = Tuple(k for k in keys(raw_kwargs) if !(k in _PETSC_RESERVED_OPTIONS))
    prefixed_defaults = _prefix_petsc_options(defaults, prefix)
    prefixed_kwargs = _prefix_petsc_options(
        NamedTuple{kwarg_names}(Tuple(raw_kwargs[k] for k in kwarg_names)), prefix
    )
    options = merge(prefixed_defaults, prefixed_kwargs)
    return options, prefix, options_at, nullspace_constant, nullspace_vectors
end

function _orthonormal_nullspace_matrix(::Type{T}, n, nullspace_vectors) where {T}
    if nullspace_vectors isa AbstractMatrix
        size(nullspace_vectors, 1) == n || throw(
            DimensionMismatch(
                "nullspace_vectors must have $n rows, got $(size(nullspace_vectors, 1)).",
            ),
        )
        size(nullspace_vectors, 2) > 0 ||
            throw(ArgumentError("nullspace_vectors must contain at least one vector."))
        basis = Matrix{T}(nullspace_vectors)
    elseif nullspace_vectors isa AbstractVector{<:AbstractVector}
        isempty(nullspace_vectors) &&
            throw(ArgumentError("nullspace_vectors must contain at least one vector."))
        basis = Matrix{T}(undef, n, length(nullspace_vectors))
        for (j, column) in enumerate(nullspace_vectors)
            length(column) == n || throw(
                DimensionMismatch(
                    "each nullspace vector must have length $n, got $(length(column))."
                ),
            )
            basis[:, j] .= column
        end
    else
        throw(
            ArgumentError(
                "nullspace_vectors must be an AbstractMatrix or a vector of vectors, got $(typeof(nullspace_vectors)).",
            ),
        )
    end
    scale_tol = sqrt(eps(T))
    for j in axes(basis, 2)
        v = @view basis[:, j]
        original_norm = norm(v)
        original_norm > zero(T) ||
            throw(ArgumentError("nullspace_vectors must not contain a zero vector."))
        for k in 1:(j - 1)
            w = @view basis[:, k]
            v .-= dot(w, v) .* w
        end
        residual_norm = norm(v)
        residual_norm > scale_tol * original_norm ||
            throw(ArgumentError("nullspace_vectors must be linearly independent."))
        v ./= residual_norm
    end
    return basis
end

function _nullspace_basis(pc, n, nullspace_constant, nullspace_vectors)
    if nullspace_constant && nullspace_vectors !== nothing
        throw(
            ArgumentError(
                "Specify either nullspace_constant=true or nullspace_vectors, not both."
            ),
        )
    end
    nullspace_vectors === nothing && return nothing
    T = PETSc.LibPETSc.scalartype(pc)
    return _orthonormal_nullspace_matrix(T, n, nullspace_vectors)
end

function _make_petsc_nullspace_from_basis(pc, comm, basis, nullspace_constant)
    vecs = PETSc.PetscVec[]
    T = PETSc.LibPETSc.scalartype(pc)
    try
        if basis !== nothing
            for j in axes(basis, 2)
                v = PETSc.PetscVec(pc, comm, Vector{T}(@view basis[:, j]))
                PETSc.assemble!(v)
                push!(vecs, v)
            end
        end
        ns = if nullspace_constant
            PETSc.mat_nullspace_create(pc, comm; has_const=true)
        elseif !isempty(vecs)
            PETSc.mat_nullspace_create(pc, comm, vecs)
        else
            nothing
        end
        return ns, vecs
    catch
        for v in vecs
            PETSc.destroy!(v)
        end
        rethrow()
    end
end

function _make_petsc_nullspace(pc, comm, n, nullspace_constant, nullspace_vectors)
    basis = _nullspace_basis(pc, n, nullspace_constant, nullspace_vectors)
    return _make_petsc_nullspace_from_basis(pc, comm, basis, nullspace_constant)
end

function _petsc_solver_signature(pc, n, opts, prefix, options_at, ns_const, ns_vecs)
    basis = _nullspace_basis(pc, n, ns_const, ns_vecs)
    signature = (;
        opts, prefix, options_at, nullspace_constant=ns_const, nullspace_basis=basis
    )
    return signature, basis
end

function _destroy_nullspace!(ns, vecs)
    ns === nothing || PETSc.destroy!(ns)
    for v in vecs
        PETSc.destroy!(v)
    end
    return nothing
end

mutable struct PETScSolverState
    solver_type::DataType
    signature::Any
    matrix::Any
    ksp::Any
    nullspace::Any
    nullspace_vectors::Vector{Any}
    pattern_colptr::Vector{Int}
    pattern_rowval::Vector{Int}
    nrows::Int
    ncols::Int
    comm::Any
    fref::Any
    owned::Bool
end

function PETScSolverState(
    solver_type,
    signature,
    matrix,
    ksp,
    nullspace,
    nullspace_vectors,
    pattern_colptr,
    pattern_rowval,
    nrows,
    ncols,
    comm,
    fref,
)
    return PETScSolverState(
        solver_type,
        signature,
        matrix,
        ksp,
        nullspace,
        nullspace_vectors,
        pattern_colptr,
        pattern_rowval,
        nrows,
        ncols,
        comm,
        fref,
        true,
    )
end

const _PETSC_SOLVER_STATES = Base.WeakKeyDict{Any,Any}()

function _destroy_petsc_state!(state::PETScSolverState)
    state.owned || return nothing
    if state.ksp !== nothing
        PETSc.destroy!(state.ksp)
        state.ksp = nothing
    end
    if state.matrix !== nothing
        PETSc.destroy!(state.matrix)
        state.matrix = nothing
    end
    _destroy_nullspace!(state.nullspace, state.nullspace_vectors)
    state.nullspace = nothing
    empty!(state.nullspace_vectors)
    state.owned = false
    return nothing
end

function _cleanup_solver_extras!(solver)
    return nothing
end

function _drop_petsc_state!(solver)
    _cleanup_solver_extras!(solver)
    state = get(_PETSC_SOLVER_STATES, solver, nothing)
    state === nothing && return nothing
    delete!(_PETSC_SOLVER_STATES, solver)
    _destroy_petsc_state!(state)
    return nothing
end

"""
    destroy_petsc_state!(solver)

Release the cached PETSc solver state (KSP or SNES, matrix or `MatShell`,
nullspace, and preconditioner objects) associated with a TopOpt solver.
Calling it is optional; a subsequent solve recreates the state.
"""
function destroy_petsc_state!(solver::GenericFEASolver)
    return _drop_petsc_state!(solver)
end

"""
    petsc_ksp(solver)

Return the PETSc `KSP` cached for `solver`, or `nothing` if it has not solved
yet or its state was destroyed.
"""
function petsc_ksp(solver::GenericFEASolver)
    state = get(_PETSC_SOLVER_STATES, solver, nothing)
    return state isa PETScSolverState ? state.ksp : nothing
end

function _petsc_state_matches(state, solver_type, signature, nrows, ncols)
    state === nothing && return false
    return state.solver_type === solver_type &&
           state.nrows == nrows &&
           state.ncols == ncols &&
           isequal(state.signature, signature)
end

function _petsc_values(pc, vals)
    T = PETSc.LibPETSc.scalartype(pc)
    eltype(vals) === T && return vals
    return T.(vals)
end

function _csc_coo(S::SparseMatrixCSC)
    rows = Vector{Int}(undef, nnz(S))
    cols = Vector{Int}(undef, nnz(S))
    k = 1
    for j in axes(S, 2), idx in S.colptr[j]:(S.colptr[j + 1] - 1)
        rows[k] = Int(S.rowval[idx] - 1)
        cols[k] = Int(j - 1)
        k += 1
    end
    return rows, cols
end

function _create_assembled_state(
    pc, S, signature, opts, prefix, options_at, ns_const, basis
)
    colptr = Vector{Int}(S.colptr)
    rowval = Vector{Int}(S.rowval)
    rows, cols = _csc_coo(S)
    M = PETSc.PetscMat(pc, size(S, 1), size(S, 2); type=:seqaij)
    ksp = nothing
    ns = nothing
    ns_vecs = PETSc.PetscVec[]
    try
        comm = PETSc.comm(M)
        PETSc.set_preallocation_coo!(M, rows, cols)
        PETSc.set_values_coo!(M, _petsc_values(pc, S.nzval))
        PETSc.assemble!(M)
        ns, ns_vecs = _make_petsc_nullspace_from_basis(pc, comm, basis, ns_const)
        ns === nothing || PETSc.set_nullspace!(M, ns)
        ksp = PETSc.KSP(M; prefix, options_at, opts...)
        return PETScSolverState(
            PETScSolver,
            signature,
            M,
            ksp,
            ns,
            Any[ns_vecs...],
            colptr,
            rowval,
            size(S, 1),
            size(S, 2),
            comm,
            nothing,
        )
    catch
        ksp === nothing || PETSc.destroy!(ksp)
        PETSc.destroy!(M)
        _destroy_nullspace!(ns, ns_vecs)
        rethrow()
    end
end

function _create_matrixfree_state!(
    solver, pc, comm, n, f, signature, opts, prefix, options_at, ns_const, basis
)
    weak_solver = WeakRef(solver)
    fref = Ref{Any}(f)
    function current_solver()
        s = weak_solver.value
        s === nothing && throw(
            ArgumentError(
                "PETScMatrixFreeSolver state outlived its TopOpt solver; call destroy_petsc_state! before dropping the solver.",
            ),
        )
        return s
    end
    function mult!(y, x)
        s = current_solver()
        cache = TopOpt.FEA._matrix_free_cache(s)
        operator = MatrixFreeOperator(
            fref[],
            s.elementinfo,
            cache.meandiag,
            s.vars,
            cache,
            s.fixed_dofs,
            s.free_dofs,
            s.xmin,
            getpenalty(s),
            s.conv,
        )
        PETSc.with_local_array!((y, x); write=(true, false)) do ya, xa
            return mul!(ya, operator, xa)
        end
        return nothing
    end
    function diagonal!(d)
        s = current_solver()
        cache = TopOpt.FEA._matrix_free_cache(s)
        PETSc.with_local_array!(d; read=false) do da
            return copyto!(da, cache.diag)
        end
        return nothing
    end
    shell = PETSc.MatShell(mult!, pc, comm, n, n; diagonal=diagonal!, mult_transpose=mult!)
    ksp = nothing
    ns = nothing
    ns_vecs = PETSc.PetscVec[]
    try
        ns, ns_vecs = _make_petsc_nullspace_from_basis(pc, comm, basis, ns_const)
        ns === nothing || PETSc.set_nullspace!(shell, ns)
        ksp = PETSc.KSP(shell; prefix, options_at, opts...)
        return PETScSolverState(
            PETScMatrixFreeSolver,
            signature,
            shell,
            ksp,
            ns,
            Any[ns_vecs...],
            Int[],
            Int[],
            n,
            n,
            comm,
            fref,
        )
    catch
        ksp === nothing || PETSc.destroy!(ksp)
        PETSc.destroy!(shell)
        _destroy_nullspace!(ns, ns_vecs)
        rethrow()
    end
end

"""
    PETScSolver <: TopOpt.FEA.AbstractLinearSolver

PETSc KSP backend for the existing serial TopOpt problem/solver API. Options are
passed through `FEASolver(PETScSolver, problem; ksp_type=..., pc_type=...)` or per
solve call and stored persistently on the solver. Supported extension options:
`petsc_prefix`, `options_at`, `nullspace_constant`, and `nullspace_vectors`.
This proof-of-concept path is single-rank; see [`PETScDMDAProblem`](@ref) for
the distributed DMDA workflow.
"""
struct PETScSolver <: AbstractLinearSolver end

function TopOpt.FEA.solve_system!(
    ::Type{PETScSolver},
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
    # Capture the single-rank requirement before creating any PETSc objects.
    _petsc_comm_for_serial_problem(MPI.COMM_WORLD)
    if safe
        _repair_zero_diagonal!(K, T)
    end
    S = K isa Symmetric ? K.data : K
    S isa SparseMatrixCSC || throw(
        ArgumentError(
            "PETScSolver requires a SparseMatrixCSC stiffness matrix, got $(typeof(S))."
        ),
    )
    n = length(f)
    size(S, 1) == n || throw(
        DimensionMismatch(
            "stiffness matrix has $(size(S, 1)) rows, but rhs has length $n."
        ),
    )
    defaults = (;
        ksp_type="cg", pc_type="jacobi", ksp_rtol=float(solver.abstol), ksp_atol=0.0
    )
    opts, prefix, options_at, ns_const, ns_vecs = _split_petsc_options(kwargs, defaults)
    signature, basis = _petsc_solver_signature(
        pc, n, opts, prefix, options_at, ns_const, ns_vecs
    )
    state = get(_PETSC_SOLVER_STATES, solver, nothing)
    if state !== nothing && (
        !_petsc_state_matches(state, PETScSolver, signature, size(S, 1), size(S, 2)) ||
        state.pattern_colptr != S.colptr ||
        state.pattern_rowval != S.rowval
    )
        delete!(_PETSC_SOLVER_STATES, solver)
        _destroy_petsc_state!(state)
        state = nothing
    end
    if state === nothing
        state = _create_assembled_state(
            pc, S, signature, opts, prefix, options_at, ns_const, basis
        )
        _PETSC_SOLVER_STATES[solver] = state
    else
        PETSc.set_values_coo!(state.matrix, _petsc_values(pc, S.nzval))
        PETSc.assemble!(state.matrix)
    end
    copyto!(lhs, state.ksp \ Vector(f))
    return nothing
end

"""
    PETScMatrixFreeSolver <: TopOpt.FEA.AbstractLinearSolver

PETSc `MatShell` backend wrapping TopOpt's matrix-free element operator for the
existing serial problem API. Supports the same PETSc options, options prefixes,
and nullspace options as [`PETScSolver`](@ref). Single-rank proof of concept.
"""
struct PETScMatrixFreeSolver <: AbstractLinearSolver end

function TopOpt.FEA._is_matrix_free_solver(::Type{PETScMatrixFreeSolver})
    return true
end

function TopOpt.FEA._can_skip_global_K_assembly(
    solver::GenericFEASolver{T,Physics,PETScMatrixFreeSolver}
) where {T,Physics}
    return true
end

function TopOpt.FEA._matrix_free_cache(
    solver::GenericFEASolver{T,Physics,PETScMatrixFreeSolver}
) where {T,Physics}
    cache = solver.xes
    cache isa TopOpt.FEA.MatrixFreeElementCache || throw(
        ArgumentError(
            "PETScMatrixFreeSolver is missing its matrix-free element cache; construct it with FEASolver(PETScMatrixFreeSolver, problem).",
        ),
    )
    penalty = getpenalty(solver)
    if !_matrix_free_cache_matches(
        cache, solver.elementinfo, solver.vars, penalty, solver.xmin
    )
        _update_matrix_free_cache!(
            cache, solver.elementinfo, solver.vars, penalty, solver.xmin, solver.fixed_dofs
        )
    end
    solver.meandiag = cache.meandiag
    return cache
end

function TopOpt.FEA.solve_system!(
    ::Type{PETScMatrixFreeSolver},
    solver::GenericFEASolver{T,Physics,PETScMatrixFreeSolver},
    K,
    f,
    lhs;
    reuse_fact=false,
    safe=false,
    kwargs...,
) where {T,Physics}
    pc = _ensure_petsc_initialized!(_petsc_lib(T))
    comm = _petsc_comm_for_serial_problem(MPI.COMM_WORLD)
    TopOpt.FEA._matrix_free_cache(solver)
    n = length(lhs)
    defaults = (;
        ksp_type="cg", pc_type="jacobi", ksp_rtol=float(solver.abstol), ksp_atol=0.0
    )
    opts, prefix, options_at, ns_const, ns_vecs = _split_petsc_options(kwargs, defaults)
    signature, basis = _petsc_solver_signature(
        pc, n, opts, prefix, options_at, ns_const, ns_vecs
    )
    state = get(_PETSC_SOLVER_STATES, solver, nothing)
    if state !== nothing &&
        !_petsc_state_matches(state, PETScMatrixFreeSolver, signature, n, n)
        delete!(_PETSC_SOLVER_STATES, solver)
        _destroy_petsc_state!(state)
        state = nothing
    end
    if state === nothing
        state = _create_matrixfree_state!(
            solver, pc, comm, n, f, signature, opts, prefix, options_at, ns_const, basis
        )
        _PETSC_SOLVER_STATES[solver] = state
    else
        state.fref[] = f
    end
    copyto!(lhs, state.ksp \ Vector(f))
    return nothing
end

function TopOpt.FEA.getcompliance(
    solver::GenericFEASolver{T,Physics,PETScMatrixFreeSolver}
) where {T,Physics}
    cache = TopOpt.FEA._matrix_free_cache(solver)
    operator = MatrixFreeOperator(
        solver.globalinfo.f,
        solver.elementinfo,
        cache.meandiag,
        solver.vars,
        cache,
        solver.fixed_dofs,
        solver.free_dofs,
        solver.xmin,
        getpenalty(solver),
        solver.conv,
    )
    y = similar(solver.u)
    mul!(y, operator, solver.u)
    return dot(solver.u, y)
end
