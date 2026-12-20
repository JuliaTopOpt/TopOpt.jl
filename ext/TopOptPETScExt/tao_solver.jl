function _petsc_set_mat_coo_entries!(
    pc,
    mat,
    rows0::AbstractVector{<:Integer},
    cols0::AbstractVector{<:Integer},
    vals;
    row_offset::Int=0,
)
    T = PETSc.scalartype(pc)
    PETSc.fill!(mat, zero(T))
    PetscInt = PETSc.inttype(pc)
    for k in eachindex(rows0)
        row = PetscInt[PetscInt(rows0[k] + row_offset)]
        col = PetscInt[PetscInt(cols0[k])]
        val = T[T(vals[k])]
        _DMPLEX_LIB.MatSetValues(
            pc, mat, PetscInt(1), row, PetscInt(1), col, val, PETSc.LibPETSc.INSERT_VALUES
        )
    end
    PETSc.assemble!(mat)
    return mat
end

mutable struct _PETScTaoState
    petsclib::Any
    comm::Any
    x::Vector{Float64}
    gradient::Vector{Float64}
    fg::Any
    error::Any
    function_evaluations::Int
    constraints::Any
    constraint::Vector{Float64}
    constraint_jacobian::Any
    constraint_colptr::Vector{Int}
    constraint_rowval::Vector{Int}
    hessian::Any
    hessian_colptr::Vector{Int}
    hessian_rowval::Vector{Int}
    monitor::Any
    constraint_row_offset::Int
    hessian_row_offset::Int
end

function _petsc_tao_objgrad_callback(
    ::Ptr{Cvoid},
    x_ptr::Ptr{Cvoid},
    f_ptr::Ptr{Cdouble},
    g_ptr::Ptr{Cvoid},
    ctx_ptr::Ptr{Cvoid},
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScTaoState
    try
        xvec = PETSc.LibPETSc.PetscVec(state.petsclib, x_ptr; own=false)
        PETSc.with_local_array!(xvec; read=true, write=false) do arr
            return copyto!(state.x, arr)
        end
        objective = state.fg(state.x, state.gradient)
        objective isa Real && isfinite(objective) || throw(
            ArgumentError(
                "petsc_tao_minimize: objective must be finite real, got $(repr(objective)).",
            ),
        )
        all(isfinite, state.gradient) || throw(
            ArgumentError("petsc_tao_minimize: gradient must contain only finite values."),
        )
        unsafe_store!(f_ptr, Float64(objective))
        gvec = PETSc.LibPETSc.PetscVec(state.petsclib, g_ptr; own=false)
        PETSc.with_local_array!(gvec; read=false, write=true) do arr
            return copyto!(arr, state.gradient)
        end
        state.function_evaluations += 1
        if state.monitor !== nothing
            state.monitor(copy(state.x), Float64(objective), state.function_evaluations)
        end
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

function _petsc_tao_hessian_noop_callback(
    ::Ptr{Cvoid}, ::Ptr{Cvoid}, ::Ptr{Cvoid}, ::Ptr{Cvoid}, ::Ptr{Cvoid}
)::Cint
    return Cint(0)
end

function _petsc_tao_constraints_callback(
    ::Ptr{Cvoid}, x_ptr::Ptr{Cvoid}, c_ptr::Ptr{Cvoid}, ctx_ptr::Ptr{Cvoid}
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScTaoState
    try
        xvec = PETSc.LibPETSc.PetscVec(state.petsclib, x_ptr; own=false)
        PETSc.with_local_array!(xvec; read=true, write=false) do arr
            return copyto!(state.x, arr)
        end
        values = state.constraints(state.x)
        values isa AbstractVector || throw(
            ArgumentError(
                "petsc_tao_minimize: constraints(x) must return an AbstractVector, got $(typeof(values)).",
            ),
        )
        length(values) == length(state.constraint) || throw(
            DimensionMismatch(
                "petsc_tao_minimize: constraints(x) returned $(length(values)) entries; expected $(length(state.constraint)).",
            ),
        )
        converted = Float64.(values)
        all(isfinite, converted) || throw(
            ArgumentError(
                "petsc_tao_minimize: constraints(x) must contain only finite values."
            ),
        )
        copyto!(state.constraint, converted)
        cvec = PETSc.LibPETSc.PetscVec(state.petsclib, c_ptr; own=false)
        PETSc.with_local_array!(cvec; read=false, write=true) do arr
            return copyto!(arr, converted)
        end
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

function _petsc_tao_constraint_jacobian_callback(
    ::Ptr{Cvoid}, x_ptr::Ptr{Cvoid}, j_ptr::Ptr{Cvoid}, ::Ptr{Cvoid}, ctx_ptr::Ptr{Cvoid}
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScTaoState
    try
        xvec = PETSc.LibPETSc.PetscVec(state.petsclib, x_ptr; own=false)
        PETSc.with_local_array!(xvec; read=true, write=false) do arr
            return copyto!(state.x, arr)
        end
        Jraw = state.constraint_jacobian(state.x)
        Jraw isa AbstractMatrix || throw(
            ArgumentError(
                "petsc_tao_minimize: constraint_jacobian(x) must return an AbstractMatrix, got $(typeof(Jraw)).",
            ),
        )
        J = SparseMatrixCSC(Jraw)
        (J.colptr == state.constraint_colptr && J.rowval == state.constraint_rowval) ||
            throw(
                ArgumentError(
                    "petsc_tao_minimize: the constraint Jacobian sparsity pattern changed between evaluations.",
                ),
            )
        all(isfinite, J.nzval) || throw(
            ArgumentError(
                "petsc_tao_minimize: constraint_jacobian(x) produced non-finite values."
            ),
        )
        rows, cols = _csc_coo(J)
        jmat = PETSc.LibPETSc.PetscMat(state.petsclib, j_ptr; own=false)
        _petsc_set_mat_coo_entries!(
            state.petsclib,
            jmat,
            rows,
            cols,
            J.nzval;
            row_offset=state.constraint_row_offset,
        )
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

function _petsc_tao_hessian_callback(
    ::Ptr{Cvoid}, x_ptr::Ptr{Cvoid}, h_ptr::Ptr{Cvoid}, ::Ptr{Cvoid}, ctx_ptr::Ptr{Cvoid}
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScTaoState
    try
        xvec = PETSc.LibPETSc.PetscVec(state.petsclib, x_ptr; own=false)
        PETSc.with_local_array!(xvec; read=true, write=false) do arr
            return copyto!(state.x, arr)
        end
        Hraw = state.hessian(state.x)
        Hraw isa AbstractMatrix || throw(
            ArgumentError(
                "petsc_tao_minimize: hessian(x) must return an AbstractMatrix, got $(typeof(Hraw)).",
            ),
        )
        global_n = Int(MPI.Allreduce(length(state.x), +, state.comm))
        size(Hraw) == (length(state.x), global_n) || throw(
            DimensionMismatch(
                "petsc_tao_minimize: hessian(x) has size $(size(Hraw)); expected ($(length(state.x)), $global_n).",
            ),
        )
        H = SparseMatrixCSC(Hraw)
        (H.colptr == state.hessian_colptr && H.rowval == state.hessian_rowval) || throw(
            ArgumentError(
                "petsc_tao_minimize: the Hessian sparsity pattern changed between evaluations.",
            ),
        )
        all(isfinite, H.nzval) || throw(
            ArgumentError("petsc_tao_minimize: hessian(x) produced non-finite values.")
        )
        hmat = PETSc.LibPETSc.PetscMat(state.petsclib, h_ptr; own=false)
        rows, cols = _csc_coo(H)
        _petsc_set_mat_coo_entries!(
            state.petsclib, hmat, rows, cols, H.nzval; row_offset=state.hessian_row_offset
        )
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

function _petsc_tao_bound_vector(
    pc, bound, n::Int, ::Type{T}, default::T, name::String
) where {T}
    values = if bound === nothing
        fill(default, n)
    elseif bound isa Real
        v = convert(T, bound)
        isnan(v) && throw(
            ArgumentError("petsc_tao_minimize: $name bound must not be NaN, got $bound."),
        )
        fill(v, n)
    elseif bound isa AbstractVector
        length(bound) == n || throw(
            DimensionMismatch(
                "petsc_tao_minimize: $name bound has length $(length(bound)); expected $n.",
            ),
        )
        converted = T[]
        for value in bound
            v = convert(T, value)
            isnan(v) && throw(
                ArgumentError(
                    "petsc_tao_minimize: $name bound must not contain NaN, got $value.",
                ),
            )
            push!(converted, v)
        end
        converted
    else
        throw(
            ArgumentError(
                "petsc_tao_minimize: $name bound must be nothing, a scalar, or an AbstractVector, got $(typeof(bound)).",
            ),
        )
    end
    return values
end

function _petsc_tao_local_vec(pc, comm, values::AbstractVector, global_size::Int)
    T = PETSc.scalartype(pc)
    if MPI.Comm_size(comm) == 1 && length(values) == global_size
        return PETSc.PetscVec(pc, comm, Vector{T}(values))
    end
    vec = PETSc.PetscVec(pc, comm, global_size; local_size=length(values))
    try
        if !isempty(values)
            PETSc.with_local_array!(vec; read=false, write=true) do arr
                return copyto!(arr, Vector{T}(values))
            end
        end
        return vec
    catch
        PETSc.destroy!(vec)
        rethrow()
    end
end

function _petsc_tao_solution_status(pc, tao, comm)
    its, f, gnorm, cnorm, xdiff, reason = _DMPLEX_LIB.TaoGetSolutionStatus(pc, tao)
    sol = _DMPLEX_LIB.TaoGetSolution(pc, tao)
    T = PETSc.scalartype(pc)
    values = PETSc.with_local_array!(sol; read=true, write=false) do arr
        return Vector{float(T)}(arr)
    end
    return (;
        x=values,
        minimum=Float64(f),
        gradient_norm=Float64(gnorm),
        constraint_norm=Float64(cnorm),
        x_diff=Float64(xdiff),
        iterations=Int(its),
        reason,
    )
end

"""
    PETScExt.petsc_tao_minimize(fg, x0; lower=nothing, upper=nothing,
                                tao_type=nothing, gatol=1e-8, grtol=1e-8,
                                gttol=1e-8, catol=1e-8, crtol=1e-8,
                                max_iter=200, max_funcs=10000,
                                comm=MPI.COMM_SELF,
                                constraints=nothing, constraint_jacobian=nothing,
                                constraint_lower=nothing, constraint_upper=nothing,
                                hessian=nothing, hessian_vector! = nothing,
                                monitor=nothing, set_from_options=true)

Minimize a differentiable objective with PETSc's low-level TAO backend. `fg(x,
g)` receives a Julia vector copy of the current local iterate, must fill `g`
with the local gradient of the same length, and returns the finite scalar
objective (global objective, identical on every rank for distributed calls).
`lower` and `upper` may be scalars or local vectors (defaults are unbounded).
For a distributed communicator `x0` is the local owned slice and the global
vector length is the MPI sum of local lengths; bounds are local slices and the
objective callback is collective.

`constraints(x)` returns the local constraint values and requires
`constraint_jacobian(x) -> AbstractMatrix` with local rows `m_local` and global
columns `global_n` (one-based design indices into the distributed PETSc design
vector; serial problems have `m_local == global_m` and
`global_n == length(x0)`). The Jacobian must keep a fixed sparsity pattern.
Constraint bounds `constraint_lower`/`constraint_upper` are scalars or local
vectors and default to the one-sided form `c(x) >= 0` (lower 0, upper +Inf),
which is what PETSc's `almm` method expects. `hessian(x)` supplies a sparse Hessian matrix with fixed sparsity; on
distributed communicators it has local rows and global columns.
`hessian_vector!(y, v, x)` supplies a matrix-free Hessian-vector product on
local vectors. `monitor(x, objective, evaluations)` is called after each
objective evaluation.

If `tao_type` is omitted, `"almm"` is used for constrained problems,
`"blmvm"` for bound-constrained problems, and `"lmvm"` otherwise. Returns a
named tuple with `x` (local on multi-rank), `minimum`, `gradient_norm`,
`constraint_norm`, `x_diff`, `iterations`, `reason`, and
`function_evaluations`.
"""
function petsc_tao_minimize(
    fg::Function,
    x0::AbstractVector;
    lower=nothing,
    upper=nothing,
    tao_type=nothing,
    gatol::Real=1.0e-8,
    grtol::Real=1.0e-8,
    gttol::Real=1.0e-8,
    catol::Real=1.0e-8,
    crtol::Real=1.0e-8,
    max_iter::Integer=200,
    max_funcs::Integer=10000,
    comm=MPI.COMM_SELF,
    constraints=nothing,
    constraint_jacobian=nothing,
    constraint_lower=nothing,
    constraint_upper=nothing,
    hessian=nothing,
    (hessian_vector!)=nothing,
    monitor=nothing,
    set_from_options::Bool=true,
)
    isempty(x0) && throw(ArgumentError("petsc_tao_minimize: x0 must not be empty."))
    all(isfinite, x0) ||
        throw(ArgumentError("petsc_tao_minimize: x0 must contain finite values."))
    max_iter >= 0 || throw(
        ArgumentError("petsc_tao_minimize: max_iter must be nonnegative, got $max_iter."),
    )
    max_funcs >= 1 || throw(
        ArgumentError("petsc_tao_minimize: max_funcs must be positive, got $max_funcs.")
    )
    all(v -> isfinite(v) && v >= 0, (gatol, grtol, gttol, catol, crtol)) || throw(
        ArgumentError("petsc_tao_minimize: tolerances must be finite and nonnegative.")
    )
    monitor === nothing ||
        monitor isa Function ||
        throw(ArgumentError("petsc_tao_minimize: monitor must be a function or nothing."))
    if constraints === nothing
        (
            constraint_jacobian === nothing &&
            constraint_lower === nothing &&
            constraint_upper === nothing
        ) || throw(
            ArgumentError(
                "petsc_tao_minimize: constraint_jacobian/lower/upper require constraints callback.",
            ),
        )
    else
        constraints isa Function ||
            throw(ArgumentError("petsc_tao_minimize: constraints must be a function."))
        constraint_jacobian isa Function || throw(
            ArgumentError(
                "petsc_tao_minimize: constraints require a constraint_jacobian callback.",
            ),
        )
    end
    (hessian === nothing || hessian isa Function) ||
        throw(ArgumentError("petsc_tao_minimize: hessian must be a function or nothing."))
    (hessian_vector! === nothing || hessian_vector! isa Function) || throw(
        ArgumentError("petsc_tao_minimize: hessian_vector! must be a function or nothing."),
    )
    (hessian === nothing || hessian_vector! === nothing) || throw(
        ArgumentError(
            "petsc_tao_minimize: specify either hessian or hessian_vector!, not both."
        ),
    )

    if lower === nothing && upper === nothing
        has_bounds = false
    else
        has_bounds = true
    end
    n = length(x0)
    requested_type = if tao_type !== nothing
        String(tao_type)
    elseif constraints !== nothing
        "almm"
    elseif has_bounds
        "blmvm"
    else
        "lmvm"
    end
    isempty(requested_type) &&
        throw(ArgumentError("petsc_tao_minimize: tao_type must not be empty."))
    T0 = float(eltype(x0))
    pc = try
        _petsc_lib(T0)
    catch
        _petsc_lib(Float64)
    end
    _ensure_petsc_initialized!(pc)
    T = PETSc.LibPETSc.scalartype(pc)
    global_n = Int(MPI.Allreduce(n, +, comm))
    x0_values = Vector{T}(x0)
    lower_values = if has_bounds
        _petsc_tao_bound_vector(pc, lower, n, T, -T(Inf), "lower")
    else
        nothing
    end
    upper_values = if has_bounds
        _petsc_tao_bound_vector(pc, upper, n, T, T(Inf), "upper")
    else
        nothing
    end
    if has_bounds
        all(lower_values[i] <= upper_values[i] for i in 1:n) || throw(
            ArgumentError(
                "petsc_tao_minimize: every lower bound must be <= its upper bound."
            ),
        )
    end
    # Determine constraint local length once from x0.
    m_local = 0
    if constraints !== nothing
        c0 = constraints(Vector(x0))
        c0 isa AbstractVector || throw(
            ArgumentError(
                "petsc_tao_minimize: constraints(x) must return an AbstractVector."
            ),
        )
        m_local = length(c0)
        all(isfinite, c0) ||
            throw(ArgumentError("petsc_tao_minimize: constraints(x0) must be finite."))
    end
    lower_default = constraint_upper === nothing ? zero(T) : -T(Inf)
    upper_default = constraint_lower === nothing ? T(Inf) : T(Inf)
    constraint_lower_values = if constraints !== nothing
        if constraint_lower === nothing
            fill(lower_default, m_local)
        else
            _petsc_tao_bound_vector(
                pc, constraint_lower, m_local, T, zero(T), "constraint_lower"
            )
        end
    else
        nothing
    end
    constraint_upper_values = if constraints !== nothing
        if constraint_upper === nothing
            fill(upper_default, m_local)
        else
            _petsc_tao_bound_vector(
                pc, constraint_upper, m_local, T, zero(T), "constraint_upper"
            )
        end
    else
        nothing
    end
    if constraints !== nothing
        all(constraint_lower_values[i] <= constraint_upper_values[i] for i in 1:m_local) ||
            throw(
                ArgumentError(
                    "petsc_tao_minimize: every constraint lower bound must be <= its upper bound.",
                ),
            )
    end
    constraint_row_offset = if constraints === nothing
        0
    else
        counts = vec(MPI.Allgather(Int[m_local], comm))
        rank = MPI.Comm_rank(comm)
        rank == 0 ? 0 : sum(view(counts, 1:rank))
    end
    state = _PETScTaoState(
        pc,
        comm,
        zeros(Float64, n),
        zeros(Float64, n),
        fg,
        nothing,
        0,
        constraints,
        zeros(Float64, m_local),
        constraint_jacobian,
        Int[],
        Int[],
        hessian,
        Int[],
        Int[],
        monitor,
        constraint_row_offset,
        0,
    )
    xvec = nothing
    lower_vec = nothing
    upper_vec = nothing
    gradient_vec = nothing
    cvec = nothing
    clower_vec = nothing
    cupper_vec = nothing
    jac_mat = nothing
    hess_mat = nothing
    tao = nothing
    try
        xvec = _petsc_tao_local_vec(pc, comm, x0_values, global_n)
        gradient_vec = _petsc_tao_local_vec(pc, comm, zeros(T, n), global_n)
        tao = _DMPLEX_LIB.TaoCreate(pc, comm)
        _DMPLEX_LIB.TaoSetType(pc, tao, requested_type)
        if has_bounds
            lower_vec = _petsc_tao_local_vec(pc, comm, lower_values, global_n)
            upper_vec = _petsc_tao_local_vec(pc, comm, upper_values, global_n)
            _DMPLEX_LIB.TaoSetVariableBounds(pc, tao, lower_vec, upper_vec)
        end
        _DMPLEX_LIB.TaoSetSolution(pc, tao, xvec)
        _DMPLEX_LIB.TaoSetTolerances(
            pc, tao, Float64(gatol), Float64(grtol), Float64(gttol)
        )
        _DMPLEX_LIB.TaoSetMaximumIterations(pc, tao, max_iter)
        _DMPLEX_LIB.TaoSetMaximumFunctionEvaluations(pc, tao, max_funcs)
        if constraints !== nothing
            global_m = Int(MPI.Allreduce(m_local, +, comm))
            _DMPLEX_LIB.TaoSetConstraintTolerances(pc, tao, Float64(catol), Float64(crtol))
            cvec = _petsc_tao_local_vec(pc, comm, zeros(T, m_local), global_m)
            local_is_equality = all(
                constraint_lower_values[i] == constraint_upper_values[i] &&
                    isfinite(constraint_lower_values[i]) for i in 1:m_local
            )
            is_equality = MPI.Allreduce(local_is_equality ? 1 : 0, min, comm) == 1
            if !is_equality
                uses_almm = requested_type in ("almm", "taoalmm")
                if uses_almm
                    local_almm_bounds = all(
                        constraint_lower_values[i] <= zero(T) &&
                            isinf(constraint_upper_values[i]) &&
                            constraint_upper_values[i] > zero(T) for i in 1:m_local
                    )
                    MPI.Allreduce(local_almm_bounds ? 1 : 0, min, comm) == 1 || throw(
                        ArgumentError(
                            "petsc_tao_minimize: TAOALMM expects inequality constraints in the form c(x) >= 0; use constraint_lower=0, constraint_upper=Inf or equality bounds.",
                        ),
                    )
                else
                    lower_finite = any(isfinite, constraint_lower_values)
                    upper_finite = any(isfinite, constraint_upper_values)
                    lower_global = MPI.Allreduce(lower_finite ? 1 : 0, min, comm) == 1
                    upper_global = MPI.Allreduce(upper_finite ? 1 : 0, min, comm) == 1
                    lower_arg = if lower_global
                        _petsc_tao_local_vec(pc, comm, constraint_lower_values, global_m)
                    else
                        PETSc.LibPETSc.PetscVec(pc)
                    end
                    upper_arg = if upper_global
                        _petsc_tao_local_vec(pc, comm, constraint_upper_values, global_m)
                    else
                        PETSc.LibPETSc.PetscVec(pc)
                    end
                    lower_global && (clower_vec = lower_arg)
                    upper_global && (cupper_vec = upper_arg)
                    _DMPLEX_LIB.TaoSetInequalityBounds(pc, tao, lower_arg, upper_arg)
                end
            end
            J0 = constraint_jacobian(Vector(x0))
            J0 isa AbstractMatrix || throw(
                ArgumentError("constraint_jacobian(x0) must return an AbstractMatrix.")
            )
            size(J0) == (m_local, global_n) || throw(
                DimensionMismatch(
                    "constraint_jacobian(x0) has size $(size(J0)); expected ($m_local, $global_n).",
                ),
            )
            Jsparse = SparseMatrixCSC(J0)
            state.constraint_colptr = Vector{Int}(Jsparse.colptr)
            state.constraint_rowval = Vector{Int}(Jsparse.rowval)
            if MPI.Comm_size(comm) == 1
                rows, cols = _csc_coo(Jsparse)
                jac_mat = PETSc.PetscMat(pc, m_local, global_n; type=:seqaij)
                PETSc.set_preallocation_coo!(jac_mat, rows, cols)
                _petsc_set_mat_coo_entries!(pc, jac_mat, rows, cols, Jsparse.nzval)
            else
                PetscInt = PETSc.inttype(pc)
                d_nz = n
                o_nz = max(global_n - n, 0)
                jac_mat = _DMPLEX_LIB.MatCreateAIJ(
                    pc,
                    comm,
                    PetscInt(m_local),
                    PetscInt(n),
                    PetscInt(global_m),
                    PetscInt(global_n),
                    PetscInt(d_nz),
                    Ptr{PetscInt}(C_NULL),
                    PetscInt(o_nz),
                    Ptr{PetscInt}(C_NULL),
                )
            end
            ccb = @cfunction(
                _petsc_tao_constraints_callback,
                Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid})
            )
            jccb = @cfunction(
                _petsc_tao_constraint_jacobian_callback,
                Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid})
            )
            ctx_ptr = pointer_from_objref(state)
            GC.@preserve state begin
                if is_equality
                    _DMPLEX_LIB.TaoSetEqualityConstraintsRoutine(
                        pc, tao, cvec, Ptr{Cvoid}(ccb), ctx_ptr
                    )
                    _DMPLEX_LIB.TaoSetJacobianEqualityRoutine(
                        pc, tao, jac_mat, jac_mat, Ptr{Cvoid}(jccb), ctx_ptr
                    )
                else
                    _DMPLEX_LIB.TaoSetInequalityConstraintsRoutine(
                        pc, tao, cvec, Ptr{Cvoid}(ccb), ctx_ptr
                    )
                    _DMPLEX_LIB.TaoSetJacobianInequalityRoutine(
                        pc, tao, jac_mat, jac_mat, Ptr{Cvoid}(jccb), ctx_ptr
                    )
                end
            end
        end
        if hessian !== nothing
            H0 = hessian(Vector(x0))
            H0 isa AbstractMatrix ||
                throw(ArgumentError("hessian(x0) must return an AbstractMatrix."))
            size(H0) == (n, global_n) || throw(
                DimensionMismatch(
                    "hessian(x0) has size $(size(H0)); expected ($n, $global_n)."
                ),
            )
            Hsparse = SparseMatrixCSC(H0)
            state.hessian_colptr = Vector{Int}(Hsparse.colptr)
            state.hessian_rowval = Vector{Int}(Hsparse.rowval)
            hrows, hcols = _csc_coo(Hsparse)
            if MPI.Comm_size(comm) == 1
                hess_mat = PETSc.PetscMat(pc, n, n; type=:seqaij)
                PETSc.set_preallocation_coo!(hess_mat, hrows, hcols)
                _petsc_set_mat_coo_entries!(pc, hess_mat, hrows, hcols, Hsparse.nzval)
            else
                counts_h = vec(MPI.Allgather(Int[n], comm))
                rank_h = MPI.Comm_rank(comm)
                row_start_h = rank_h == 0 ? 0 : sum(view(counts_h, 1:rank_h))
                state.hessian_row_offset = row_start_h
                d_nnz = zeros(Int, n)
                o_nnz = zeros(Int, n)
                local_block = (row_start_h + 1):(row_start_h + n)
                for j in axes(Hsparse, 2),
                    idx in Hsparse.colptr[j]:(Hsparse.colptr[j + 1] - 1)

                    i = Int(Hsparse.rowval[idx])
                    if j in local_block
                        d_nnz[i] += 1
                    else
                        o_nnz[i] += 1
                    end
                end
                PetscInt = PETSc.inttype(pc)
                hess_mat = _DMPLEX_LIB.MatCreateAIJ(
                    pc,
                    comm,
                    PetscInt(n),
                    PetscInt(n),
                    PetscInt(global_n),
                    PetscInt(global_n),
                    PetscInt(0),
                    PetscInt.(d_nnz),
                    PetscInt(0),
                    PetscInt.(o_nnz),
                )
                _petsc_set_mat_coo_entries!(
                    pc, hess_mat, hrows, hcols, Hsparse.nzval; row_offset=row_start_h
                )
            end
            hcb = @cfunction(
                _petsc_tao_hessian_callback,
                Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid})
            )
            ctx_ptr = pointer_from_objref(state)
            GC.@preserve state begin
                _DMPLEX_LIB.TaoSetHessian(
                    pc, tao, hess_mat, hess_mat, Ptr{Cvoid}(hcb), ctx_ptr
                )
            end
        elseif hessian_vector! !== nothing
            function hv_mult!(y, v)
                ylocal = Vector{T}(undef, n)
                vlocal = Vector{T}(undef, n)
                PETSc.with_local_array!(y; read=false, write=true) do ya
                    PETSc.with_local_array!(v; read=true, write=false) do va
                        return copyto!(vlocal, va)
                    end
                end
                hv = zeros(T, n)
                hessian_vector!(ylocal, vlocal, copy(state.x))
                PETSc.with_local_array!(y; read=false, write=true) do ya
                    return copyto!(ya, ylocal)
                end
                return nothing
            end
            hess_mat = PETSc.MatShell(
                hv_mult!, pc, comm, n, n; global_rows=global_n, global_cols=global_n
            )
            empty_cb = @cfunction(
                _petsc_tao_hessian_noop_callback,
                Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid})
            )
            ctx_ptr = pointer_from_objref(state)
            GC.@preserve state begin
                _DMPLEX_LIB.TaoSetHessian(
                    pc, tao, hess_mat, hess_mat, Ptr{Cvoid}(empty_cb), ctx_ptr
                )
            end
        end
        set_from_options && _DMPLEX_LIB.TaoSetFromOptions(pc, tao)
        callback = @cfunction(
            _petsc_tao_objgrad_callback,
            Cint,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cvoid}, Ptr{Cvoid})
        )
        callback_ptr = Ptr{Cvoid}(callback)
        ctx_ptr = pointer_from_objref(state)
        GC.@preserve state begin
            _DMPLEX_LIB.TaoSetObjectiveAndGradient(
                pc, tao, gradient_vec, callback_ptr, ctx_ptr
            )
            try
                _DMPLEX_LIB.TaoSolve(pc, tao)
            catch err
                state.error === nothing && rethrow()
                throw(state.error)
            end
        end
        state.error === nothing || throw(state.error)
        status = _petsc_tao_solution_status(pc, tao, comm)
        return (;
            x=status.x,
            minimum=status.minimum,
            gradient_norm=status.gradient_norm,
            constraint_norm=status.constraint_norm,
            x_diff=status.x_diff,
            iterations=status.iterations,
            reason=status.reason,
            function_evaluations=state.function_evaluations,
        )
    finally
        tao === nothing || PETSc.destroy!(tao)
        xvec === nothing || PETSc.destroy!(xvec)
        lower_vec === nothing || PETSc.destroy!(lower_vec)
        upper_vec === nothing || PETSc.destroy!(upper_vec)
        gradient_vec === nothing || PETSc.destroy!(gradient_vec)
        cvec === nothing || PETSc.destroy!(cvec)
        clower_vec === nothing || PETSc.destroy!(clower_vec)
        cupper_vec === nothing || PETSc.destroy!(cupper_vec)
        jac_mat === nothing || PETSc.destroy!(jac_mat)
        hess_mat === nothing || PETSc.destroy!(hess_mat)
    end
end

function petsc_tao_minimize(
    objective::Function, gradient::Function, x0::AbstractVector; kwargs...
)
    fg = (x, g) -> begin
        g .= gradient(x)
        return objective(x)
    end
    return petsc_tao_minimize(fg, x0; kwargs...)
end
