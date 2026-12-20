mutable struct _PETScGenericTSState{T}
    pc::Any
    comm::Any
    n_local::Int
    global_n::Int
    residual!::Any
    jacobian::Any
    matvec!::Any
    current_x::Vector{T}
    current_xdot::Vector{T}
    current_t::T
    current_shift::T
    f0::Vector{T}
    fp::Vector{T}
    residual_evals::Int
    explicit::Bool
    matrix::Any
    colptr::Vector{Int}
    rowval::Vector{Int}
    row_offset::Int
end

function _ts_copy_local(::Type{T}, vec, n::Int) where {T}
    out = Vector{T}(undef, n)
    PETSc.with_local_array!(vec; read=true, write=false) do arr
        return copyto!(out, arr)
    end
    return out
end

function _ts_write_local!(vec, values::AbstractVector)
    PETSc.with_local_array!(vec; read=false, write=true) do arr
        return copyto!(arr, values)
    end
    return nothing
end

function _ts_validate_output!(out::AbstractVector, n::Int, name::String)
    length(out) == n ||
        throw(DimensionMismatch("$name returned length $(length(out)); expected $n."))
    all(isfinite, out) || throw(ArgumentError("$name produced non-finite values."))
    return out
end

"""
    petsc_ts_solve(residual!, x0; final_time, dt, jacobian=nothing,
                   matvec! = nothing, comm=MPI.COMM_SELF,
                   start_time=0.0, ts_type=:beuler, adapt_type=:none,
                   rtol=nothing, atol=nothing, dt_min=nothing, dt_max=nothing,
                   max_steps=nothing, monitor=nothing, event_function=nothing,
                   event_nevents=1, event_direction=0, event_terminate=false,
                   event_postevent=nothing, event_tolerance=nothing,
                   ksp_type=nothing, pc_type=nothing, petsc_prefix="",
                   options...)

Solve a general implicit nonlinear transient system
``F(t, x, \\dot{x}) = 0`` with PETSc TS over local distributed vectors.
`residual!(F, x, xdot, t)` fills the local residual vector. Three tangent paths
are supported:

- `jacobian(x, xdot, t, shift)` returns a sparse local-row matrix for
  ``dF/dx + shift \\, dF/d\\dot{x}`` with fixed sparsity pattern (on distributed
  runs, size `(length(x0), global_n)` with one-based global column indices);
- `matvec!(y, v, x, xdot, t, shift)` supplies a matrix-free Jacobian-vector
  product in a PETSc `MatShell`;
- neither supplied: a finite-difference matrix-free product is built from
  `residual!`.

Returns local `solution`, `final_time`, `dt`, `steps`, `rejected_steps`,
`snes_iterations`, `ksp_iterations`, `converged_reason`, and
`residual_evaluations`.
"""
function petsc_ts_solve(
    residual!::Function,
    x0::AbstractVector;
    final_time::Real,
    dt::Real,
    jacobian=nothing,
    (matvec!)=nothing,
    diagonal=nothing,
    comm=MPI.COMM_SELF,
    start_time::Real=0.0,
    ts_type::Symbol=:beuler,
    adapt_type::Symbol=:none,
    rtol::Union{Nothing,Real}=nothing,
    atol::Union{Nothing,Real}=nothing,
    dt_min::Union{Nothing,Real}=nothing,
    dt_max::Union{Nothing,Real}=nothing,
    max_steps::Union{Nothing,Integer}=nothing,
    monitor=nothing,
    event_function=nothing,
    event_nevents::Integer=1,
    event_direction=0,
    event_terminate::Bool=false,
    event_postevent=nothing,
    event_tolerance::Union{Nothing,Real}=nothing,
    ksp_type=nothing,
    pc_type=nothing,
    petsc_prefix::AbstractString="",
    options...,
)
    isempty(x0) && throw(ArgumentError("petsc_ts_solve: x0 must not be empty."))
    all(isfinite, x0) ||
        throw(ArgumentError("petsc_ts_solve: x0 must contain finite values."))
    jacobian === nothing ||
        jacobian isa Function ||
        throw(ArgumentError("petsc_ts_solve: jacobian must be a function or nothing."))
    matvec! === nothing ||
        matvec! isa Function ||
        throw(ArgumentError("petsc_ts_solve: matvec! must be a function or nothing."))
    (jacobian === nothing || matvec! === nothing) || throw(
        ArgumentError("petsc_ts_solve: specify either jacobian or matvec!, not both.")
    )
    monitor === nothing ||
        monitor isa Function ||
        throw(ArgumentError("petsc_ts_solve: monitor must be a function or nothing."))
    event_function === nothing ||
        event_function isa Function ||
        throw(
            ArgumentError("petsc_ts_solve: event_function must be a function or nothing.")
        )
    event_postevent === nothing ||
        event_postevent isa Function ||
        throw(
            ArgumentError("petsc_ts_solve: event_postevent must be a function or nothing.")
        )
    event_nevents >= 1 ||
        throw(ArgumentError("petsc_ts_solve: event_nevents must be positive."))
    T0 = float(eltype(x0))
    pc = try
        _petsc_lib(T0)
    catch
        _petsc_lib(Float64)
    end
    _ensure_petsc_initialized!(pc)
    T = PETSc.scalartype(pc)
    tf = convert(T, final_time)
    t0 = convert(T, start_time)
    dtt = convert(T, dt)
    (isfinite(tf) && isfinite(t0) && tf > t0) || throw(
        ArgumentError(
            "petsc_ts_solve: final_time must be finite and greater than start_time, got $final_time and $start_time.",
        ),
    )
    (isfinite(dtt) && dtt > zero(T)) ||
        throw(ArgumentError("petsc_ts_solve: dt must be positive and finite, got $dt."))
    for tol in (rtol, atol)
        tol === nothing && continue
        (isfinite(tol) && tol >= 0) || throw(
            ArgumentError("petsc_ts_solve: tolerances must be finite and nonnegative.")
        )
    end
    dt_min === nothing ||
        (isfinite(dt_min) && dt_min >= 0) ||
        throw(ArgumentError("petsc_ts_solve: dt_min must be finite and nonnegative."))
    dt_max === nothing ||
        (isfinite(dt_max) && dt_max > 0) ||
        throw(ArgumentError("petsc_ts_solve: dt_max must be finite and positive."))
    nsteps = round(Int, (tf - t0) / dtt)
    nsteps >= 1 || throw(
        ArgumentError(
            "petsc_ts_solve: (final_time - start_time)/dt must be at least one step."
        ),
    )
    if adapt_type === :none
        abs(T(nsteps) * dtt - (tf - t0)) <= T(1.0e-10) * max(one(T), abs(tf - t0)) || throw(
            ArgumentError(
                "petsc_ts_solve: final_time - start_time must be an integer multiple of dt.",
            ),
        )
        step_cap = max_steps === nothing ? nsteps : Int(max_steps)
    else
        step_cap = max_steps === nothing ? max(1000, 10 * nsteps) : Int(max_steps)
    end
    step_cap >= 1 || throw(ArgumentError("petsc_ts_solve: max_steps must be positive."))
    n_local = length(x0)
    global_n = Int(MPI.Allreduce(n_local, +, comm))
    x0_local = Vector{T}(x0)
    explicit = jacobian !== nothing
    state = _PETScGenericTSState{T}(
        pc,
        comm,
        n_local,
        global_n,
        residual!,
        jacobian,
        matvec!,
        copy(x0_local),
        zeros(T, n_local),
        t0,
        zero(T),
        zeros(T, n_local),
        zeros(T, n_local),
        0,
        explicit,
        nothing,
        Int[],
        Int[],
        0,
    )
    matrix = nothing
    ts = nothing
    u = nothing
    try
        if explicit
            S0 = jacobian(x0_local, zeros(T, n_local), t0, inv(dtt))
            S0 isa AbstractMatrix || throw(
                ArgumentError(
                    "petsc_ts_solve: jacobian must return an AbstractMatrix, got $(typeof(S0)).",
                ),
            )
            size(S0) == (n_local, global_n) || throw(
                DimensionMismatch(
                    "petsc_ts_solve: jacobian has size $(size(S0)); expected ($n_local, $global_n).",
                ),
            )
            S = SparseMatrixCSC(S0)
            state.colptr = Vector{Int}(S.colptr)
            state.rowval = Vector{Int}(S.rowval)
            counts_local = vec(MPI.Allgather(Int[n_local], comm))
            rank_local = MPI.Comm_rank(comm)
            row_start = rank_local == 0 ? 0 : sum(view(counts_local, 1:rank_local))
            state.row_offset = row_start
            rows, cols = _csc_coo(S)
            if MPI.Comm_size(comm) == 1
                matrix = PETSc.PetscMat(pc, n_local, n_local; type=:seqaij)
                PETSc.set_preallocation_coo!(matrix, rows, cols)
                _petsc_set_mat_coo_entries!(pc, matrix, rows, cols, S.nzval)
            else
                d_nnz = zeros(Int, n_local)
                o_nnz = zeros(Int, n_local)
                local_block = (row_start + 1):(row_start + n_local)
                for j in axes(S, 2), idx in S.colptr[j]:(S.colptr[j + 1] - 1)
                    i = Int(S.rowval[idx])
                    if j in local_block
                        d_nnz[i] += 1
                    else
                        o_nnz[i] += 1
                    end
                end
                PetscInt = PETSc.inttype(pc)
                matrix = _DMPLEX_LIB.MatCreateAIJ(
                    pc,
                    comm,
                    PetscInt(n_local),
                    PetscInt(n_local),
                    PetscInt(global_n),
                    PetscInt(global_n),
                    PetscInt(0),
                    PetscInt.(d_nnz),
                    PetscInt(0),
                    PetscInt.(o_nnz),
                )
                _petsc_set_mat_coo_entries!(
                    pc, matrix, rows, cols, S.nzval; row_offset=row_start
                )
            end
            state.matrix = matrix
        else
            function mult!(y, x)
                vlocal = _ts_copy_local(T, x, n_local)
                ylocal = zeros(T, n_local)
                state.residual_evals += 1
                if state.matvec! !== nothing
                    state.matvec!(
                        ylocal,
                        vlocal,
                        copy(state.current_x),
                        copy(state.current_xdot),
                        state.current_t,
                        state.current_shift,
                    )
                    _ts_validate_output!(ylocal, n_local, "matvec!")
                else
                    xnorm = sqrt(MPI.Allreduce(sum(abs2, state.current_x), +, comm))
                    vnorm = sqrt(MPI.Allreduce(sum(abs2, vlocal), +, comm))
                    if vnorm == 0
                        fill!(ylocal, zero(T))
                    else
                        hstep = sqrt(eps(T)) * (one(T) + xnorm) / vnorm
                        xp = state.current_x .+ hstep .* vlocal
                        xdp = state.current_xdot .+ (hstep * state.current_shift) .* vlocal
                        fp = zeros(T, n_local)
                        f0 = zeros(T, n_local)
                        state.residual!(fp, xp, xdp, state.current_t)
                        state.residual!(
                            f0, state.current_x, state.current_xdot, state.current_t
                        )
                        _ts_validate_output!(fp, n_local, "residual!")
                        _ts_validate_output!(f0, n_local, "residual!")
                        ylocal .= (fp .- f0) ./ hstep
                    end
                end
                _ts_write_local!(y, ylocal)
                return nothing
            end
            diagonal_cb = if diagonal === nothing
                nothing
            else
                function diagonal_cb(d)
                    dlocal = zeros(T, n_local)
                    state.residual_evals += 1
                    diagonal(
                        state.current_x,
                        state.current_xdot,
                        state.current_t,
                        state.current_shift,
                        dlocal,
                    )
                    _ts_validate_output!(dlocal, n_local, "diagonal")
                    _ts_write_local!(d, dlocal)
                    return nothing
                end
            end
            matrix = PETSc.MatShell(
                mult!,
                pc,
                comm,
                n_local,
                n_local;
                global_rows=global_n,
                global_cols=global_n,
                diagonal=diagonal_cb,
            )
            state.matrix = matrix
        end
        function residual_cb!(F, _ts, t, x, xdot)
            xlocal = _ts_copy_local(T, x, n_local)
            xdotlocal = _ts_copy_local(T, xdot, n_local)
            copyto!(state.current_x, xlocal)
            copyto!(state.current_xdot, xdotlocal)
            state.current_t = convert(T, t)
            flocal = zeros(T, n_local)
            state.residual_evals += 1
            state.residual!(flocal, xlocal, xdotlocal, convert(T, t))
            _ts_validate_output!(flocal, n_local, "residual!")
            _ts_write_local!(F, flocal)
            return nothing
        end
        function ijacobian_cb!(A, _P, _ts, t, x, xdot, shift)
            xlocal = _ts_copy_local(T, x, n_local)
            xdotlocal = _ts_copy_local(T, xdot, n_local)
            copyto!(state.current_x, xlocal)
            copyto!(state.current_xdot, xdotlocal)
            state.current_t = convert(T, t)
            state.current_shift = convert(T, shift)
            state.jacobian === nothing && return nothing
            Sraw = state.jacobian(xlocal, xdotlocal, convert(T, t), convert(T, shift))
            Sraw isa AbstractMatrix || throw(
                ArgumentError(
                    "petsc_ts_solve: jacobian must return an AbstractMatrix, got $(typeof(Sraw)).",
                ),
            )
            size(Sraw) == (n_local, global_n) || throw(
                DimensionMismatch(
                    "petsc_ts_solve: jacobian has size $(size(Sraw)); expected ($n_local, $global_n).",
                ),
            )
            S = SparseMatrixCSC(Sraw)
            (S.colptr == state.colptr && S.rowval == state.rowval) || throw(
                ArgumentError(
                    "petsc_ts_solve: the Jacobian sparsity pattern changed between evaluations; preallocate a fixed pattern or use matvec!.",
                ),
            )
            all(isfinite, S.nzval) ||
                throw(ArgumentError("petsc_ts_solve: jacobian produced non-finite values."))
            rows, cols = _csc_coo(S)
            _petsc_set_mat_coo_entries!(
                pc, A, rows, cols, S.nzval; row_offset=state.row_offset
            )
            return nothing
        end
        effective_ksp = if ksp_type === nothing
            explicit ? nothing : "gmres"
        else
            String(ksp_type)
        end
        effective_pc = if pc_type === nothing
            explicit ? nothing : (diagonal === nothing ? "none" : "jacobi")
        else
            String(pc_type)
        end
        ts_opts = if effective_ksp === nothing && effective_pc === nothing
            (; options...)
        else
            extra = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs((; options...)))
            effective_ksp === nothing || (extra[:ksp_type] = effective_ksp)
            effective_pc === nothing || (extra[:pc_type] = effective_pc)
            (; extra...)
        end
        ts = PETSc.TS(
            pc, comm; prefix=String(petsc_prefix), options_at=:construction, ts_opts...
        )
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_adapt_type!(ts, adapt_type)
        if rtol !== nothing || atol !== nothing
            PETSc.set_tolerances!(ts; atol, rtol)
        end
        if dt_min !== nothing || dt_max !== nothing
            adapt = PETSc.LibPETSc.TSGetAdapt(pc, ts)
            hmin = dt_min === nothing ? zero(T) : convert(T, dt_min)
            hmax = dt_max === nothing ? convert(T, T(1.0e30)) : convert(T, dt_max)
            PETSc.LibPETSc.TSAdaptSetStepLimits(pc, adapt, hmin, hmax)
        end
        PETSc.set_time!(ts, t0)
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, step_cap)
        if adapt_type === :none
            PETSc.set_exact_final_time!(ts, PETSc.LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
        end
        if monitor !== nothing
            PETSc.set_monitor!(ts) do _ts_obj, step, t, uvec
                vals = _ts_copy_local(T, uvec, n_local)
                monitor(Int(step), Float64(t), vals)
                return nothing
            end
        end
        PETSc.set_ifunction!(ts) do F, _ts, t, x, xdot
            residual_cb!(F, _ts, t, x, xdot)
            return 0
        end
        PETSc.set_ijacobian!(ts, matrix) do A, P, _ts, t, x, xdot, shift
            ijacobian_cb!(A, P, _ts, t, x, xdot, shift)
            return 0
        end
        if event_function !== nothing
            petsc_ts_set_events!(
                ts,
                event_function;
                nevents=event_nevents,
                direction=event_direction,
                terminate=event_terminate,
                postevent=event_postevent,
                tolerance=event_tolerance,
            )
        end
        u = _petsc_tao_local_vec(pc, comm, x0_local, global_n)
        PETSc.solve!(u, ts)
        xout = _ts_copy_local(T, u, n_local)
        return (;
            solution=xout,
            final_time=Float64(PETSc.solve_time(ts)),
            dt=Float64(dtt),
            steps=Int(PETSc.step_number(ts)),
            rejected_steps=Int(PETSc.step_rejections(ts)),
            snes_iterations=Int(PETSc.snes_iterations(ts)),
            ksp_iterations=Int(PETSc.ksp_iterations(ts)),
            converged_reason=PETSc.converged_reason(ts),
            residual_evaluations=state.residual_evals,
        )
    finally
        ts === nothing || begin
            petsc_ts_clear_events!(ts)
            PETSc.destroy!(ts)
        end
        u === nothing || PETSc.destroy!(u)
        matrix === nothing || PETSc.destroy!(matrix)
    end
end
