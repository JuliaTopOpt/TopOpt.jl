mutable struct _PETScNonlinearSNESState{T}
    pc::Any
    comm::Any
    n_local::Int
    global_n::Int
    residual!::Any
    jacobian::Any
    matvec!::Any
    xbuf::Vector{T}
    fbuf::Vector{T}
    fp::Vector{T}
    vbuf::Vector{T}
    ybuf::Vector{T}
    current_x::Vector{T}
    f0::Vector{T}
    residual_evals::Int
    explicit::Bool
    matrix::Any
    colptr::Vector{Int}
    rowval::Vector{Int}
    row_offset::Int
end

function _nl_validated_vector!(out::AbstractVector, x::AbstractVector, name::String)
    length(out) == length(x) || throw(
        DimensionMismatch("$name returned length $(length(out)); expected $(length(x))."),
    )
    all(isfinite, out) || throw(ArgumentError("$name produced non-finite values."))
    return out
end

"""
    petsc_snes_solve(residual!, x0; jacobian=nothing, matvec! = nothing,
                     comm=MPI.COMM_SELF, snes_type="newtonls",
                     snes_rtol=1e-10, snes_atol=1e-12, snes_max_it=30,
                     ksp_type=nothing, pc_type=nothing, ksp_rtol=1e-10,
                     petsc_prefix="", options...)

Solve a nonlinear system ``F(x) = 0`` with PETSc SNES. `residual!(F, x)` fills
the local residual vector `F` from the local state vector `x`. On a
multi-rank communicator both vectors are the local owned portion of a PETSc
vector; the residual callback is collective and should perform whatever global
reductions its physics requires.

Three Jacobian paths are supported:

- `jacobian(x)` returns a sparse local-row matrix with fixed sparsity pattern.
  On a distributed communicator it has size `(length(x0), global_n)` with
  one-based **global** column indices; the matrix is inspected at `x0` and
  updated in place.
- `matvec!(y, v, x)` fills `y = J(x) v` in a matrix-free PETSc `MatShell`.
- neither supplied: a matrix-free finite-difference Jacobian is built from
  `residual!`.

Returns a named tuple with local `x`, `objective_residual_norm`,
`iterations`, `converged_reason`, and `residual_evaluations`. PETSc SNES
options may be passed as keywords (for example `snes_type="newtonls"` or
`snes_mf_operator=true`) and are applied at construction.
"""
function petsc_snes_solve(
    residual!::Function,
    x0::AbstractVector;
    jacobian=nothing,
    (matvec!)=nothing,
    comm=MPI.COMM_SELF,
    snes_type::AbstractString="newtonls",
    snes_rtol::Real=1.0e-10,
    snes_atol::Real=1.0e-12,
    snes_max_it::Integer=30,
    ksp_type=nothing,
    pc_type=nothing,
    ksp_rtol::Real=1.0e-10,
    petsc_prefix::AbstractString="",
    options...,
)
    isempty(x0) && throw(ArgumentError("petsc_snes_solve: x0 must not be empty."))
    all(isfinite, x0) ||
        throw(ArgumentError("petsc_snes_solve: x0 must contain finite values."))
    max_it = Int(snes_max_it)
    max_it >= 0 ||
        throw(ArgumentError("petsc_snes_solve: snes_max_it must be nonnegative."))
    (snes_rtol >= 0 && snes_atol >= 0 && ksp_rtol >= 0) ||
        throw(ArgumentError("petsc_snes_solve: tolerances must be nonnegative."))
    if jacobian !== nothing && matvec! !== nothing
        throw(
            ArgumentError("petsc_snes_solve: specify either jacobian or matvec!, not both.")
        )
    end

    T0 = float(eltype(x0))
    pc = try
        _petsc_lib(T0)
    catch
        _petsc_lib(Float64)
    end
    _ensure_petsc_initialized!(pc)
    T = PETSc.scalartype(pc)
    n_local = length(x0)
    global_n = Int(MPI.Allreduce(n_local, +, comm))
    x0_local = Vector{T}(x0)

    explicit = jacobian !== nothing
    state = _PETScNonlinearSNESState{T}(
        pc,
        comm,
        n_local,
        Int(global_n),
        residual!,
        jacobian,
        matvec!,
        zeros(T, n_local),
        zeros(T, n_local),
        zeros(T, n_local),
        zeros(T, n_local),
        zeros(T, n_local),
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
    snes = nothing
    xvec = nothing
    rvec = nothing
    try
        if explicit
            S0 = jacobian(x0_local)
            S0 isa AbstractMatrix || throw(
                ArgumentError(
                    "petsc_snes_solve: jacobian(x) must return an AbstractMatrix, got $(typeof(S0)).",
                ),
            )
            size(S0) == (n_local, global_n) || throw(
                DimensionMismatch(
                    "petsc_snes_solve: jacobian has size $(size(S0)); expected ($n_local, $global_n).",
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
                ylocal = Vector{T}(undef, n_local)
                xlocal = Vector{T}(undef, n_local)
                PETSc.with_local_array!(y; read=false, write=true) do ya
                    PETSc.with_local_array!(x; read=true, write=false) do xa
                        return copyto!(xlocal, xa)
                    end
                end
                if state.matvec! !== nothing
                    state.matvec!(ylocal, xlocal, copy(state.current_x))
                    all(isfinite, ylocal) || throw(
                        ArgumentError(
                            "petsc_snes_solve: matvec! produced non-finite values."
                        ),
                    )
                    PETSc.with_local_array!(y; read=false, write=true) do ya
                        return copyto!(ya, ylocal)
                    end
                    return nothing
                end
                xnorm = MPI.Allreduce(sum(abs2, state.current_x), +, comm)
                vnorm = MPI.Allreduce(sum(abs2, xlocal), +, comm)
                xnorm = sqrt(xnorm)
                vnorm = sqrt(vnorm)
                vnorm == 0 && (
                    fill!(ylocal, zero(T));
                    PETSc.with_local_array!(y; read=false, write=true) do ya
                        return copyto!(ya, ylocal)
                    end;
                    return nothing
                )
                h = sqrt(eps(T)) * (one(T) + xnorm) / vnorm
                xp = state.current_x .+ h .* xlocal
                fp = zeros(T, n_local)
                state.residual_evals += 1
                state.residual!(fp, xp)
                _nl_validated_vector!(fp, xp, "residual!")
                ylocal .= (fp .- state.f0) ./ h
                PETSc.with_local_array!(y; read=false, write=true) do ya
                    return copyto!(ya, ylocal)
                end
                return nothing
            end
            matrix = PETSc.MatShell(
                mult!,
                pc,
                comm,
                n_local,
                n_local;
                global_rows=state.global_n,
                global_cols=state.global_n,
            )
            state.matrix = matrix
        end

        function residual_callback!(fx, _snes, x)
            xlocal = Vector{T}(undef, n_local)
            PETSc.with_local_array!(x; read=true, write=false) do xa
                return copyto!(xlocal, xa)
            end
            flocal = zeros(T, n_local)
            state.residual_evals += 1
            state.residual!(flocal, xlocal)
            _nl_validated_vector!(flocal, xlocal, "residual!")
            copyto!(state.current_x, xlocal)
            copyto!(state.f0, flocal)
            PETSc.with_local_array!(fx; read=false, write=true) do fa
                return copyto!(fa, flocal)
            end
            return nothing
        end

        function jacobian_callback!(J, _snes, x)
            xlocal = Vector{T}(undef, n_local)
            PETSc.with_local_array!(x; read=true, write=false) do xa
                return copyto!(xlocal, xa)
            end
            copyto!(state.current_x, xlocal)
            state.jacobian === nothing && return nothing
            Sraw = state.jacobian(xlocal)
            Sraw isa AbstractMatrix || throw(
                ArgumentError(
                    "petsc_snes_solve: jacobian(x) must return an AbstractMatrix, got $(typeof(Sraw)).",
                ),
            )
            size(Sraw) == (n_local, global_n) || throw(
                DimensionMismatch(
                    "petsc_snes_solve: jacobian has size $(size(Sraw)); expected ($n_local, $global_n).",
                ),
            )
            S = SparseMatrixCSC(Sraw)
            (S.colptr == state.colptr && S.rowval == state.rowval) || throw(
                ArgumentError(
                    "petsc_snes_solve: the Jacobian sparsity pattern changed between evaluations; preallocate a fixed pattern or use matvec!.",
                ),
            )
            all(isfinite, S.nzval) || throw(
                ArgumentError("petsc_snes_solve: jacobian produced non-finite values.")
            )
            rows, cols = _csc_coo(S)
            _petsc_set_mat_coo_entries!(
                pc, J, rows, cols, S.nzval; row_offset=state.row_offset
            )
            return nothing
        end

        snes_opts = (;
            snes_type=String(snes_type),
            snes_rtol=Float64(snes_rtol),
            snes_atol=Float64(snes_atol),
            snes_max_it=max_it,
            ksp_rtol=Float64(ksp_rtol),
        )
        ksp_t = ksp_type === nothing ? (explicit ? "preonly" : "gmres") : String(ksp_type)
        pc_t = pc_type === nothing ? (explicit ? "lu" : "none") : String(pc_type)
        snes_opts = merge(snes_opts, (; ksp_type=ksp_t, pc_type=pc_t))
        snes_opts = merge(snes_opts, (; options...))
        snes = PETSc.SNES(
            pc, comm; prefix=String(petsc_prefix), options_at=:construction, snes_opts...
        )
        xvec = PETSc.PetscVec(pc, comm, state.global_n; local_size=n_local)
        PETSc.with_local_array!(xvec; read=false, write=true) do xa
            return copyto!(xa, x0_local)
        end
        rvec = PETSc.PetscVec(pc, comm, state.global_n; local_size=n_local)
        PETSc.set_function!(residual_callback!, snes, rvec)
        PETSc.set_snes_jacobian!(jacobian_callback!, snes, matrix, matrix)
        PETSc.solve!(xvec, snes)
        xout = Vector{T}(undef, n_local)
        PETSc.with_local_array!(xvec; read=true, write=false) do xa
            return copyto!(xout, xa)
        end
        residual_norm = sqrt(MPI.Allreduce(sum(abs2, state.f0), +, comm))
        return (;
            x=xout,
            objective_residual_norm=Float64(residual_norm),
            iterations=Int(PETSc.iteration_number(snes)),
            converged_reason=PETSc.converged_reason(snes),
            residual_evaluations=state.residual_evals,
        )
    finally
        snes === nothing || PETSc.destroy!(snes)
        xvec === nothing || PETSc.destroy!(xvec)
        rvec === nothing || PETSc.destroy!(rvec)
        matrix === nothing || PETSc.destroy!(matrix)
    end
end
