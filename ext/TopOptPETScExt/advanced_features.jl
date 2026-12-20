"""
    PetscFieldSplitConfig

Owned container for the `IS` objects passed to a PETSc `PCFieldSplit`.
PETSc borrows these index sets, so the container must stay alive while the
preconditioner uses them; [`destroy!`](@ref) releases them explicitly.
"""
mutable struct PetscFieldSplitConfig
    pc::Any
    isets::Vector{Any}
    names::Vector{String}
    active::Bool
end

function PETSc.destroy!(config::PetscFieldSplitConfig)
    config.active || return nothing
    for is in config.isets
        PETSc.destroy!(is)
    end
    empty!(config.isets)
    empty!(config.names)
    config.active = false
    return nothing
end

const _PETSC_FIELDSPLIT_CONFIGS = IdDict{Any,PetscFieldSplitConfig}()

function _drop_fieldsplit_config!(key)
    config = pop!(_PETSC_FIELDSPLIT_CONFIGS, key, nothing)
    config === nothing || PETSc.destroy!(config)
    return nothing
end

function _cleanup_solver_extras!(solver::GenericFEASolver)
    _drop_fieldsplit_config!(solver)
    return nothing
end

function _petsc_solver_ksp(solver::GenericFEASolver)
    state = get(_PETSC_SOLVER_STATES, solver, nothing)
    state === nothing && return nothing
    if state isa PETScSNESState
        return PETSc.ksp(state.snes)
    end
    return state.ksp
end

"""
    petsc_pc(solver)

Return the PETSc `PC` owned by the cached KSP (or SNES KSP) for `solver`, or
`nothing` if the solver has not run yet or its state was destroyed. Useful with
the `PETSc.jl` high-level PC API to inspect or reconfigure a preconditioner
after the first solve.
"""
function petsc_pc(solver::GenericFEASolver)
    ksp = _petsc_solver_ksp(solver)
    return ksp === nothing ? nothing : PETSc.pc(ksp)
end

"""
    petsc_set_pc!(solver, pc_type::Symbol)

Set the PETSc preconditioner type (for example `:gamg`, `:mg`, `:lu`,
`:fieldsplit`, or `:hypre`) on the cached PC of `solver` after its first solve.
Returns the PC. Constructor options such as `pc_type="gamg"` are usually
preferable because they are applied before the first setup; this helper is for
inspecting or reconfiguring an already-created solver state.
"""
function petsc_set_pc!(solver::GenericFEASolver, pc_type::Symbol)
    pc = petsc_pc(solver)
    pc === nothing && throw(
        ArgumentError(
            "petsc_set_pc! requires a cached PETSc KSP; run the solver once before reconfiguring its preconditioner.",
        ),
    )
    return PETSc.set_type!(pc, pc_type)
end

function _fieldsplit_names(names, nsplits::Int)
    if names === nothing
        return ["field_$k" for k in 0:(nsplits - 1)]
    end
    length(names) == nsplits || throw(
        DimensionMismatch(
            "field split names has length $(length(names)); expected $nsplits."
        ),
    )
    out = String[String(name) for name in names]
    all(!isempty, out) ||
        throw(ArgumentError("field split names must not contain empty strings."))
    length(unique(out)) == length(out) ||
        throw(ArgumentError("field split names must be unique: $(out)."))
    return out
end

function _validate_fieldsplit_indices(indices, n::Int, zero_based::Bool)
    idx = Int[]
    for entry in indices
        value = Int(entry)
        i = zero_based ? value + 1 : value
        1 <= i <= n || throw(
            ArgumentError(
                "field split index $value is outside the valid range " *
                (zero_based ? "0:$(n - 1)" : "1:$n") *
                ".",
            ),
        )
        push!(idx, i)
    end
    isempty(idx) && throw(ArgumentError("field split index sets must not be empty."))
    return idx
end

function _petsc_apply_field_split!(
    ksp,
    splits::AbstractVector;
    names=nothing,
    zero_based::Bool=false,
    split_type::Symbol=:additive,
    sub_ksp_type::Symbol=:preonly,
    sub_pc_type::Symbol=:lu,
)
    isempty(splits) && throw(ArgumentError("field split requires at least one split."))
    pc = PETSc.pc(ksp)
    lib = typeof(pc).parameters[1]
    Amat, _ = PETSc.LibPETSc.PCGetOperators(lib, pc)
    sz = size(Amat)
    sz[1] == sz[2] ||
        throw(DimensionMismatch("field split requires a square operator, got size $sz."))
    n = sz[1]
    n > 0 || throw(ArgumentError("field split requires a nonempty operator."))
    comm = PETSc.LibPETSc.PetscObjectGetComm(lib, Amat)
    split_names = _fieldsplit_names(names, length(splits))
    composite = if split_type === :additive
        PETSc.LibPETSc.PC_COMPOSITE_ADDITIVE
    elseif split_type === :multiplicative
        PETSc.LibPETSc.PC_COMPOSITE_MULTIPLICATIVE
    elseif split_type === :symmetric_multiplicative
        PETSc.LibPETSc.PC_COMPOSITE_SYMMETRIC_MULTIPLICATIVE
    elseif split_type === :schur
        PETSc.LibPETSc.PC_COMPOSITE_SCHUR
    elseif split_type === :special
        PETSc.LibPETSc.PC_COMPOSITE_SPECIAL
    else
        throw(
            ArgumentError(
                "field split_type must be :additive, :multiplicative, :symmetric_multiplicative, :schur, or :special; got $(repr(split_type)).",
            ),
        )
    end
    PETSc.set_type!(pc, :fieldsplit)
    PETSc.LibPETSc.PCFieldSplitSetType(lib, pc, composite)
    PETSc.set_post_setup!(pc) do p
        nsub, subksps = PETSc.LibPETSc.PCFieldSplitGetSubKSP(lib, p)
        for sub in subksps
            PETSc.set_type!(sub, sub_ksp_type)
            PETSc.set_type!(PETSc.pc(sub), sub_pc_type)
        end
        return p
    end
    isets = Any[]
    config = PetscFieldSplitConfig(pc, isets, String[], true)
    try
        for (name, indices) in zip(split_names, splits)
            idx1 = _validate_fieldsplit_indices(indices, n, zero_based)
            idx0 = Int.(idx1 .- 1)
            is = PETSc.LibPETSc.ISCreateGeneral(
                lib,
                comm,
                PETSc.inttype(lib)(length(idx0)),
                PETSc.inttype(lib).(idx0),
                PETSc.LibPETSc.PETSC_COPY_VALUES,
            )
            push!(isets, is)
            PETSc.set_fieldsplit_is!(pc, name, is)
            push!(config.names, name)
        end
        return config
    catch
        PETSc.destroy!(config)
        rethrow()
    end
end

"""
    petsc_field_split!(solver, splits; names=nothing, zero_based=false)
    petsc_field_split!(ksp, splits; names=nothing, zero_based=false)

Install a PETSc `PCFieldSplit` on the cached KSP of a TopOpt solver (or on a
PETSc `KSP` directly). `splits` is a collection of index sets, each a vector of
one-based global DOF indices (pass `zero_based=true` for PETSc's native 0-based
numbering). Optional `names` assigns the split names used by PETSc options such
as `fieldsplit_0_ksp_type`. The solver must have solved at least once so its
cached KSP exists; the split is applied to subsequent solves. Configure the
composite type with `split_type` and the default sub-solvers with
`sub_ksp_type`/`sub_pc_type` (default `preonly`/`lu`). The split is configured
by a post-setup hook so the sub-solvers are installed before their next solve.

Returns a [`PetscFieldSplitConfig`](@ref). For a solver the config is owned by
the cached PETSc state and released by `destroy_petsc_state!`; for a raw KSP the
caller should call `PETSc.destroy!(config)` after the KSP is destroyed.
"""
function petsc_field_split!(
    solver::GenericFEASolver,
    splits::AbstractVector;
    names=nothing,
    zero_based::Bool=false,
    split_type::Symbol=:additive,
    sub_ksp_type::Symbol=:preonly,
    sub_pc_type::Symbol=:lu,
)
    ksp = _petsc_solver_ksp(solver)
    ksp === nothing && throw(
        ArgumentError(
            "petsc_field_split! requires a cached PETSc KSP; run the solver once before configuring field splits.",
        ),
    )
    _drop_fieldsplit_config!(solver)
    config = _petsc_apply_field_split!(
        ksp, splits; names, zero_based, split_type, sub_ksp_type, sub_pc_type
    )
    _PETSC_FIELDSPLIT_CONFIGS[solver] = config
    return config
end

function petsc_field_split!(
    ksp::PETSc.LibPETSc.AbstractKSP,
    splits::AbstractVector;
    names=nothing,
    zero_based::Bool=false,
    split_type::Symbol=:additive,
    sub_ksp_type::Symbol=:preonly,
    sub_pc_type::Symbol=:lu,
)
    return _petsc_apply_field_split!(
        ksp, splits; names, zero_based, split_type, sub_ksp_type, sub_pc_type
    )
end

"""
    petsc_available_direct_solvers(::Type{T}=Float64)

Return the PETSc matrix factorization packages available for LU on the PETSc
library with scalar type `T`, as a vector of package names such as `"petsc"`,
`"umfpack"`, `"mumps"`, or `"superlu_dist"`.
"""
function petsc_available_direct_solvers(::Type{T}=Float64) where {T}
    pc = _ensure_petsc_initialized!(_petsc_lib(T))
    S = sparse([one(T) zero(T); zero(T) one(T)])
    M = PETSc.PetscMat(pc, S)
    names = String[]
    try
        for name in (
            "petsc",
            "umfpack",
            "mumps",
            "superlu_dist",
            "superlu",
            "pastix",
            "pardiso",
            "cholmod",
        )
            available = PETSc.LibPETSc.MatGetFactorAvailable(
                pc, M, name, PETSc.LibPETSc.MAT_FACTOR_LU
            )
            available && push!(names, name)
        end
    finally
        PETSc.destroy!(M)
    end
    return names
end

"""
    petsc_direct_solver_available(name, ::Type{T}=Float64)

Return whether the LU factorization package `name` is available for scalar type
`T`.
"""
function petsc_direct_solver_available(name::AbstractString, ::Type{T}=Float64) where {T}
    pc = _ensure_petsc_initialized!(_petsc_lib(T))
    S = sparse([one(T) zero(T); zero(T) one(T)])
    M = PETSc.PetscMat(pc, S)
    try
        return Bool(
            PETSc.LibPETSc.MatGetFactorAvailable(
                pc, M, String(name), PETSc.LibPETSc.MAT_FACTOR_LU
            ),
        )
    finally
        PETSc.destroy!(M)
    end
end

"""
    petsc_log_stage(f, name; petsclib=nothing)

Run `f()` inside a named PETSc logging stage. The stage is registered and
pushed before `f` and popped in a `finally` block. Returns the value returned by
`f`. This makes assembly, solve, filtering, and optimization phases visible in
`-log_view` or [`petsc_log_view`](@ref).
"""
function petsc_log_stage(f::Function, name::AbstractString; petsclib=nothing)
    pc = petsclib === nothing ? _petsc_lib(Float64) : petsclib
    _ensure_petsc_initialized!(pc)
    Bool(PETSc.LibPETSc.PetscLogIsActive(pc)) || PETSc.LibPETSc.PetscLogDefaultBegin(pc)
    stage = PETSc.LibPETSc.PetscLogStageRegister(pc, String(name))
    PETSc.LibPETSc.PetscLogStagePush(pc, stage)
    try
        return f()
    finally
        PETSc.LibPETSc.PetscLogStagePop(pc)
    end
end

"""
    petsc_log_view(filename; petsclib=nothing)

Write PETSc's current performance log to `filename` using an ASCII viewer.
Returns `String(filename)`.
"""
function petsc_log_view(filename::AbstractString; petsclib=nothing)
    pc = petsclib === nothing ? _petsc_lib(Float64) : petsclib
    _ensure_petsc_initialized!(pc)
    Bool(PETSc.LibPETSc.PetscLogIsActive(pc)) || PETSc.LibPETSc.PetscLogDefaultBegin(pc)
    viewer = nothing
    try
        viewer = PETSc.LibPETSc.PetscViewerASCIIOpen(pc, MPI.COMM_SELF, String(filename))
        PETSc.LibPETSc.PetscLogView(pc, viewer)
        return String(filename)
    finally
        viewer === nothing || PETSc.LibPETSc.PetscViewerDestroy(pc, viewer)
    end
end

"""
    PetscSFHandle

Owned wrapper around a PETSc `PetscSF` star forest. Destroy it with
`PETSc.destroy!`.
"""
mutable struct PetscSFHandle
    petsclib::Any
    comm::Any
    sf::Any
    nroots::Int
    nleaves::Int
    active::Bool
end

function PETSc.destroy!(handle::PetscSFHandle)
    handle.active || return nothing
    PETSc.LibPETSc.PetscSFDestroy(handle.petsclib, handle.sf)
    handle.sf = C_NULL
    handle.active = false
    return nothing
end

function _petsc_sf_create(pc, comm)
    return PETSc.LibPETSc.PetscSFCreate(pc, comm)
end

"""
    petsc_sf_graph(local_roots, remote_ranks, remote_indices;
                   comm=MPI.COMM_SELF, petsclib=nothing)

Create a PETSc `PetscSF` star forest on `comm`. `local_roots` has one entry per
local root on this rank (commonly `collect(0:nroots-1)`); the
`remote_ranks`/`remote_indices` vectors give the owning rank and local root
index of each leaf, with `nleaves=length(remote_ranks)`. For a purely local map
on one rank with `n` roots and a leaf-to-root permutation `perm` (one-based
Julia indices), use
`petsc_sf_graph(collect(0:n-1), zeros(Int, n), perm .- 1)`.
Returns a [`PetscSFHandle`](@ref).
"""
function petsc_sf_graph(
    local_roots::AbstractVector{<:Integer},
    remote_ranks::AbstractVector{<:Integer},
    remote_indices::AbstractVector{<:Integer};
    comm=MPI.COMM_SELF,
    petsclib=nothing,
)
    length(remote_ranks) == length(remote_indices) || throw(
        DimensionMismatch("remote_ranks and remote_indices must have the same length.")
    )
    nroots = length(local_roots)
    pc = petsclib === nothing ? _petsc_lib(Float64) : petsclib
    _ensure_petsc_initialized!(pc)
    ilocal = Int.(local_roots)
    iremote = [
        PETSc.LibPETSc.PetscSFNode(PETSc.inttype(pc)(r), PETSc.inttype(pc)(i)) for
        (r, i) in zip(remote_ranks, remote_indices)
    ]
    sf = nothing
    try
        sf = _petsc_sf_create(pc, comm)
        PETSc.LibPETSc.PetscSFSetGraph(
            pc,
            sf,
            PETSc.inttype(pc)(nroots),
            PETSc.inttype(pc)(length(remote_ranks)),
            ilocal,
            PETSc.LibPETSc.PETSC_COPY_VALUES,
            iremote,
            PETSc.LibPETSc.PETSC_COPY_VALUES,
        )
        PETSc.LibPETSc.PetscSFSetUp(pc, sf)
        return PetscSFHandle(pc, comm, sf, Int(nroots), length(remote_ranks), true)
    catch
        sf === nothing || PETSc.LibPETSc.PetscSFDestroy(pc, sf)
        rethrow()
    end
end

function _petsc_sf_mpi_op(op)
    op in (:replace, :sum, :min, :max) || throw(
        ArgumentError(
            "petsc_sf operation must be :replace, :sum, :min, or :max, got $(repr(op))."
        ),
    )
    return if op === :replace
        MPI.REPLACE
    elseif op === :sum
        MPI.SUM
    elseif op === :min
        MPI.MIN
    else
        MPI.MAX
    end
end

function _petsc_sf_datatype(::Type{T}) where {T}
    return MPI.Datatype(T)
end

"""
    petsc_sf_bcast!(leaves, handle, roots; op=:replace)

Broadcast root values to leaves using `handle`. `roots` has length
`handle.nroots` and `leaves` has length `handle.nleaves` on this rank. Returns
`leaves`.
"""
function petsc_sf_bcast!(
    leaves::AbstractVector, handle::PetscSFHandle, roots::AbstractVector; op=:replace
)
    handle.active || throw(ArgumentError("PetscSFHandle has been destroyed."))
    length(roots) == handle.nroots || throw(
        DimensionMismatch(
            "root vector has length $(length(roots)); expected $(handle.nroots)."
        ),
    )
    length(leaves) == handle.nleaves || throw(
        DimensionMismatch(
            "leaf vector has length $(length(leaves)); expected $(handle.nleaves)."
        ),
    )
    T = promote_type(eltype(roots), eltype(leaves))
    root_buf = Vector{T}(roots)
    leaf_buf = Vector{T}(leaves)
    mpiop = _petsc_sf_mpi_op(op)
    dt = _petsc_sf_datatype(T)
    PETSc.LibPETSc.PetscSFBcastBegin(
        handle.petsclib, handle.sf, dt, root_buf, leaf_buf, mpiop
    )
    PETSc.LibPETSc.PetscSFBcastEnd(
        handle.petsclib, handle.sf, dt, root_buf, leaf_buf, mpiop
    )
    copyto!(leaves, leaf_buf)
    return leaves
end

"""
    petsc_sf_reduce!(roots, handle, leaves; op=:sum)

Reduce leaf values into root values using `handle`, with `op` one of
`:replace`, `:sum`, `:min`, or `:max`. Returns `roots`.
"""
function petsc_sf_reduce!(
    roots::AbstractVector, handle::PetscSFHandle, leaves::AbstractVector; op=:sum
)
    handle.active || throw(ArgumentError("PetscSFHandle has been destroyed."))
    length(roots) == handle.nroots || throw(
        DimensionMismatch(
            "root vector has length $(length(roots)); expected $(handle.nroots)."
        ),
    )
    length(leaves) == handle.nleaves || throw(
        DimensionMismatch(
            "leaf vector has length $(length(leaves)); expected $(handle.nleaves)."
        ),
    )
    T = promote_type(eltype(roots), eltype(leaves))
    root_buf = Vector{T}(roots)
    leaf_buf = Vector{T}(leaves)
    mpiop = _petsc_sf_mpi_op(op)
    dt = _petsc_sf_datatype(T)
    PETSc.LibPETSc.PetscSFReduceBegin(
        handle.petsclib, handle.sf, dt, leaf_buf, root_buf, mpiop
    )
    PETSc.LibPETSc.PetscSFReduceEnd(
        handle.petsclib, handle.sf, dt, leaf_buf, root_buf, mpiop
    )
    copyto!(roots, root_buf)
    return roots
end

"""
    petsc_tie_constraints(K, f; master_to_slaves)

Eliminate tied degrees of freedom from a serial sparse system `K u = f` by
substituting each slave variable with its master variable, `u_slave = u_master`.
`master_to_slaves` is a dictionary or vector of pairs mapping a master one-based
DOF index to one or more slave one-based indices. Returns
`(K_reduced, f_reduced, old_to_new)` where `old_to_new` maps original DOF
indices to reduced indices (slaves map to their master's reduced index). This
provides multi-point/periodic tie elimination for small systems alongside the
general `PetscSF` wrappers.
"""
function petsc_tie_constraints(K::SparseMatrixCSC, f::AbstractVector; master_to_slaves)
    n = size(K, 1)
    size(K, 2) == n || throw(DimensionMismatch("K must be square, got size $(size(K))."))
    length(f) == n || throw(DimensionMismatch("f has length $(length(f)); expected $n."))
    pairs = if master_to_slaves isa AbstractDict
        collect(master_to_slaves)
    else
        collect(master_to_slaves)
    end
    parent = collect(1:n)

    function find!(i)
        while parent[i] != i
            parent[i] = parent[parent[i]]
            i = parent[i]
        end
        return i
    end
    function union!(a, b)
        ra, rb = find!(a), find!(b)
        ra == rb && return nothing
        parent[rb] = ra
        return nothing
    end
    for (master, slaves) in pairs
        m = Int(master)
        1 <= m <= n || throw(ArgumentError("master DOF $master is outside 1:$n."))
        slave_list = slaves isa Integer ? (Int(slaves),) : slaves
        for slave in slave_list
            s = Int(slave)
            1 <= s <= n || throw(ArgumentError("slave DOF $slave is outside 1:$n."))
            s == m && throw(ArgumentError("a DOF cannot be tied to itself (DOF $m)."))
            union!(m, s)
        end
    end
    roots = [find!(i) for i in 1:n]
    unique_roots = unique(roots)
    root_to_new = Dict(root => j for (j, root) in enumerate(unique_roots))
    old_to_new = [root_to_new[roots[i]] for i in 1:n]
    # Build the prolongation P (n x nreduced) with P[i, old_to_new[i]] = 1.
    m = length(unique_roots)
    P = spzeros(eltype(K), n, m)
    for i in 1:n
        P[i, old_to_new[i]] = one(eltype(K))
    end
    K_reduced = sparse(transpose(P) * K * P)
    f_reduced = Vector(transpose(P) * f)
    return K_reduced, f_reduced, old_to_new
end
