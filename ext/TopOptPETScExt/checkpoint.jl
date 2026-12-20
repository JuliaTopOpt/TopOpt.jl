function _petsc_checkpoint_density_size(prob::PETScDMDAProblem)
    return prod(prob.nels), length(prob.density)
end

function _petsc_checkpoint_density_size(prob::PETScDMPlexProblem)
    return prob.total_cells, length(prob.density)
end

function _petsc_checkpoint_field_layout(prob::PETScDMDAProblem)
    ndof_node = prob.dofs_per_node
    nnodes = prod(prob.nodes)
    local_entries = ndof_node * length(_dmda_owned_nodes(prob))
    return ndof_node, nnodes, local_entries
end

function _petsc_checkpoint_field_layout(prob::PETScDMPlexProblem)
    ndof_node = size(prob.elementinfo.metadata.node_dofs, 1)
    nnodes = Ferrite.getnnodes(prob.problem.ch.dh.grid)
    local_entries = ndof_node * length(_dmplex_owned_node_ids(prob))
    return ndof_node, nnodes, local_entries
end

function _petsc_checkpoint_vec(
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem},
    values::AbstractVector{T},
    global_size::Int,
    name::String,
) where {T}
    vec = PETSc.PetscVec(prob.petsclib, prob.comm, global_size; local_size=length(values))
    try
        if !isempty(values)
            PETSc.with_local_array!(vec; read=false) do arr
                return copyto!(arr, values)
            end
        end
        _DMPLEX_LIB.PetscObjectSetName(prob.petsclib, vec, name)
        return vec
    catch
        PETSc.destroy!(vec)
        rethrow()
    end
end

function _petsc_checkpoint_local_vec(vec, ::Type{T}) where {T}
    return PETSc.with_local_array!(vec; read=true) do arr
        return Vector{T}(arr)
    end
end

"""
    petsc_save_checkpoint(filename, prob[, density_or_result];
                          field=nothing, field_name=nothing)

Write a distributed PETSc HDF5 checkpoint on the problem communicator. The
density vector is saved as dataset `density`; when a local nodal `field` is
supplied (or extracted from a forward result's `.solution`), it is saved as
`field_name` (default `temperature` for heat or `displacement` for elasticity).
The checkpoint stores each rank's local vector layout, so loading assumes the
same communicator size and partitioning. Returns `String(filename)` on all
ranks; the file is written cooperatively by PETSc's parallel HDF5 viewer.
"""
function petsc_save_checkpoint(
    filename::AbstractString,
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem},
    density_or_result=prob.density;
    field=nothing,
    field_name=nothing,
)
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; cannot save a checkpoint."))
    density = _extract_petsc_density(prob, density_or_result)
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "petsc_save_checkpoint: expected $(length(prob.density)) local cell densities, got $(length(density)).",
        ),
    )
    T = eltype(prob.density)
    density_global, _ = _petsc_checkpoint_density_size(prob)
    selected_field = _extract_petsc_field(prob, density_or_result, field)
    ndof_node, nnodes, local_field_entries = _petsc_checkpoint_field_layout(prob)
    if selected_field !== nothing
        length(selected_field) == local_field_entries || throw(
            DimensionMismatch(
                "petsc_save_checkpoint: expected $local_field_entries local nodal field entries, got $(length(selected_field)).",
            ),
        )
    end
    field_tag = if selected_field === nothing
        nothing
    elseif field_name === nothing
        ndof_node == 1 ? "temperature" : "displacement"
    else
        String(field_name)
    end
    if field_tag !== nothing
        field_tag == "density" && throw(
            ArgumentError("petsc_save_checkpoint: field_name must not be \"density\".")
        )
        isempty(field_tag) &&
            throw(ArgumentError("petsc_save_checkpoint: field_name must not be empty."))
    end
    pc = prob.petsclib
    density_vec = nothing
    field_vec = nothing
    viewer = nothing
    try
        density_vec = _petsc_checkpoint_vec(
            prob, Vector{T}(density), density_global, "density"
        )
        if selected_field !== nothing
            field_global = ndof_node * nnodes
            field_vec = _petsc_checkpoint_vec(
                prob, Vector{T}(selected_field), field_global, field_tag
            )
        end
        viewer = _DMPLEX_LIB.PetscViewerHDF5Open(
            pc, prob.comm, String(filename), _DMPLEX_LIB.FILE_MODE_WRITE
        )
        _DMPLEX_LIB.VecView(pc, density_vec, viewer)
        field_vec === nothing || _DMPLEX_LIB.VecView(pc, field_vec, viewer)
        return String(filename)
    finally
        viewer === nothing || _DMPLEX_LIB.PetscViewerDestroy(pc, viewer)
        density_vec === nothing || PETSc.destroy!(density_vec)
        field_vec === nothing || PETSc.destroy!(field_vec)
    end
end

"""
    petsc_load_checkpoint(filename, prob; field_name=nothing)

Load a distributed PETSc HDF5 checkpoint written by
[`petsc_save_checkpoint`](@ref). Returns `(density, field, field_name)` where
`density` is a local cell vector, and `field` is `nothing` unless `field_name`
is supplied, in which case it is loaded from the named HDF5 dataset (for
example `"temperature"` or `"displacement"`). Loading assumes the same
communicator size and partitioning used to write the checkpoint. The call is
collective on the problem communicator.
"""
function petsc_load_checkpoint(
    filename::AbstractString,
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem};
    field_name=nothing,
)
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; cannot load a checkpoint."))
    exists_here = MPI.Comm_rank(prob.comm) == 0 ? isfile(filename) : false
    exists = MPI.bcast(exists_here, 0, prob.comm)
    exists || throw(
        ArgumentError("petsc_load_checkpoint: checkpoint file '$filename' does not exist."),
    )
    pc = prob.petsclib
    T = eltype(prob.density)
    density_global, local_density_entries = _petsc_checkpoint_density_size(prob)
    ndof_node, nnodes, local_field_entries = _petsc_checkpoint_field_layout(prob)
    viewer = nothing
    density_vec = nothing
    field_vec = nothing
    try
        viewer = _DMPLEX_LIB.PetscViewerHDF5Open(
            pc, prob.comm, String(filename), _DMPLEX_LIB.FILE_MODE_READ
        )
        density_vec = _petsc_checkpoint_vec(
            prob, zeros(T, local_density_entries), density_global, "density"
        )
        _DMPLEX_LIB.VecLoad(pc, density_vec, viewer)
        density = _petsc_checkpoint_local_vec(density_vec, T)
        field = nothing
        loaded_field_name = nothing
        if field_name !== nothing
            loaded_field_name = String(field_name)
            field_global = ndof_node * nnodes
            field_vec = _petsc_checkpoint_vec(
                prob, zeros(T, local_field_entries), field_global, loaded_field_name
            )
            _DMPLEX_LIB.VecLoad(pc, field_vec, viewer)
            field = _petsc_checkpoint_local_vec(field_vec, T)
        end
        return (; density, field, field_name=loaded_field_name)
    finally
        viewer === nothing || _DMPLEX_LIB.PetscViewerDestroy(pc, viewer)
        density_vec === nothing || PETSc.destroy!(density_vec)
        field_vec === nothing || PETSc.destroy!(field_vec)
    end
end

function _petsc_named_hdf5_vec(
    pc, comm, values::AbstractVector, global_size::Int, name::String
)
    T = PETSc.scalartype(pc)
    local_values = Vector{T}(values)
    length(local_values) <= global_size || throw(
        DimensionMismatch(
            "field '$name' has local length $(length(local_values)) exceeding global size $global_size.",
        ),
    )
    vec = PETSc.PetscVec(pc, comm, global_size; local_size=length(local_values))
    try
        if !isempty(local_values)
            PETSc.with_local_array!(vec; read=false, write=true) do arr
                length(arr) == length(local_values) || throw(
                    DimensionMismatch(
                        "PETSc vector for '$name' has local size $(length(arr)); expected $(length(local_values)).",
                    ),
                )
                return copyto!(arr, local_values)
            end
        end
        _DMPLEX_LIB.PetscObjectSetName(pc, vec, name)
        return vec
    catch
        PETSc.destroy!(vec)
        rethrow()
    end
end

function _petsc_fields_iter(fields)
    if fields isa NamedTuple
        return ((String(k), v) for (k, v) in pairs(fields))
    elseif fields isa AbstractDict
        return ((String(k), v) for (k, v) in fields)
    end
    return throw(
        ArgumentError(
            "fields must be a NamedTuple or dictionary of name => local vector, got $(typeof(fields)).",
        ),
    )
end

"""
    petsc_save_fields_hdf5(filename, prob; fields, global_sizes=nothing)

Write arbitrary named distributed PETSc vectors to one parallel HDF5 file.
`fields` is a `NamedTuple` or dictionary mapping names to local owned vectors.
Each vector's global size defaults to the MPI sum of its local length; pass a
dictionary/NamedTuple `global_sizes` to override this for fields that are not
simply partitioned across ranks. Returns `String(filename)` on all ranks.
"""
function petsc_save_fields_hdf5(
    filename::AbstractString,
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem};
    fields,
    global_sizes=nothing,
)
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; cannot save HDF5 fields."))
    entries = collect(_petsc_fields_iter(fields))
    isempty(entries) && throw(ArgumentError("fields must contain at least one vector."))
    names = first.(entries)
    length(unique(names)) == length(names) ||
        throw(ArgumentError("field names must be unique, got $(names)."))
    all(!isempty, names) || throw(ArgumentError("field names must not be empty."))
    pc = prob.petsclib
    T = PETSc.scalartype(pc)
    viewer = nothing
    vecs = Pair{String,Any}[]
    try
        for (name, values) in entries
            local_values = Vector(values)
            expected_T = T
            global_size = if global_sizes === nothing
                MPI.Allreduce(length(local_values), +, prob.comm)
            elseif global_sizes isa NamedTuple
                haskey(global_sizes, Symbol(name)) ||
                    throw(ArgumentError("global_sizes has no entry for field '$name'."))
                Int(global_sizes[Symbol(name)])
            elseif global_sizes isa AbstractDict
                haskey(global_sizes, name) ||
                    haskey(global_sizes, Symbol(name)) ||
                    throw(ArgumentError("global_sizes has no entry for field '$name'."))
                Int(get(global_sizes, name, get(global_sizes, Symbol(name), 0)))
            else
                throw(
                    ArgumentError(
                        "global_sizes must be nothing, a NamedTuple, or a dictionary."
                    ),
                )
            end
            global_size >= length(local_values) || throw(
                DimensionMismatch(
                    "global size $global_size for field '$name' is smaller than its local length $(length(local_values)).",
                ),
            )
            vec = _petsc_named_hdf5_vec(pc, prob.comm, local_values, global_size, name)
            push!(vecs, name => vec)
        end
        viewer = _DMPLEX_LIB.PetscViewerHDF5Open(
            pc, prob.comm, String(filename), _DMPLEX_LIB.FILE_MODE_WRITE
        )
        for (_, vec) in vecs
            _DMPLEX_LIB.VecView(pc, vec, viewer)
        end
        return String(filename)
    finally
        viewer === nothing || _DMPLEX_LIB.PetscViewerDestroy(pc, viewer)
        for (_, vec) in vecs
            PETSc.destroy!(vec)
        end
    end
end

"""
    petsc_load_fields_hdf5(filename, prob, names; local_sizes)

Load named distributed vectors written by [`petsc_save_fields_hdf5`](@ref).
`names` is a collection of dataset names and `local_sizes` is a dictionary or
`NamedTuple` mapping each name to the local vector length on this rank (or an
integer applied to every name). Returns a `NamedTuple` keyed by the dataset
names. Global sizes are the MPI sums of `local_sizes`.
"""
function petsc_load_fields_hdf5(
    filename::AbstractString,
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem},
    names::Union{Tuple,AbstractVector};
    local_sizes,
)
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; cannot load HDF5 fields."))
    isempty(names) && throw(ArgumentError("names must contain at least one dataset."))
    exists_here = MPI.Comm_rank(prob.comm) == 0 ? isfile(filename) : false
    exists = MPI.bcast(exists_here, 0, prob.comm)
    exists ||
        throw(ArgumentError("petsc_load_fields_hdf5: file '$filename' does not exist."))
    pc = prob.petsclib
    T = PETSc.scalartype(pc)
    resolved = String[]
    local_lengths = Int[]
    for raw_name in names
        name = String(raw_name)
        local_n = if local_sizes isa Integer
            Int(local_sizes)
        elseif local_sizes isa NamedTuple
            haskey(local_sizes, Symbol(name)) ||
                throw(ArgumentError("local_sizes has no entry for field '$name'."))
            Int(local_sizes[Symbol(name)])
        elseif local_sizes isa AbstractDict
            value = get(local_sizes, name, get(local_sizes, Symbol(name), nothing))
            value === nothing &&
                throw(ArgumentError("local_sizes has no entry for field '$name'."))
            Int(value)
        else
            throw(ArgumentError("local_sizes must be an integer, NamedTuple, or dictionary."))
        end
        local_n >= 0 || throw(
            ArgumentError(
                "local size for field '$name' must be nonnegative, got $local_n."
            ),
        )
        push!(resolved, name)
        push!(local_lengths, local_n)
    end
    length(unique(resolved)) == length(resolved) ||
        throw(ArgumentError("dataset names must be unique, got $resolved."))
    viewer = nothing
    loaded = Pair{String,Any}[]
    vecs = Any[]
    try
        viewer = _DMPLEX_LIB.PetscViewerHDF5Open(
            pc, prob.comm, String(filename), _DMPLEX_LIB.FILE_MODE_READ
        )
        for (name, local_n) in zip(resolved, local_lengths)
            global_n = MPI.Allreduce(local_n, +, prob.comm)
            vec = _petsc_named_hdf5_vec(pc, prob.comm, zeros(T, local_n), global_n, name)
            push!(vecs, vec)
            _DMPLEX_LIB.VecLoad(pc, vec, viewer)
            local_vals = PETSc.with_local_array!(vec; read=true, write=false) do arr
                return Vector{T}(arr)
            end
            push!(loaded, name => local_vals)
        end
        keys_sym = Tuple(Symbol(name) for name in resolved)
        return NamedTuple{keys_sym}(Tuple(last.(loaded)))
    finally
        viewer === nothing || _DMPLEX_LIB.PetscViewerDestroy(pc, viewer)
        for vec in vecs
            PETSc.destroy!(vec)
        end
    end
end

"""
    petsc_save_trajectory(filename, prob, solutions; times=nothing,
                          field_name="temperature")

Write a sequence of local nodal fields (for example transient heat
temperatures) plus their times to a parallel HDF5 file. Each snapshot is stored
as `\$(field_name)_0001`, `\$(field_name)_0002`, ... in the same layout used by
[`petsc_save_checkpoint`](@ref); `times` is stored as dataset `times` (rank 0
owns all `length(solutions)` time values). The number of snapshots is encoded
in the `steps` dataset. Loading assumes the same communicator size and
partitioning. Returns `String(filename)`.
"""
function petsc_save_trajectory(
    filename::AbstractString,
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem},
    solutions::AbstractVector;
    times=nothing,
    field_name::AbstractString="temperature",
)
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; cannot save a trajectory."))
    isempty(solutions) && throw(ArgumentError("solutions must not be empty."))
    tag = String(field_name)
    (isempty(tag) || tag == "density" || tag == "times" || tag == "steps") && throw(
        ArgumentError(
            "field_name must be nonempty and not 'density', 'times', or 'steps', got $(repr(field_name)).",
        ),
    )
    ndof_node, nnodes, local_field_entries = _petsc_checkpoint_field_layout(prob)
    field_global = ndof_node * nnodes
    nsteps = length(solutions)
    ntimes = times === nothing ? nsteps : length(times)
    ntimes == nsteps || throw(
        DimensionMismatch(
            "times has length $ntimes; expected $nsteps (one per solution snapshot)."
        ),
    )
    time_values = times === nothing ? collect(0.0:(nsteps - 1)) : Float64.(times)
    all(isfinite, time_values) || throw(ArgumentError("trajectory times must be finite."))
    pc = prob.petsclib
    T = PETSc.scalartype(pc)
    rank = MPI.Comm_rank(prob.comm)
    viewer = nothing
    vecs = Any[]
    try
        viewer = _DMPLEX_LIB.PetscViewerHDF5Open(
            pc, prob.comm, String(filename), _DMPLEX_LIB.FILE_MODE_WRITE
        )
        times_local = rank == 0 ? time_values : T[]
        times_vec = _petsc_named_hdf5_vec(pc, prob.comm, times_local, nsteps, "times")
        push!(vecs, times_vec)
        _DMPLEX_LIB.VecView(pc, times_vec, viewer)
        steps_vec = _petsc_named_hdf5_vec(
            pc, prob.comm, rank == 0 ? T[nsteps] : T[], 1, "steps"
        )
        push!(vecs, steps_vec)
        _DMPLEX_LIB.VecView(pc, steps_vec, viewer)
        for (k, raw_solution) in enumerate(solutions)
            values = Vector(raw_solution)
            length(values) == local_field_entries || throw(
                DimensionMismatch(
                    "trajectory snapshot $k has $(length(values)) local entries; expected $local_field_entries.",
                ),
            )
            name = "$(tag)_$(lpad(k, 4, '0'))"
            vec = _petsc_named_hdf5_vec(pc, prob.comm, values, field_global, name)
            push!(vecs, vec)
            _DMPLEX_LIB.VecView(pc, vec, viewer)
        end
        return String(filename)
    finally
        viewer === nothing || _DMPLEX_LIB.PetscViewerDestroy(pc, viewer)
        for vec in vecs
            PETSc.destroy!(vec)
        end
    end
end

"""
    petsc_load_trajectory(filename, prob; field_name="temperature")

Load a trajectory written by [`petsc_save_trajectory`](@ref). Returns
`(; times, solutions, steps, field_name)`, where `times` and `steps` are the
same on all ranks and `solutions` is a vector of local nodal fields. The
communicator size and partitioning must match the writer.
"""
function petsc_load_trajectory(
    filename::AbstractString,
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem};
    field_name::AbstractString="temperature",
)
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; cannot load a trajectory."))
    exists_here = MPI.Comm_rank(prob.comm) == 0 ? isfile(filename) : false
    exists = MPI.bcast(exists_here, 0, prob.comm)
    exists ||
        throw(ArgumentError("petsc_load_trajectory: file '$filename' does not exist."))
    tag = String(field_name)
    (isempty(tag) || tag == "density" || tag == "times" || tag == "steps") && throw(
        ArgumentError(
            "field_name must be nonempty and not 'density', 'times', or 'steps', got $(repr(field_name)).",
        ),
    )
    pc = prob.petsclib
    T = PETSc.scalartype(pc)
    rank = MPI.Comm_rank(prob.comm)
    ndof_node, nnodes, local_field_entries = _petsc_checkpoint_field_layout(prob)
    field_global = ndof_node * nnodes
    viewer = nothing
    vecs = Any[]
    try
        viewer = _DMPLEX_LIB.PetscViewerHDF5Open(
            pc, prob.comm, String(filename), _DMPLEX_LIB.FILE_MODE_READ
        )
        # Read step count first (dataset of global length 1 on rank 0).
        steps_vec = _petsc_named_hdf5_vec(
            pc, prob.comm, rank == 0 ? zeros(T, 1) : T[], 1, "steps"
        )
        push!(vecs, steps_vec)
        _DMPLEX_LIB.VecLoad(pc, steps_vec, viewer)
        steps_here = PETSc.with_local_array!(steps_vec; read=true, write=false) do arr
            return rank == 0 && length(arr) == 1 ? Int(round(real(arr[1]))) : 0
        end
        steps = MPI.bcast(Int(steps_here), 0, prob.comm)
        steps >= 1 || throw(
            ArgumentError(
                "petsc_load_trajectory: invalid step count $steps in '$filename'."
            ),
        )
        times_local = rank == 0 ? zeros(T, steps) : T[]
        times_vec = _petsc_named_hdf5_vec(pc, prob.comm, times_local, steps, "times")
        push!(vecs, times_vec)
        _DMPLEX_LIB.VecLoad(pc, times_vec, viewer)
        times_rank0 = PETSc.with_local_array!(times_vec; read=true, write=false) do arr
            return rank == 0 ? Float64.(real.(arr)) : Float64[]
        end
        times = MPI.bcast(times_rank0, 0, prob.comm)
        solutions = Vector{Vector{T}}(undef, steps)
        for k in 1:steps
            name = "$(tag)_$(lpad(k, 4, '0'))"
            vec = _petsc_named_hdf5_vec(
                pc, prob.comm, zeros(T, local_field_entries), field_global, name
            )
            push!(vecs, vec)
            _DMPLEX_LIB.VecLoad(pc, vec, viewer)
            solutions[k] = PETSc.with_local_array!(vec; read=true, write=false) do arr
                return Vector{T}(arr)
            end
        end
        return (; times, solutions, steps, field_name=tag)
    finally
        viewer === nothing || _DMPLEX_LIB.PetscViewerDestroy(pc, viewer)
        for vec in vecs
            PETSc.destroy!(vec)
        end
    end
end
