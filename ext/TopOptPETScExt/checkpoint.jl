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
