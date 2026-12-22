function _petsc_dmplex_cell_centroid(prob::PETScDMPlexProblem, cellid::Int)
    grid = prob.problem.ch.dh.grid
    cell = Ferrite.getcells(grid, cellid)
    dim = TopOpt.TopOptProblems.getdim(prob.problem)
    c = zeros(Float64, dim)
    for node in cell.nodes
        x = Ferrite.getnodes(grid, node).x
        for d in 1:dim
            c[d] += Float64(x[d])
        end
    end
    c ./= length(cell.nodes)
    return c
end

function _petsc_dmplex_node_coord(prob::PETScDMPlexProblem, node1::Int)
    grid = prob.problem.ch.dh.grid
    x = Ferrite.getnodes(grid, node1).x
    dim = TopOpt.TopOptProblems.getdim(prob.problem)
    return Float64[Float64(x[d]) for d in 1:dim]
end

"""
    petsc_dmplex_transfer_density(source, target, density=source.density;
                                  method=:auto)

Transfer a local owned-cell density vector from a `PETScDMPlexProblem` (or
repartitioned/adapted version) to another `PETScDMPlexProblem`.

- `method=:auto` uses exact original Ferrite cell ids when both problems have
  the same total cell count, and otherwise falls back to nearest-cell-centroid
  interpolation.
- `method=:cell_id` requires identical cell ids and copies them directly.
- `method=:nearest` copies the density of the nearest old cell centroid to each
  target cell centroid.

This is the density-migration building block for adaptive/repartitioned DMPlex
workflows; the target problem metadata must already describe the new mesh.
"""
function petsc_dmplex_transfer_density(
    source::PETScDMPlexProblem,
    target::PETScDMPlexProblem,
    density=source.density;
    method::Symbol=:auto,
)
    source.active || throw(ArgumentError("source DMPlex problem has been destroyed."))
    target.active || throw(ArgumentError("target DMPlex problem has been destroyed."))
    length(density) == length(source.density) || throw(
        DimensionMismatch(
            "density has length $(length(density)); expected $(length(source.density)) local source entries.",
        ),
    )
    method in (:auto, :cell_id, :nearest) || throw(
        ArgumentError(
            "transfer method must be :auto, :cell_id, or :nearest, got $(repr(method))."
        ),
    )
    T = eltype(density)
    counts = vec(MPI.Allgather(Int[length(source.local_cell_ids)], source.comm))
    all_ids = Int[]
    if source.comm === target.comm && sum(counts) > 0
        all_ids = _petsc_allgatherv_local(source.local_cell_ids, source.comm)
    end
    all_vals = _petsc_allgatherv_local(Vector{T}(density), source.comm)
    global_by_id = Dict{Int,T}()
    for (cid, val) in zip(all_ids, all_vals)
        global_by_id[cid] = val
    end
    can_use_ids =
        method === :cell_id ||
        (method === :auto && source.total_cells == target.total_cells)
    if can_use_ids
        if length(global_by_id) != source.total_cells
            method === :cell_id && throw(
                DimensionMismatch(
                    "cell_id transfer requires every source cell to be present on the source communicator.",
                ),
            )
            can_use_ids = false
        else
            ok = true
            for cid in target.local_cell_ids
                if !haskey(global_by_id, cid)
                    ok = false
                    break
                end
            end
            if !ok
                method === :cell_id && throw(
                    ArgumentError(
                        "source and target cell ids do not match; use method=:nearest."
                    ),
                )
                can_use_ids = false
            end
        end
    end
    if can_use_ids
        return T[global_by_id[cid] for cid in target.local_cell_ids]
    end
    # Nearest old-cell centroid transfer. Gather source centroids so every rank
    # can interpolate its target cells.
    dim = TopOpt.TopOptProblems.getdim(source.problem)
    local_centroids = Vector{Float64}(undef, length(source.local_cell_ids) * dim)
    for (i, cid) in enumerate(source.local_cell_ids)
        c = _petsc_dmplex_cell_centroid(source, cid)
        for d in 1:dim
            local_centroids[(i - 1) * dim + d] = c[d]
        end
    end
    all_centroids = _petsc_allgatherv_local(local_centroids, source.comm)
    n_src = length(all_vals)
    target_values = Vector{T}(undef, length(target.local_cell_ids))
    for (ti, cid) in enumerate(target.local_cell_ids)
        c = _petsc_dmplex_cell_centroid(target, cid)
        best = 1
        best_d2 = Inf
        for j in 1:n_src
            d2 = 0.0
            for d in 1:dim
                diff = all_centroids[(j - 1) * dim + d] - c[d]
                d2 += diff * diff
            end
            if d2 < best_d2
                best_d2 = d2
                best = j
            end
        end
        target_values[ti] = all_vals[best]
    end
    return target_values
end

"""
    petsc_dmplex_transfer_field(source, target, field; method=:auto)

Transfer a local owned-vertex nodal field from `source` to `target`. On the
same mesh, node ids are copied directly; across refined meshes the value at the
nearest old node in physical coordinates is used. The field must use the
standard local owned-vertex, component-major layout of
[`petsc_dmplex_forward`](@ref).
"""
function petsc_dmplex_transfer_field(
    source::PETScDMPlexProblem, target::PETScDMPlexProblem, field; method::Symbol=:auto
)
    source.active || throw(ArgumentError("source DMPlex problem has been destroyed."))
    target.active || throw(ArgumentError("target DMPlex problem has been destroyed."))
    method in (:auto, :node_id, :nearest) ||
        throw(ArgumentError("field transfer method must be :auto, :node_id, or :nearest."))
    ndof_src = size(source.elementinfo.metadata.node_dofs, 1)
    ndof_tgt = size(target.elementinfo.metadata.node_dofs, 1)
    ndof_src == ndof_tgt || throw(
        DimensionMismatch(
            "source field has $ndof_src components per node; target expects $ndof_tgt."
        ),
    )
    src_nodes = _dmplex_owned_node_ids(source)
    expected = ndof_src * length(src_nodes)
    length(field) == expected || throw(
        DimensionMismatch(
            "field has length $(length(field)); expected $expected local nodal entries."
        ),
    )
    T = eltype(field)
    local_ids = src_nodes
    local_field = Vector{T}(field)
    counts_nodes = vec(MPI.Allgather(Int[length(local_ids)], source.comm))
    all_nodes =
        sum(counts_nodes) > 0 ? _petsc_allgatherv_local(local_ids, source.comm) : Int[]
    counts_field = ndof_src .* counts_nodes
    all_field = _petsc_allgatherv_local(local_field, source.comm)
    source_map = Dict{Int,Vector{T}}()
    pos = 1
    for node in all_nodes
        vals = Vector{T}(undef, ndof_src)
        for comp in 1:ndof_src
            vals[comp] = all_field[pos]
            pos += 1
        end
        source_map[node] = vals
    end
    can_use_ids = method === :node_id || method === :auto
    if can_use_ids
        ok = true
        for node in _dmplex_owned_node_ids(target)
            if !haskey(source_map, node)
                ok = false
                break
            end
        end
        if !ok
            method === :node_id && throw(
                ArgumentError(
                    "source and target node ids do not match; use method=:nearest."
                ),
            )
            can_use_ids = false
        end
    end
    tgt_nodes = _dmplex_owned_node_ids(target)
    out = Vector{T}(undef, ndof_tgt * length(tgt_nodes))
    if can_use_ids
        pos = 0
        for node in tgt_nodes
            vals = source_map[node]
            for comp in 1:ndof_tgt
                pos += 1
                out[pos] = vals[comp]
            end
        end
        return out
    end
    dim = TopOpt.TopOptProblems.getdim(source.problem)
    local_coords = Vector{Float64}(undef, length(all_nodes) * dim)
    for (i, node) in enumerate(all_nodes)
        x = _petsc_dmplex_node_coord(source, node)
        for d in 1:dim
            local_coords[(i - 1) * dim + d] = x[d]
        end
    end
    # `all_nodes` already contains every rank's source nodes.
    pos = 0
    for node in tgt_nodes
        c = _petsc_dmplex_node_coord(target, node)
        best = 1
        best_d2 = Inf
        for j in 1:length(all_nodes)
            d2 = 0.0
            for d in 1:dim
                diff = local_coords[(j - 1) * dim + d] - c[d]
                d2 += diff * diff
            end
            if d2 < best_d2
                best_d2 = d2
                best = j
            end
        end
        vals = source_map[all_nodes[best]]
        for comp in 1:ndof_tgt
            pos += 1
            out[pos] = vals[comp]
        end
    end
    return out
end

"""
    petsc_dmplex_transfer_fields(source, target;
                                 density=source.density, field=nothing,
                                 method=:auto)

Convenience wrapper that transfers a density vector and optional nodal field
between DMPlex problems (for example after repartitioning or rebuilding a
TopOpt problem on a refined mesh).
"""
function petsc_dmplex_transfer_fields(
    source::PETScDMPlexProblem,
    target::PETScDMPlexProblem;
    density=source.density,
    field=nothing,
    method::Symbol=:auto,
)
    new_density = petsc_dmplex_transfer_density(source, target, density; method=method)
    new_field = if field === nothing
        nothing
    else
        petsc_dmplex_transfer_field(source, target, field; method=method)
    end
    return (; density=new_density, field=new_field)
end

"""
    petsc_device_type(::Type{T}=Float64; petsclib=nothing)

Return the current PETSc device type as a `Symbol` (`:host`, `:cuda`, `:hip`,
or `:sycl`). On CPU-only PETSc builds this returns `:host`. Device/GPU vector
and matrix arrays depend on PETSc's build and hardware availability; this query
is the lightweight capability hook for selecting PETSc `vec_type`/`mat_type`
options in device-enabled environments.
"""
function petsc_device_type(::Type{T}=Float64; petsclib=nothing) where {T}
    pc = petsclib === nothing ? _petsc_lib(T) : petsclib
    _ensure_petsc_initialized!(pc)
    ctx = PETSc.LibPETSc.PetscDeviceContextCreate(pc)
    try
        dt = PETSc.LibPETSc.PetscDeviceContextGetDeviceType(pc, ctx)
        return if dt == PETSc.LibPETSc.PETSC_DEVICE_CUDA
            :cuda
        elseif dt == PETSc.LibPETSc.PETSC_DEVICE_HIP
            :hip
        elseif dt == PETSc.LibPETSc.PETSC_DEVICE_SYCL
            :sycl
        else
            :host
        end
    finally
        PETSc.LibPETSc.PetscDeviceContextDestroy(pc, ctx)
    end
end

"""
    petsc_device_info(::Type{T}=Float64; petsclib=nothing)

Return a named tuple describing the current PETSc device type:
`(; type, is_host, is_cuda, is_hip, is_sycl)`.
"""
function petsc_device_info(::Type{T}=Float64; petsclib=nothing) where {T}
    kind = petsc_device_type(T; petsclib)
    return (;
        type=kind,
        is_host=kind === :host,
        is_cuda=kind === :cuda,
        is_hip=kind === :hip,
        is_sycl=kind === :sycl,
    )
end
