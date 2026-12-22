const WriteVTK = TopOpt.TopOptProblems.InputOutput.VTK.WriteVTK

function _petsc_gather_owned_cells(
    values::AbstractVector{T}, cell_ids::Vector{Int}, total_cells::Int, comm
) where {T}
    length(values) == length(cell_ids) || throw(
        DimensionMismatch(
            "distributed VTK export: got $(length(values)) values for $(length(cell_ids)) owned cells.",
        ),
    )
    counts = vec(MPI.Allgather(Int[length(cell_ids)], comm))
    all_ids = Vector{Int}(undef, sum(counts))
    all_values = Vector{T}(undef, sum(counts))
    MPI.Allgatherv!(cell_ids, MPI.VBuffer(all_ids, counts), comm)
    MPI.Allgatherv!(collect(T, values), MPI.VBuffer(all_values, counts), comm)
    full = Vector{T}(undef, total_cells)
    seen = falses(total_cells)
    for (cellid, value) in zip(all_ids, all_values)
        1 <= cellid <= total_cells || throw(
            ArgumentError(
                "distributed VTK export: cell id $cellid is outside 1:$total_cells."
            ),
        )
        seen[cellid] && throw(
            ArgumentError(
                "distributed VTK export: duplicate original cell id $cellid across ranks.",
            ),
        )
        full[cellid] = value
        seen[cellid] = true
    end
    all(seen) || throw(
        ArgumentError(
            "distributed VTK export: gathered cells do not cover all $total_cells cells.",
        ),
    )
    return full
end

function _extract_petsc_density(prob, obj)
    if obj isa AbstractVector
        return obj
    elseif hasproperty(obj, :density) && getproperty(obj, :density) isa AbstractVector
        return getproperty(obj, :density)
    elseif hasproperty(obj, :local_density) &&
        getproperty(obj, :local_density) isa AbstractVector
        return getproperty(obj, :local_density)
    elseif hasproperty(obj, :solution) || hasproperty(obj, :solutions)
        return prob.density
    end
    return throw(
        ArgumentError(
            "save_mesh: cannot extract a density vector from $(typeof(obj)); pass a local density vector, an optimizer result with `.density`, or a forward result with `.solution`.",
        ),
    )
end

function _extract_petsc_field(prob, density_or_result, field)
    field !== nothing && return field
    density_or_result isa AbstractVector && return nothing
    if hasproperty(density_or_result, :solution) &&
        getproperty(density_or_result, :solution) isa AbstractVector
        return getproperty(density_or_result, :solution)
    end
    return nothing
end

function _petsc_prepare_field(
    prob, field, ndof_node::Int, node_ids::Vector{Int}, nnodes::Int, field_name
)
    field === nothing && return nothing, nothing
    field isa AbstractVector || throw(
        ArgumentError(
            "save_mesh: nodal field must be an AbstractVector, got $(typeof(field))."
        ),
    )
    expected = ndof_node * length(node_ids)
    length(field) == expected || throw(
        DimensionMismatch(
            "save_mesh: expected $expected local nodal solution entries ($ndof_node components for $(length(node_ids)) owned nodes), got $(length(field)).",
        ),
    )
    T = eltype(prob.density)
    if ndof_node == 1
        full = _petsc_gather_owned_cells(Vector{T}(field), node_ids, nnodes, prob.comm)
        name = field_name === nothing ? "temperature" : String(field_name)
        return full, name
    end
    components = Vector{Vector{T}}(undef, ndof_node)
    for comp in 1:ndof_node
        local_comp = Vector{T}(undef, length(node_ids))
        for k in eachindex(node_ids)
            local_comp[k] = convert(T, field[(k - 1) * ndof_node + comp])
        end
        components[comp] = _petsc_gather_owned_cells(
            local_comp, node_ids, nnodes, prob.comm
        )
    end
    vector_field = zeros(T, 3, nnodes)
    for comp in 1:min(ndof_node, 3)
        vector_field[comp, :] .= components[comp]
    end
    name = field_name === nothing ? "displacement" : String(field_name)
    return vector_field, name
end

function _dmda_full_density(
    prob::PETScDMDAProblem{T,D}, density::AbstractVector
) where {T,D}
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "save_mesh: expected $(length(prob.density)) local cell densities, got $(length(density)).",
        ),
    )
    local_ids = Int[
        _global_point_index(Tuple(cell), prob.nels) + 1 for cell in prob.owned_cells
    ]
    return _petsc_gather_owned_cells(
        Vector{T}(density), local_ids, prod(prob.nels), prob.comm
    )
end

function _dmda_owned_node_ids(prob::PETScDMDAProblem{T,D}) where {T,D}
    return Int[
        _global_point_index(node, prob.nodes) + 1 for node in _dmda_owned_nodes(prob)
    ]
end

function _dmda_vtk_corner_offsets(::Val{2})
    return ((0, 0), (1, 0), (1, 1), (0, 1))
end
function _dmda_vtk_corner_offsets(::Val{3})
    return (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    )
end

function _dmda_write_vtk(
    filename::AbstractString,
    prob::PETScDMDAProblem{T,D},
    full_density::Vector{T};
    point_field=nothing,
    point_field_name=nothing,
) where {T,D}
    vtk_type =
        D == 2 ? WriteVTK.VTKCellTypes.VTK_QUAD : WriteVTK.VTKCellTypes.VTK_HEXAHEDRON
    corners = _dmda_vtk_corner_offsets(Val(D))
    nnodes = prod(prob.nodes)
    coords = Matrix{T}(undef, D, nnodes)
    for node in CartesianIndices(prob.nodes)
        idx = _global_point_index(Tuple(node), prob.nodes) + 1
        for d in 1:D
            coords[d, idx] = convert(T, node[d] - 1) * prob.sizes[d]
        end
    end
    cells = WriteVTK.MeshCell[]
    kept_density = T[]
    for cell in CartesianIndices(prob.nels)
        gi = _global_point_index(Tuple(cell), prob.nels) + 1
        full_density[gi] >= T(0.5) || continue
        node_ids = Int[
            _global_point_index(ntuple(q -> cell[q] + corners[a][q], Val(D)), prob.nodes) +
            1 for a in eachindex(corners)
        ]
        push!(cells, WriteVTK.MeshCell(vtk_type, node_ids))
        push!(kept_density, full_density[gi])
    end
    vtkfile = WriteVTK.vtk_grid(filename, coords, cells)
    isempty(kept_density) || WriteVTK.vtk_cell_data(vtkfile, kept_density, "density")
    point_field === nothing ||
        WriteVTK.vtk_point_data(vtkfile, point_field, point_field_name)
    return WriteVTK.vtk_save(vtkfile)
end

function _dmplex_write_vtk(
    filename::AbstractString,
    prob::PETScDMPlexProblem{T,D},
    full_density::Vector{T};
    point_field=nothing,
    point_field_name=nothing,
) where {T,D}
    grid = prob.problem.ch.dh.grid
    celltype = Ferrite.cell_to_vtkcell(Ferrite.getcelltype(grid))
    cells = WriteVTK.MeshCell[]
    kept_density = T[]
    for (i, cell) in enumerate(Ferrite.CellIterator(grid))
        full_density[i] >= T(0.5) || continue
        push!(cells, WriteVTK.MeshCell(celltype, copy(Ferrite.getnodes(cell))))
        push!(kept_density, full_density[i])
    end
    nnodes = Ferrite.getnnodes(grid)
    coords = Matrix{T}(undef, D, nnodes)
    for (nodeidx, node) in enumerate(Ferrite.getnodes(grid)), d in 1:D
        coords[d, nodeidx] = convert(T, node.x[d])
    end
    vtkfile = WriteVTK.vtk_grid(filename, coords, cells)
    isempty(kept_density) || WriteVTK.vtk_cell_data(vtkfile, kept_density, "density")
    point_field === nothing ||
        WriteVTK.vtk_point_data(vtkfile, point_field, point_field_name)
    return WriteVTK.vtk_save(vtkfile)
end

"""
    save_mesh(filename, prob::PETScDMDAProblem[, density_or_result];
              field=nothing, field_name=nothing)

Write the distributed DMDA density field to a VTK unstructured grid on rank 0.
`density_or_result` defaults to `prob.density`, contains one density per locally
owned cell, or is an optimizer/forward result with `.density`/`.local_density`
or `.solution`. When a local nodal `field` is supplied (or extracted from a
forward result), it is gathered and written as VTK point data: `temperature`
for heat problems or `displacement` for elasticity unless `field_name` is given.
The returned path list is populated on rank 0 and empty on other ranks; this
call is collective on the problem communicator.
"""
function TopOpt.save_mesh(
    filename::AbstractString, prob::PETScDMDAProblem; field=nothing, field_name=nothing
)
    prob.active ||
        throw(ArgumentError("PETScDMDAProblem has been destroyed; cannot save its mesh."))
    return TopOpt.save_mesh(filename, prob, prob.density; field, field_name)
end

function TopOpt.save_mesh(
    filename::AbstractString,
    prob::PETScDMDAProblem,
    density_or_result;
    field=nothing,
    field_name=nothing,
)
    prob.active ||
        throw(ArgumentError("PETScDMDAProblem has been destroyed; cannot save its mesh."))
    density = _extract_petsc_density(prob, density_or_result)
    full = _dmda_full_density(prob, density)
    selected_field = _extract_petsc_field(prob, density_or_result, field)
    point_field, point_field_name = _petsc_prepare_field(
        prob,
        selected_field,
        prob.dofs_per_node,
        _dmda_owned_node_ids(prob),
        prod(prob.nodes),
        field_name,
    )
    MPI.Comm_rank(prob.comm) == 0 || return String[]
    return _dmda_write_vtk(filename, prob, full; point_field, point_field_name)
end

"""
    save_mesh(filename, prob::PETScDMPlexProblem[, density_or_result];
              field=nothing, field_name=nothing)

Write the distributed DMPlex density field to a VTK unstructured grid on rank 0
by gathering owned-cell densities into original TopOpt cell order. `density_or_result`
defaults to `prob.density`, contains one density per locally owned cell, or is
an optimizer/forward result with `.density`/`.local_density` or `.solution`.
When a local nodal `field` is supplied (or extracted from a forward result), it
is gathered in original Ferrite node order and written as VTK point data:
`temperature` for heat problems or `displacement` for elasticity unless
`field_name` is given. The returned path list is populated on rank 0 and empty
on other ranks; this call is collective on the problem communicator.
"""
function TopOpt.save_mesh(
    filename::AbstractString, prob::PETScDMPlexProblem; field=nothing, field_name=nothing
)
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; cannot save its mesh."))
    return TopOpt.save_mesh(filename, prob, prob.density; field, field_name)
end

function TopOpt.save_mesh(
    filename::AbstractString,
    prob::PETScDMPlexProblem,
    density_or_result;
    field=nothing,
    field_name=nothing,
)
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; cannot save its mesh."))
    density = _extract_petsc_density(prob, density_or_result)
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "save_mesh: expected $(length(prob.density)) local cell densities, got $(length(density)).",
        ),
    )
    T = eltype(prob.density)
    full = _petsc_gather_owned_cells(
        Vector{T}(density), prob.local_cell_ids, prob.total_cells, prob.comm
    )
    selected_field = _extract_petsc_field(prob, density_or_result, field)
    metadata = prob.elementinfo.metadata
    ndof_node = size(metadata.node_dofs, 1)
    nnodes = Ferrite.getnnodes(prob.problem.ch.dh.grid)
    point_field, point_field_name = _petsc_prepare_field(
        prob, selected_field, ndof_node, _dmplex_owned_node_ids(prob), nnodes, field_name
    )
    MPI.Comm_rank(prob.comm) == 0 || return String[]
    return _dmplex_write_vtk(filename, prob, full; point_field, point_field_name)
end
