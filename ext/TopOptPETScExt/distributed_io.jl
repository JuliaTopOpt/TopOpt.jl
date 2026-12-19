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
    end
    return throw(
        ArgumentError(
            "save_mesh: cannot extract a density vector from $(typeof(obj)); pass a local density vector or an optimizer result with `.density`.",
        ),
    )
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

function _dmda_write_vtk(
    filename::AbstractString, prob::PETScDMDAProblem{T,D}, full_density::Vector{T}
) where {T,D}
    vtk_type =
        D == 2 ? WriteVTK.VTKCellTypes.VTK_QUAD : WriteVTK.VTKCellTypes.VTK_HEXAHEDRON
    corners = _corner_offsets(Val(D))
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
            _global_point_index(ntuple(q -> cell[q] + corners[a][q], Val(D)), prob.nodes)
            for a in eachindex(corners)
        ]
        push!(cells, WriteVTK.MeshCell(vtk_type, node_ids))
        push!(kept_density, full_density[gi])
    end
    vtkfile = WriteVTK.vtk_grid(filename, coords, cells)
    isempty(kept_density) || WriteVTK.vtk_cell_data(vtkfile, kept_density, "density")
    return WriteVTK.vtk_save(vtkfile)
end

"""
    save_mesh(filename, prob::PETScDMDAProblem[, density_or_result])

Write the distributed DMDA density field to a VTK unstructured grid on rank 0.
`density_or_result` defaults to `prob.density`, contains one density per locally
owned cell, or is an optimizer result with `.density`/`.local_density`. The
returned path list is populated on rank 0 and empty on other ranks; this call
is collective on the problem communicator.
"""
function TopOpt.save_mesh(filename::AbstractString, prob::PETScDMDAProblem)
    return TopOpt.save_mesh(filename, prob, prob.density)
end

function TopOpt.save_mesh(
    filename::AbstractString, prob::PETScDMDAProblem, density_or_result
)
    density = _extract_petsc_density(prob, density_or_result)
    full = _dmda_full_density(prob, density)
    MPI.Comm_rank(prob.comm) == 0 || return String[]
    return _dmda_write_vtk(filename, prob, full)
end

"""
    save_mesh(filename, prob::PETScDMPlexProblem[, density_or_result])

Write the distributed DMPlex density field to a VTK unstructured grid on rank 0
by gathering owned-cell densities into original TopOpt cell order and calling
TopOpt's `save_mesh` for the underlying problem. `density_or_result` defaults
to `prob.density`, contains one density per locally owned cell, or is an
optimizer result with `.density`/`.local_density`. The returned path list is
populated on rank 0 and empty on other ranks; this call is collective on the
problem communicator.
"""
function TopOpt.save_mesh(filename::AbstractString, prob::PETScDMPlexProblem)
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; cannot save its mesh."))
    return TopOpt.save_mesh(filename, prob, prob.density)
end

function TopOpt.save_mesh(
    filename::AbstractString, prob::PETScDMPlexProblem, density_or_result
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
    MPI.Comm_rank(prob.comm) == 0 || return String[]
    return TopOpt.save_mesh(filename, prob.problem, full)
end
