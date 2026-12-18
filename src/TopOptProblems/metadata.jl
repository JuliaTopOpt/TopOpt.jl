"""
    struct Metadata
        cell_dofs
        dof_cells
        node_cells
        node_dofs
    end

An instance of the `Metadata` type stores ... information such as:
- `cell_dofs`: a `ndof_per_cell` x `ncells` matrix that maps `[localdofidx, cellidx]` into dof idx
    cell_dofs[j,cellidx] = j-th nodal dof of cell `cellidx`
- `dof_cells`: a `ncells_per_dof` x `ndofs` `RaggedArray` of `Tuple{Int, Int}` that maps each dof to its cells and its local dof idx in each cell
    dof_cells[dofidx] = [(cellidx, cell's local dof idx), ...]
- `node_cells`: a `ncells_per_node` x `nnodes` `RaggedArray` of `Tuple{Int, Int}` that maps each node to its cells and its local idx in each cell
    node_cells[node_idx] = [(cellidx, cell's local node idx), ...]
- `node_dofs`: a `ndofspernode x nnodes` Matrix that maps `[localdofidx, node_idx]` into dof indices
    node_dofs[j,nodeidx] = j-th dof of node `nodeidx`
"""
struct Metadata{Tc,Td,Tn1,Tn2}
    cell_dofs::Tc
    dof_cells::Td
    #node_first_cells::TTupleVec
    node_cells::Tn1
    node_dofs::Tn2
end

function _cell_dofs_and_incidence(dh::DofHandler)
    n_dpc = ndofs_per_cell(dh)
    grid = dh.grid
    cells = grid.cells
    n_cells = length(cells)
    nn = ndofs(dh)
    nnodes = getnnodes(grid)
    cell_dofs = Matrix{Int}(undef, n_dpc, n_cells)
    dof_counts = zeros(Int, nn)
    node_counts = zeros(Int, nnodes)
    flat_dofs = dh.cell_dofs
    dof_offsets_raw = dh.cell_dofs_offset
    for cellidx in 1:n_cells
        cell = cells[cellidx]
        offset = dof_offsets_raw[cellidx]
        for localidx in 1:n_dpc
            dof = flat_dofs[offset + localidx - 1]
            1 <= dof <= nn || throw(BoundsError(cell_dofs, (localidx, cellidx)))
            cell_dofs[localidx, cellidx] = dof
            dof_counts[dof] += 1
        end
        for nodeidx in cell.nodes
            1 <= nodeidx <= nnodes || throw(BoundsError(grid.nodes, nodeidx))
            node_counts[nodeidx] += 1
        end
    end

    dof_offsets = Vector{Int}(undef, nn + 1)
    dof_offsets[1] = 1
    for i in 1:nn
        dof_offsets[i + 1] = dof_offsets[i] + dof_counts[i]
    end
    node_offsets = Vector{Int}(undef, nnodes + 1)
    node_offsets[1] = 1
    for i in 1:nnodes
        node_offsets[i + 1] = node_offsets[i] + node_counts[i]
    end
    for i in 1:nn
        dof_counts[i] = dof_offsets[i]
    end
    for i in 1:nnodes
        node_counts[i] = node_offsets[i]
    end
    dof_values = Vector{Tuple{Int,Int}}(undef, n_dpc * n_cells)
    node_values = Vector{Tuple{Int,Int}}(undef, node_offsets[end] - 1)
    for cellidx in 1:n_cells
        for localidx in 1:n_dpc
            dof = cell_dofs[localidx, cellidx]
            pos = dof_counts[dof]
            dof_values[pos] = (cellidx, localidx)
            dof_counts[dof] = pos + 1
        end
        for (localidx, nodeidx) in enumerate(cells[cellidx].nodes)
            pos = node_counts[nodeidx]
            node_values[pos] = (cellidx, localidx)
            node_counts[nodeidx] = pos + 1
        end
    end
    return cell_dofs,
    RaggedArray(dof_offsets, dof_values),
    RaggedArray(node_offsets, node_values)
end

function Metadata(dh::DofHandler)
    cell_dofs, dof_cells, node_cells = _cell_dofs_and_incidence(dh)
    node_dofs = get_node_dofs(dh, cell_dofs)
    return Metadata(cell_dofs, dof_cells, node_cells, node_dofs)
end

"""
Returns a `ndof_per_cell` x `ncells` matrix that maps `[localdofidx, cellidx]` into nof index
"""
function get_cell_dofs_matrix(dh)
    n_dpc = ndofs_per_cell(dh)
    n_cells = getncells(dh.grid)
    cell_dofs = Matrix{Int}(undef, n_dpc, n_cells)
    if dh isa DofHandler
        offsets = dh.cell_dofs_offset
        flat_dofs = dh.cell_dofs
        for cellidx in 1:n_cells
            offset = offsets[cellidx]
            for localidx in 1:n_dpc
                cell_dofs[localidx, cellidx] = flat_dofs[offset + localidx - 1]
            end
        end
        return cell_dofs
    end
    _celldofs = zeros(Int, n_dpc)
    for cellidx in 1:n_cells
        celldofs!(_celldofs, dh, cellidx)
        cell_dofs[:, cellidx] .= _celldofs
    end
    return cell_dofs
end

"""
Inputs
======
- `dh`: DofHandler
- `cell_dofs`: matrix `ndof_per_cell` x `ncells`: cell_dofs[j,i] = j-th nodal dof of cell i

Returns
=======
- a RaggedArray that maps dof into cell and its local dof idx
    `ndof` x (Vector of Tuple{Int, Int})
        dof_cells_matrix[dofidx] = [(cellidx, cell's local dof idx), ...]
"""
function get_dof_cells_matrix(dh, cell_dofs)
    nn = ndofs(dh)
    n_local = size(cell_dofs, 1)
    n_cells = size(cell_dofs, 2)
    counts = zeros(Int, nn)
    for cellidx in axes(cell_dofs, 2)
        for localidx in axes(cell_dofs, 1)
            dofidx = cell_dofs[localidx, cellidx]
            1 <= dofidx <= nn || throw(BoundsError(cell_dofs, (localidx, cellidx)))
            counts[dofidx] += 1
        end
    end

    offsets = Vector{Int}(undef, nn + 1)
    offsets[1] = 1
    for dofidx in 1:nn
        offsets[dofidx + 1] = offsets[dofidx] + counts[dofidx]
    end
    for dofidx in 1:nn
        counts[dofidx] = offsets[dofidx]
    end
    values = Vector{Tuple{Int,Int}}(undef, n_local * n_cells)
    for cellidx in axes(cell_dofs, 2)
        for localidx in axes(cell_dofs, 1)
            dofidx = cell_dofs[localidx, cellidx]
            pos = counts[dofidx]
            values[pos] = (cellidx, localidx)
            counts[dofidx] = pos + 1
        end
    end
    return RaggedArray(offsets, values)
end

function get_node_first_cells(dh)
    node_first_cells = fill((0, 0), getnnodes(dh.grid))
    visited = falses(getnnodes(dh.grid))
    for cellidx in 1:getncells(dh.grid)
        for (local_node_idx, global_node_idx) in enumerate(dh.grid.cells[cellidx].nodes)
            if !visited[global_node_idx]
                visited[global_node_idx] = true
                node_first_cells[global_node_idx] = (cellidx, local_node_idx)
            end
        end
    end
    return node_first_cells
end

"""
Returns
=======
- A RaggedArray that maps dof index into connected cell indices
    `ndof` x (Vector of Tuple{Int, Int})
        dof_cells_matrix[nodeidx] = [(cellidx, cell's local nodal idx), ...]
"""
function get_node_cells(dh)
    grid = dh.grid
    nnodes = getnnodes(grid)
    cells = grid.cells
    ncells = length(cells)
    counts = zeros(Int, nnodes)
    for cellidx in 1:ncells
        for nodeidx in cells[cellidx].nodes
            1 <= nodeidx <= nnodes || throw(BoundsError(grid.nodes, nodeidx))
            counts[nodeidx] += 1
        end
    end
    offsets = Vector{Int}(undef, nnodes + 1)
    offsets[1] = 1
    for nodeidx in 1:nnodes
        offsets[nodeidx + 1] = offsets[nodeidx] + counts[nodeidx]
    end
    for nodeidx in 1:nnodes
        counts[nodeidx] = offsets[nodeidx]
    end
    total = offsets[end] - 1
    values = Vector{Tuple{Int,Int}}(undef, total)
    for cellidx in 1:ncells
        for (localidx, nodeidx) in enumerate(cells[cellidx].nodes)
            pos = counts[nodeidx]
            values[pos] = (cellidx, localidx)
            counts[nodeidx] = pos + 1
        end
    end
    return RaggedArray(offsets, values)
end

"""
Returns
=======
- A `ndofspernode x nnodes` Matrix that maps `[localdofidx, node_idx]` into dof indices
"""
function get_node_dofs(dh::DofHandler)
    length(dh.subdofhandlers) == 1 || throw(
        ArgumentError(
            "get_node_dofs supports a DofHandler with exactly one SubDofHandler; got $(length(dh.subdofhandlers)).",
        ),
    )
    return get_node_dofs(dh, get_cell_dofs_matrix(dh))
end

function get_node_dofs(dh::DofHandler, cell_dofs::AbstractMatrix{<:Integer})
    length(dh.subdofhandlers) == 1 || throw(
        ArgumentError(
            "get_node_dofs supports a DofHandler with exactly one SubDofHandler; got $(length(dh.subdofhandlers)).",
        ),
    )
    nnodes = getnnodes(dh.grid)
    sdh = dh.subdofhandlers[1]
    nfields = length(sdh.field_names)
    field_dims = [Ferrite.n_components(interp) for interp in sdh.field_interpolations]
    ndofspernode = sum(field_dims)
    n_dpc = Ferrite.ndofs_per_cell(sdh)
    size(cell_dofs, 1) == n_dpc || throw(
        DimensionMismatch(
            "get_node_dofs: cell_dofs has $(size(cell_dofs, 1)) rows; expected $n_dpc."
        ),
    )
    node_dofs = zeros(Int, ndofspernode, nnodes)
    visited = falses(nnodes, nfields)
    cells = dh.grid.cells
    for cellidx in axes(cell_dofs, 2)
        cell = cells[cellidx]
        local_dof = 1
        row_offset = 0
        for field_idx in 1:nfields
            interp = sdh.field_interpolations[field_idx]
            field_dim = field_dims[field_idx]
            n_basefuncs = div(Ferrite.getnbasefunctions(interp), field_dim)
            for basefunc in 1:n_basefuncs
                node = cell.nodes[basefunc]
                if !visited[node, field_idx]
                    for comp in 1:field_dim
                        node_dofs[row_offset + comp, node] = cell_dofs[
                            local_dof + (comp - 1), cellidx
                        ]
                    end
                    visited[node, field_idx] = true
                end
                local_dof += field_dim
            end
            row_offset += field_dim
        end
    end
    return node_dofs
end
