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

function Metadata(dh::DofHandler)
    cell_dofs = get_cell_dofs_matrix(dh)
    dof_cells = get_dof_cells_matrix(dh, cell_dofs)
    #node_first_cells = get_node_first_cells(dh)
    node_cells = get_node_cells(dh)
    node_dofs = get_node_dofs(dh)

    return meta = Metadata(cell_dofs, dof_cells, node_cells, node_dofs)
end

"""
Returns a `ndof_per_cell` x `ncells` matrix that maps `[localdofidx, cellidx]` into nof index
"""
function get_cell_dofs_matrix(dh)
    n_dpc = ndofs_per_cell(dh)
    n_cells = getncells(dh.grid)
    cell_dofs = zeros(Int, n_dpc, n_cells)
    _celldofs = zeros(Int, n_dpc)
    for i in 1:n_cells
        celldofs!(_celldofs, dh, i)
        cell_dofs[:, i] .= _celldofs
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
    dof_cells_vecofvecs = [Vector{Tuple{Int,Int}}() for i in 1:ndofs(dh)]
    l = 0
    for cellidx in axes(cell_dofs, 2)
        for localidx in axes(cell_dofs, 1)
            dofidx = cell_dofs[localidx, cellidx]
            push!(dof_cells_vecofvecs[dofidx], (cellidx, localidx))
            l += 1
        end
    end

    return RaggedArray(dof_cells_vecofvecs)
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
    node_cells_vecofvecs = [Vector{Tuple{Int,Int}}() for i in 1:getnnodes(dh.grid)]
    l = 0
    for (cellidx, cell) in enumerate(CellIterator(dh))
        for (localidx, nodeidx) in enumerate(cell.nodes)
            push!(node_cells_vecofvecs[nodeidx], (cellidx, localidx))
            l += 1
        end
    end
    return RaggedArray(node_cells_vecofvecs)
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
    nnodes = getnnodes(dh.grid)
    sdh = dh.subdofhandlers[1]
    nfields = length(sdh.field_names)
    field_dims = [Ferrite.n_components(interp) for interp in sdh.field_interpolations]
    ndofspernode = sum(field_dims)
    n_dpc = Ferrite.ndofs_per_cell(sdh)
    _celldofs = zeros(Int, n_dpc)
    node_dofs = zeros(Int, ndofspernode, nnodes)
    visited = falses(nnodes, nfields)
    for (cellidx, cell) in enumerate(dh.grid.cells)
        celldofs!(_celldofs, dh, cellidx)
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
                        node_dofs[row_offset + comp, node] = _celldofs[local_dof + (comp - 1)]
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
