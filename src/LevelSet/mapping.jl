# Coordinate-based permutations between the OpenLSTO structured-grid ordering
# (x-fastest, then y, then z) and Ferrite's cell/node ordering.
#
# A permutation `perm` is indexed by Ferrite cell (or node) and stores the
# corresponding level-set index, so `v_level_set[perm]` reorders a level-set
# vector into Ferrite order.

function _require_rect_grid(problem::StiffnessTopOptProblem)
    rect_grid = TopOptProblems.getrectgrid(problem)
    rect_grid === nothing && throw(
        ArgumentError(
            "This level-set operation requires a problem defined on a RectilinearGrid; got $(typeof(problem)).",
        ),
    )
    return rect_grid
end

function _level_set_dim(problem::StiffnessTopOptProblem)
    return TopOptProblems.getdim(problem)
end

function _level_set_grid_axes(problem::StiffnessTopOptProblem)
    return _require_rect_grid(problem).nels
end

"""
    level_set_cell_permutation(problem::StiffnessTopOptProblem)

Return `perm` indexed by Ferrite cell such that
`values_level_set[perm]` reorders a level-set cell vector (x-fastest) into
Ferrite cell order.
"""
function level_set_cell_permutation(problem::StiffnessTopOptProblem)
    dim = _level_set_dim(problem)
    nels = _level_set_grid_axes(problem)
    sizes = _require_rect_grid(problem).sizes
    grid = problem.ch.dh.grid
    ncells = Ferrite.getncells(grid)
    perm = Vector{Int}(undef, ncells)
    seen = falses(prod(nels))
    for ci in 1:ncells
        cell = grid.cells[ci]
        cx = sum(Float64(grid.nodes[n].x[1]) for n in cell.nodes) / length(cell.nodes)
        cy = sum(Float64(grid.nodes[n].x[2]) for n in cell.nodes) / length(cell.nodes)
        ix = round(Int, cx / sizes[1] - 0.5)
        iy = round(Int, cy / sizes[2] - 0.5)
        if dim == 2
            0 <= ix < nels[1] && 0 <= iy < nels[2] || throw(
                ArgumentError(
                    "level_set_cell_permutation: Ferrite cell $ci has centroid ($cx, $cy) outside the level-set grid.",
                ),
            )
            idx = iy * nels[1] + ix + 1
        else
            cz = sum(Float64(grid.nodes[n].x[3]) for n in cell.nodes) / length(cell.nodes)
            iz = round(Int, cz / sizes[3] - 0.5)
            0 <= ix < nels[1] && 0 <= iy < nels[2] && 0 <= iz < nels[3] || throw(
                ArgumentError(
                    "level_set_cell_permutation: Ferrite cell $ci has centroid ($cx, $cy, $cz) outside the level-set grid.",
                ),
            )
            idx = ix + nels[1] * iy + nels[1] * nels[2] * iz + 1
        end
        1 <= idx <= length(seen) || throw(
            ArgumentError(
                "level_set_cell_permutation: computed level-set index $idx out of range.",
            ),
        )
        seen[idx] && throw(
            ArgumentError(
                "level_set_cell_permutation: multiple Ferrite cells map to level-set cell $idx.",
            ),
        )
        seen[idx] = true
        perm[ci] = idx
    end
    all(seen) || throw(
        ArgumentError(
            "level_set_cell_permutation: level-set cells were not matched one-to-one by the Ferrite grid.",
        ),
    )
    return perm
end

"""
    level_set_node_permutation(problem::StiffnessTopOptProblem)

Return `perm` indexed by Ferrite node such that
`values_level_set[perm]` reorders a level-set node vector (x-fastest) into
Ferrite node order.
"""
function level_set_node_permutation(problem::StiffnessTopOptProblem)
    dim = _level_set_dim(problem)
    nels = _level_set_grid_axes(problem)
    sizes = _require_rect_grid(problem).sizes
    grid = problem.ch.dh.grid
    nnodes = Ferrite.getnnodes(grid)
    n_nodes_ls = prod(nels .+ 1)
    perm = Vector{Int}(undef, nnodes)
    seen = falses(n_nodes_ls)
    for ni in 1:nnodes
        x = grid.nodes[ni].x
        ix = round(Int, Float64(x[1]) / sizes[1])
        iy = round(Int, Float64(x[2]) / sizes[2])
        if dim == 2
            0 <= ix <= nels[1] && 0 <= iy <= nels[2] || throw(
                ArgumentError(
                    "level_set_node_permutation: Ferrite node $ni at $x is outside the level-set grid.",
                ),
            )
            idx = ix + (nels[1] + 1) * iy + 1
        else
            iz = round(Int, Float64(x[3]) / sizes[3])
            0 <= ix <= nels[1] && 0 <= iy <= nels[2] && 0 <= iz <= nels[3] || throw(
                ArgumentError(
                    "level_set_node_permutation: Ferrite node $ni at $x is outside the level-set grid.",
                ),
            )
            idx = ix + (nels[1] + 1) * iy + (nels[1] + 1) * (nels[2] + 1) * iz + 1
        end
        1 <= idx <= n_nodes_ls || throw(
            ArgumentError(
                "level_set_node_permutation: computed level-set node index $idx is out of range.",
            ),
        )
        seen[idx] && throw(
            ArgumentError(
                "level_set_node_permutation: multiple Ferrite nodes map to level-set node $idx.",
            ),
        )
        seen[idx] = true
        perm[ni] = idx
    end
    all(seen) || throw(
        ArgumentError(
            "level_set_node_permutation: level-set nodes were not matched one-to-one by the Ferrite grid.",
        ),
    )
    return perm
end

"""
    to_ferrite_cells(problem, values)

Reorder a vector stored in level-set cell order (x-fastest) into Ferrite cell
order, suitable for `FEASolver` design variables and `PseudoDensities`.
"""
function to_ferrite_cells(problem::StiffnessTopOptProblem, values::AbstractVector)
    perm = level_set_cell_permutation(problem)
    length(values) == length(perm) || throw(
        DimensionMismatch(
            "to_ferrite_cells: expected $(length(perm)) cells, got $(length(values))."
        ),
    )
    return values[perm]
end

"""
    to_level_set_cells(problem, values)

Reorder a vector stored in Ferrite cell order into level-set cell order
(x-fastest).
"""
function to_level_set_cells(problem::StiffnessTopOptProblem, values::AbstractVector)
    perm = level_set_cell_permutation(problem)
    length(values) == length(perm) || throw(
        DimensionMismatch(
            "to_level_set_cells: expected $(length(perm)) cells, got $(length(values))."
        ),
    )
    out = similar(values)
    for i in eachindex(perm)
        out[perm[i]] = values[i]
    end
    return out
end
