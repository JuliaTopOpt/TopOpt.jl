function matrix_free_apply2f!(
    f::AbstractVector{T},
    elementinfo::ElementFEAInfo{dim,T},
    M,
    vars,
    problem::AbstractTopOptProblem,
    penalty,
    xmin,
    applyzero::Bool=false,
) where {dim,T}
    @unpack Kes, metadata = elementinfo
    @unpack dof_cells, cell_dofs = metadata
    @unpack ch = problem
    # Ferrite 1.x renamed the prescribed-BC-value field from `values` to
    # `inhomogeneities` (one entry per prescribed dof).
    @unpack prescribed_dofs = ch
    values = ch.inhomogeneities

    update_f!(
        f,
        values,
        prescribed_dofs,
        applyzero,
        dof_cells,
        cell_dofs,
        Kes,
        xmin,
        penalty,
        vars,
        M,
    )

    return nothing
end

function update_f!(
    f::AbstractVector{T},
    values,
    prescribed_dofs,
    applyzero,
    dof_cells,
    cell_dofs,
    Kes,
    xmin,
    penalty,
    vars,
    M,
) where {T}
    length(values) == length(prescribed_dofs) || throw(
        DimensionMismatch(
            "update_f!: values has length $(length(values)) but prescribed_dofs has length $(length(prescribed_dofs)).",
        ),
    )
    # `values` is indexed per prescribed DOF while `Kes` is indexed per cell;
    # all cells share the same number of local DOFs, so the local size comes
    # from the first cell's matrix.
    m = size(first(Kes), 1)
    # Accumulate the inhomogeneous lift into all rows first, then overwrite the
    # prescribed rows; this matches Ferrite's `apply!` even when several
    # prescribed DOFs share a cell.
    if !applyzero
        for ind in eachindex(values)
            d = prescribed_dofs[ind]
            v = values[ind]
            v == 0 && continue
            r = dof_cells.offsets[d]:(dof_cells.offsets[d + 1] - 1)
            for idx in r
                (i, j) = dof_cells.values[idx]
                if PENALTY_BEFORE_INTERPOLATION
                    px = density(penalty(vars[i]), xmin)
                else
                    px = penalty(density(vars[i], xmin))
                end
                Ke = rawmatrix(Kes[i])
                for row in 1:m
                    f[cell_dofs[row, i]] -= px * v * Ke[row, j]
                end
            end
        end
    end
    for ind in eachindex(values)
        d = prescribed_dofs[ind]
        v = values[ind]
        f[d] = applyzero ? zero(T) : M * v
    end
    return nothing
end
