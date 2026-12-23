function matrix_free_apply2f!(
    f::AbstractVector{T},
    elementinfo::ElementFEAInfo{dim,T},
    M,
    vars,
    problem::AbstractTopOptProblem,
    penalty,
    xmin,
    applyzero::Bool=false;
    px=nothing,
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
        M;
        px=px,
    )

    # Convective (Robin) boundaries also couple free rows to prescribed
    # temperatures; subtract those columns and restore the prescribed rows.
    if !applyzero && any(x -> !iszero(x), values)
        R = elementinfo.convectionmatrix
        if nnz(R) > 0
            size(R) == (length(f), length(f)) || throw(
                DimensionMismatch(
                    "matrix_free_apply2f!: convection matrix has size $(size(R)); expected ($(length(f)), $(length(f))).",
                ),
            )
            rows = rowvals(R)
            vals = nonzeros(R)
            for ind in eachindex(values)
                v = convert(T, values[ind])
                iszero(v) && continue
                d = prescribed_dofs[ind]
                1 <= d <= length(f) || throw(BoundsError(f, d))
                for ptr in nzrange(R, d)
                    f[rows[ptr]] -= v * vals[ptr]
                end
            end
            for ind in eachindex(values)
                d = prescribed_dofs[ind]
                f[d] = M * values[ind]
            end
        end
    end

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
    M;
    px=nothing,
) where {T}
    Base.require_one_based_indexing(f)
    length(values) == length(prescribed_dofs) || throw(
        DimensionMismatch(
            "update_f!: values has length $(length(values)) but prescribed_dofs has length $(length(prescribed_dofs)).",
        ),
    )
    length(dof_cells.offsets) == length(f) + 1 || throw(
        DimensionMismatch(
            "update_f!: dof_cells describes $(length(dof_cells.offsets) - 1) DOFs but f has length $(length(f)).",
        ),
    )
    dof_cells.offsets[1] == 1 || throw(
        ArgumentError(
            "update_f!: dof_cells.offsets must be one-based (got first offset $(dof_cells.offsets[1])).",
        ),
    )
    for d in prescribed_dofs
        1 <= d <= length(f) || throw(BoundsError(f, d))
    end
    if isempty(Kes)
        if !applyzero && any(x -> !iszero(x), values)
            throw(
                ArgumentError(
                    "update_f!: cannot apply an inhomogeneous boundary lift with no element matrices.",
                ),
            )
        end
        for ind in eachindex(values)
            d = prescribed_dofs[ind]
            f[d] = applyzero ? zero(T) : M * values[ind]
        end
        return nothing
    end
    m = size(first(Kes), 1)
    size(cell_dofs) == (m, length(Kes)) || throw(
        DimensionMismatch(
            "update_f!: cell_dofs has size $(size(cell_dofs)); expected ($m, $(length(Kes))).",
        ),
    )
    px_values = if px === nothing
        values_px = Vector{T}(undef, length(Kes))
        for i in eachindex(Kes)
            values_px[i] = convert(T, TopOptProblems._element_density(vars[i], penalty, xmin))
        end
        values_px
    else
        length(px) == length(Kes) || throw(
            DimensionMismatch(
                "update_f!: px has length $(length(px)); expected $(length(Kes))."
            ),
        )
        px
    end

    # Accumulate the inhomogeneous lift into all free rows first, then overwrite
    # prescribed rows; this matches Ferrite's `apply!` even when several
    # prescribed DOFs share a cell.
    if !applyzero && any(x -> !iszero(x), values)
        bc_values = zeros(T, length(f))
        for ind in eachindex(values)
            bc_values[prescribed_dofs[ind]] = convert(T, values[ind])
        end
        for cellidx in eachindex(Kes)
            Ke = rawmatrix(Kes[cellidx])
            size(Ke, 1) == m && size(Ke, 2) == m || throw(
                DimensionMismatch(
                    "update_f!: element $cellidx has matrix size $(size(Ke)); expected ($m, $m).",
                ),
            )
            p = convert(T, px_values[cellidx])
            for j in 1:m
                dof_j = cell_dofs[j, cellidx]
                1 <= dof_j <= length(f) || throw(BoundsError(f, dof_j))
                v = bc_values[dof_j]
                iszero(v) && continue
                for row in 1:m
                    dof_row = cell_dofs[row, cellidx]
                    1 <= dof_row <= length(f) || throw(BoundsError(f, dof_row))
                    f[dof_row] -= p * v * Ke[row, j]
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
