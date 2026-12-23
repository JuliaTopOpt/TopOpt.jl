"""
    grayness(x; lower=zero(eltype(x)), upper=one(eltype(x)))

Normalized average grayness diagnostic of a density field,
`mean(4 * t * (1 - t))` with `t = (x - lower) / (upper - lower)`. A binary
field taking only `lower` or `upper` has grayness `0`, while a uniform field
equal to the midpoint has grayness `1`. This openCFS-inspired diagnostic
accepts plain arrays and `PseudoDensities`. Throws an `ArgumentError` if
`lower` or `upper` is non-finite, if `upper <= lower`, if the input is empty,
or if any input value is non-finite.
"""
function grayness(x; lower=zero(eltype(x)), upper=one(eltype(x)))
    isfinite(lower) || throw(ArgumentError("grayness: lower must be finite, got $lower."))
    isfinite(upper) || throw(ArgumentError("grayness: upper must be finite, got $upper."))
    upper > lower || throw(
        ArgumentError(
            "grayness: upper must be greater than lower, got lower=$lower, upper=$upper.",
        ),
    )
    vals = x isa PseudoDensities ? x.x : x
    isempty(vals) &&
        throw(ArgumentError("grayness: input must contain at least one value."))
    all(isfinite, vals) ||
        throw(ArgumentError("grayness: input values must all be finite."))
    den = upper - lower
    total = zero((first(vals) - lower) / den)
    for v in vals
        t = (v - lower) / den
        total += 4 * t * (1 - t)
    end
    return total / length(vals)
end

"""
    checkerboard_measure(data::AbstractMatrix; tol=0.1)

Interior checkerboard diagnostic in the openCFS style. For each interior entry
`v` with left/right neighbors `l, r` and top/bottom neighbors `t, b`, define

```math
s = \\max(0, v - \\max(l, r), v - \\max(t, b)), \\qquad
w = \\max(0, \\min(l, r) - v, \\min(t, b) - v).
```

The entry contributes `s` when `s > tol` and `s > w`, and contributes `w` when
`w > tol` and `w >= s`; the accumulated value is divided by the number of
interior entries. Uniform fields give zero and checkerboard fields give a high
value. The input must contain only finite values, `tol` must be finite and
nonnegative, and matrices smaller than `3 × 3` are rejected because they have
no interior entries.
"""
function checkerboard_measure(data::AbstractMatrix; tol=0.1)
    tol isa Real ||
        throw(ArgumentError("checkerboard_measure: tol must be a real number, got $tol."))
    isfinite(tol) ||
        throw(ArgumentError("checkerboard_measure: tol must be finite, got $tol."))
    tol >= 0 ||
        throw(ArgumentError("checkerboard_measure: tol must be nonnegative, got $tol."))
    vals = data isa PseudoDensities ? data.x : data
    nrows, ncols = size(vals)
    nrows >= 3 && ncols >= 3 || throw(
        ArgumentError(
            "checkerboard_measure: matrix must have at least 3 rows and 3 columns to have interior entries, got size ($nrows, $ncols).",
        ),
    )
    all(isfinite, vals) ||
        throw(ArgumentError("checkerboard_measure: matrix values must all be finite."))
    rows = axes(vals, 1)
    cols = axes(vals, 2)
    total = zero(eltype(vals))
    count = 0
    for i in (first(rows) + 1):(last(rows) - 1)
        for j in (first(cols) + 1):(last(cols) - 1)
            v = vals[i, j]
            l = vals[i, j - 1]
            r = vals[i, j + 1]
            t = vals[i - 1, j]
            b = vals[i + 1, j]
            s = max(zero(v), v - max(l, r), v - max(t, b))
            w = max(zero(v), min(l, r) - v, min(t, b) - v)
            if s > tol && s > w
                total += s
            elseif w > tol && w >= s
                total += w
            end
            count += 1
        end
    end
    return total / count
end

"""
    checkerboard_measure(problem::StiffnessTopOptProblem, x; tol=0.1)

Compute [`checkerboard_measure`](@ref) for a cell density vector `x` (plain
vector or `PseudoDensities`) on a 2D `RectilinearGrid` problem. The cell values
are arranged into a matrix with one row per y-cell and one column per x-cell
(Ferrite cell order is x-fastest). Throws an `ArgumentError` when `problem` is
not associated with a 2D `RectilinearGrid` (including conforming unstructured
grids and 3D grids), and a `DimensionMismatch` when `length(x)` does not match
the number of cells.
"""
function checkerboard_measure(problem::StiffnessTopOptProblem, x; tol=0.1)
    rect_grid = TopOptProblems.getrectgrid(problem)
    rect_grid === nothing && throw(
        ArgumentError(
            "checkerboard_measure: problem must be defined on a RectilinearGrid; $(typeof(problem)) has no rectilinear grid wrapper.",
        ),
    )
    length(rect_grid.nels) == 2 || throw(
        ArgumentError(
            "checkerboard_measure: problem overload supports 2D RectilinearGrid problems, got a $(length(rect_grid.nels))D grid.",
        ),
    )
    ncells = Ferrite.getncells(TopOptProblems.getdh(problem).grid)
    vals = x isa PseudoDensities ? x.x : x
    vals isa AbstractVector || throw(
        ArgumentError(
            "checkerboard_measure: densities must be an AbstractVector or PseudoDensities, got $(typeof(x)).",
        ),
    )
    length(vals) == ncells || throw(
        DimensionMismatch(
            "checkerboard_measure: expected $ncells cell densities, got $(length(vals)).",
        ),
    )
    Base.require_one_based_indexing(vals)
    nelx, nely = rect_grid.nels
    matrix = permutedims(reshape(vals, nelx, nely))
    return checkerboard_measure(matrix; tol)
end
