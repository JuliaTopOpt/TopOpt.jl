"""
    BSplineDensityMap(problem; degree=2, spans=nothing, mask=getdomainmask(problem))

Density design representation in B-spline space (Qian 2013): the design
variables are the coefficients of a tensor-product B-spline field over the
bounding box of the problem's mesh, and the density of each cell is the
B-spline field evaluated at the cell centroid,

    ρ_e = Σ_i N_i(x_e) c_i.

The map is linear, `ρ = N c` with a constant sparse matrix `N`. The basis is the
uniform B-spline basis of degree `degree` with `spans` knot intervals along
each axis, extended by `degree` knots beyond each end of the box, so that every
knot interval inside the box is covered by `degree + 1` basis functions per
axis and there are `spans[k] + degree` coefficients along axis `k`. The basis
functions are nonnegative and sum to one inside the box, so coefficients in
`[0, 1]` give densities in `[0, 1]`, and a constant coefficient vector gives
the same constant density.

A basis function spans `degree + 1` knot intervals, so the B-spline space acts
as a built-in density filter of radius about `(degree + 1) δ / 2`, with `δ`
the knot spacing: fewer spans or a higher degree give a smoother density and a
larger minimum feature size, without a separate filter.

Keywords:

- `degree`: polynomial degree (an integer, or a tuple with one degree per
  axis), at least 0.
- `spans`: number of knot intervals per axis (an integer, applied to every
  axis, or a tuple). Defaults to the number of elements per axis of a
  `RectilinearGrid` problem; required for other grids.
- `mask`: cells with `mask[e] == false` get density zero and zero gradient.

Works in 2D and 3D. Use [`DensityRepresentation`](@ref) on the same problem for
element densities, and [`bspline_control_points`](@ref) for the locations of the
coefficients.

```julia
rep = BSplineDensityMap(problem; degree=2, spans=(48, 16))
c0 = fill(0.5, design_dimension(rep))
ρ = rep(c0)          # PseudoDensities, all 0.5
```
"""
struct BSplineDensityMap{T,TProb,TM,dim} <: AbstractDesignRepresentation
    problem::TProb
    basis::SparseMatrixCSC{T,Int}
    basis_t::SparseMatrixCSC{T,Int}
    mask::TM
    degree::NTuple{dim,Int}
    spans::NTuple{dim,Int}
    box_min::NTuple{dim,T}
    box_max::NTuple{dim,T}
end

# Uniform cardinal B-spline of degree p on [0, p + 1].
function _cardinal_bspline(p::Int, u::T) where {T<:Real}
    (u < 0 || u >= p + 1) && return zero(T)
    p == 0 && return one(T)
    return (
        u * _cardinal_bspline(p - 1, u) + (p + 1 - u) * _cardinal_bspline(p - 1, u - 1)
    ) / p
end

# Nonzero 1D basis functions at x: indices (1-based) and values. Basis i
# (1-based) starts at knot a + (i - 1 - p) δ.
function _bspline_1d(x::T, a::T, δ::T, p::Int, m::Int) where {T<:Real}
    s = (x - a) / δ                       # position in knot units, 0 ≤ s ≤ m
    k = clamp(floor(Int, s), 0, m - 1)    # knot interval containing x
    idx = Vector{Int}(undef, p + 1)
    val = Vector{T}(undef, p + 1)
    for j in 0:p
        i = k + j + 1                     # basis i covers intervals i-1-p … i-1
        idx[j + 1] = i
        # degree 0: the basis function of interval k is 1 on all of it,
        # including the right end of the box (s = m)
        val[j + 1] = p == 0 ? one(T) : _cardinal_bspline(p, s - (i - 1 - p))
    end
    return idx, val
end

_ntuple_arg(v::Integer, dim, name) = ntuple(_ -> Int(v), dim)
function _ntuple_arg(v::Tuple, dim, name)
    length(v) == dim || throw(
        ArgumentError(
            "BSplineDensityMap: $name must have $dim entries (one per axis), got $v."
        ),
    )
    return ntuple(k -> Int(v[k]), dim)
end

function BSplineDensityMap(
    problem::StiffnessTopOptProblem;
    degree=2,
    spans=nothing,
    mask=TopOptProblems.getdomainmask(problem),
)
    dim = TopOptProblems.getdim(problem)
    dim in (2, 3) || throw(
        ArgumentError(
            "BSplineDensityMap: only 2D and 3D problems are supported, got $dim."
        ),
    )
    p = _ntuple_arg(degree, dim, "degree")
    all(>=(0), p) ||
        throw(ArgumentError("BSplineDensityMap: degree must be nonnegative, got $degree."))
    if spans === nothing
        rect = TopOptProblems.getrectgrid(problem)
        rect === nothing && throw(
            ArgumentError(
                "BSplineDensityMap: spans is required for problems that are not on a RectilinearGrid.",
            ),
        )
        spans = rect.nels
    end
    m = _ntuple_arg(spans, dim, "spans")
    all(>=(1), m) ||
        throw(ArgumentError("BSplineDensityMap: spans must be positive, got $spans."))

    grid = getdh(problem).grid
    ncells = Ferrite.getncells(grid)
    T = TopOptProblems.floattype(problem)
    coords = [Ferrite.get_node_coordinate(n) for n in grid.nodes]
    lo = ntuple(k -> T(minimum(c[k] for c in coords)), dim)
    hi = ntuple(k -> T(maximum(c[k] for c in coords)), dim)
    all(k -> hi[k] > lo[k], 1:dim) ||
        throw(ArgumentError("BSplineDensityMap: the mesh has zero extent along an axis."))
    δ = ntuple(k -> (hi[k] - lo[k]) / m[k], dim)
    ncoef = ntuple(k -> m[k] + p[k], dim)
    lin = LinearIndices(ncoef)

    mask_t = if mask === nothing
        nothing
    else
        length(mask) == ncells || throw(
            DimensionMismatch(
                "BSplineDensityMap: mask has length $(length(mask)); expected $ncells.",
            ),
        )
        BitVector(mask)
    end

    I, J, V = Int[], Int[], T[]
    centroids = getcentroids(problem)
    for e in 1:ncells
        c = centroids[e]
        axes1d = ntuple(k -> _bspline_1d(T(c[k]), lo[k], δ[k], p[k], m[k]), dim)
        for jj in CartesianIndices(ntuple(k -> p[k] + 1, dim))
            w = one(T)
            for k in 1:dim
                w *= axes1d[k][2][jj[k]]
            end
            iszero(w) && continue
            push!(I, e)
            push!(J, lin[ntuple(k -> axes1d[k][1][jj[k]], dim)...])
            push!(V, w)
        end
    end
    N = sparse(I, J, V, ncells, prod(ncoef))
    return BSplineDensityMap{T,typeof(problem),typeof(mask_t),dim}(
        problem, N, sparse(transpose(N)), mask_t, p, m, lo, hi
    )
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, rep::BSplineDensityMap)
    return println(
        io,
        "TopOpt B-spline-to-density map (degree $(join(rep.degree, "×")), $(join(rep.spans, "×")) knot spans, $(design_dimension(rep)) coefficients)",
    )
end

design_dimension(rep::BSplineDensityMap) = size(rep.basis, 2)

function DensityRepresentation(rep::BSplineDensityMap)
    return DensityRepresentation(rep.problem; mask=rep.mask)
end

"""
    bspline_control_points(rep::BSplineDensityMap)

Return a `dim × n` matrix with the location of each B-spline coefficient (the
Greville abscissae, the mean of the interior knots of each basis function),
in the order of the design vector. Useful for plotting the coefficients.
"""
function bspline_control_points(rep::BSplineDensityMap{T,<:Any,<:Any,dim}) where {T,dim}
    ncoef = ntuple(k -> rep.spans[k] + rep.degree[k], dim)
    pts = Matrix{T}(undef, dim, prod(ncoef))
    for (j, ci) in enumerate(CartesianIndices(ncoef))
        for k in 1:dim
            δ = (rep.box_max[k] - rep.box_min[k]) / rep.spans[k]
            # basis i starts at knot a + (i - 1 - p) δ and spans p + 1 intervals
            pts[k, j] =
                rep.box_min[k] + (ci[k] - 1 - rep.degree[k] + (rep.degree[k] + 1) / 2) * δ
        end
    end
    return pts
end

"""
    bspline_field(rep::BSplineDensityMap, c, x)

Evaluate the B-spline field with coefficients `c` at the point `x` (a vector or
tuple of `dim` coordinates inside the bounding box of the mesh). This is the
continuous density `ρ̃(x)` whose values at the cell centroids are the element
densities.
"""
function bspline_field(rep::BSplineDensityMap{T,<:Any,<:Any,dim}, c, x) where {T,dim}
    length(c) == design_dimension(rep) || throw(
        DimensionMismatch(
            "bspline_field: expected $(design_dimension(rep)) coefficients, got $(length(c)).",
        ),
    )
    ncoef = ntuple(k -> rep.spans[k] + rep.degree[k], dim)
    lin = LinearIndices(ncoef)
    axes1d = ntuple(
        k -> _bspline_1d(
            T(x[k]),
            rep.box_min[k],
            (rep.box_max[k] - rep.box_min[k]) / rep.spans[k],
            rep.degree[k],
            rep.spans[k],
        ),
        dim,
    )
    s = zero(promote_type(T, eltype(c)))
    for jj in CartesianIndices(ntuple(k -> rep.degree[k] + 1, dim))
        w = one(T)
        for k in 1:dim
            w *= axes1d[k][2][jj[k]]
        end
        s += w * c[lin[ntuple(k -> axes1d[k][1][jj[k]], dim)...]]
    end
    return s
end

function _bspline_check(rep::BSplineDensityMap, c)
    length(c) == design_dimension(rep) || throw(
        DimensionMismatch(
            "BSplineDensityMap: expected $(design_dimension(rep)) coefficients, got $(length(c)).",
        ),
    )
    return nothing
end

function (rep::BSplineDensityMap)(c::AbstractVector)
    _bspline_check(rep, c)
    ρ = rep.basis * c
    if rep.mask !== nothing
        ρ = ρ .* rep.mask
    end
    return PseudoDensities(ρ)
end

function ChainRulesCore.rrule(rep::BSplineDensityMap, c::AbstractVector)
    out = rep(c)
    function bspline_pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), zero(c)
        Δx = hasproperty(Δ, :x) ? Δ.x : Δ
        Δx isa ChainRulesCore.AbstractZero && return NoTangent(), zero(c)
        g = rep.mask === nothing ? collect(Δx) : collect(Δx) .* rep.mask
        return NoTangent(), rep.basis_t * g
    end
    return out, bspline_pullback
end
