"""
    PerimeterFun(solver::AbstractFEASolver; eps=1e-3, normalize=true,
                 mask=TopOptProblems.getdomainmask(solver.problem))

Differentiable discrete total-variation perimeter regularization over shared
cell facets of the solver's Ferrite grid. Inspired by openCFS's perimeter-based
manufacturability regularization, implemented natively on TopOpt's Ferrite grid
and `AbstractFunction` API.

For densities `ρ` in Ferrite cell order, the unnormalized value is

```math
P(ρ) = \\sum_{f = (i, j)} w_f \\, φ(ρ_i - ρ_j),
\\qquad
φ(d) = \\sqrt{d^2 + ε^2} - ε,
```

where the sum runs once over every interior facet shared by two cells `i` and
`j`, and `w_f` is the facet measure (edge length in 2D, facet area in 3D). The
smooth absolute value satisfies `φ(0) = 0` and `φ'(d) = d / √(d² + ε²)`. With
`normalize=true` (the default), the sum is divided by the total weight of the
counted interior facets, so the value is a weighted mean jump over the active
interior facets; if no facets are counted the value is zero. With
`normalize=false` the raw weighted sum is returned. Uniform fields therefore
give zero for either setting.

When `mask` is present, a facet is counted only when both adjacent cells have
`mask[cell] == true`; facets incident to an excluded cell are omitted from both
the numerator and the normalization, and excluded cells receive zero gradient.
The facet-neighbor list and weights are constructed once in the constructor
from the vertex node tuples of cell facets, which supports linear and quadratic
2D and 3D Ferrite meshes. `eps` must be finite and positive.

Call as `perim(PseudoDensities(x))`. A plain vector input is accepted with a
warning and treated as filtered, unpenalized, uninterpolated pseudo-densities,
matching the other TopOpt functions.
"""
struct PerimeterFun{T,TM} <: AbstractFunction{T}
    ncells::Int
    pair_i::Vector{Int}
    pair_j::Vector{Int}
    weights::Vector{T}
    eps::T
    normalize::Bool
    mask::TM
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::PerimeterFun)
    return println(io, "TopOpt perimeter regularization function")
end
Nonconvex.NonconvexCore.getdim(::PerimeterFun) = 1

function _facet_measure(fv, cell_coords, facet_idx, cell_idx)
    reinit!(fv, cell_coords, facet_idx)
    measure = zero(Float64)
    for q in 1:getnquadpoints(fv)
        measure += getdetJdV(fv, q)
    end
    isfinite(measure) && measure > 0 || throw(
        ArgumentError(
            "PerimeterFun: facet $facet_idx of cell $cell_idx has nonpositive or non-finite measure $measure.",
        ),
    )
    return measure
end

function _build_perimeter_graph(grid, mask_t, ::Type{T}) where {T}
    ncells = Ferrite.getncells(grid)
    pair_i = Int[]
    pair_j = Int[]
    weights = T[]
    # Maps each facet vertex-node key to (cell_idx, facet_idx); a marker
    # (0, 0) records a facet already paired with two cells.
    facet_cells = Dict{Tuple{Vararg{Int}},Tuple{Int,Int}}()
    facetvalues_cache = Dict{DataType,Any}()
    for cell_idx in 1:ncells
        cell = getcells(grid, cell_idx)
        cell_facets = Ferrite.facets(cell)
        fv = get!(facetvalues_cache, typeof(cell)) do
            ip = Ferrite.geometric_interpolation(cell)
            refshape = Ferrite.getrefshape(ip)
            return FacetValues(Float64, FacetQuadratureRule{refshape}(2), ip, ip)
        end
        for (facet_idx, nodes) in enumerate(cell_facets)
            key = Tuple(sort!(collect(nodes)))
            partner = get(facet_cells, key, nothing)
            if partner === nothing
                facet_cells[key] = (cell_idx, facet_idx)
                continue
            end
            partner_cell, = partner
            partner_cell == 0 && throw(
                ArgumentError(
                    "PerimeterFun: facet with nodes $key is shared by more than two cells; only conforming meshes with at most two cells per facet are supported.",
                ),
            )
            facet_cells[key] = (0, 0)
            if mask_t === nothing || (mask_t[partner_cell] && mask_t[cell_idx])
                coords = getcoordinates(grid, cell_idx)
                measure = _facet_measure(fv, coords, facet_idx, cell_idx)
                push!(pair_i, partner_cell)
                push!(pair_j, cell_idx)
                push!(weights, convert(T, measure))
            end
        end
    end
    return pair_i, pair_j, weights
end

function PerimeterFun(
    solver::AbstractFEASolver;
    eps=1e-3,
    normalize=true,
    mask=TopOptProblems.getdomainmask(solver.problem),
)
    eps isa Real ||
        throw(ArgumentError("PerimeterFun: eps must be a real number, got $eps."))
    isfinite(eps) || throw(ArgumentError("PerimeterFun: eps must be finite, got $eps."))
    eps > 0 || throw(ArgumentError("PerimeterFun: eps must be positive, got $eps."))
    normalize isa Bool ||
        throw(ArgumentError("PerimeterFun: normalize must be a Bool, got $normalize."))
    problem = solver.problem
    problem isa Union{StiffnessTopOptProblem,HeatTransferTopOptProblem} || throw(
        ArgumentError(
            "PerimeterFun: expected a continuum problem on a Ferrite grid, got $(typeof(problem)).",
        ),
    )
    grid = TopOptProblems.getdh(problem).grid
    ncells = Ferrite.getncells(grid)
    mask_t = if mask === nothing
        nothing
    else
        length(mask) == ncells || throw(
            DimensionMismatch(
                "PerimeterFun: mask has length $(length(mask)); expected $ncells."
            ),
        )
        BitVector(mask)
    end
    T = promote_type(eltype(solver.vars), typeof(float(eps)))
    pair_i, pair_j, weights = _build_perimeter_graph(grid, mask_t, T)
    if normalize
        total_weight = sum(weights; init=zero(T))
        if total_weight > zero(T)
            inv_total = inv(total_weight)
            weights .*= inv_total
        end
    end
    return PerimeterFun(ncells, pair_i, pair_j, weights, convert(T, eps), normalize, mask_t)
end

function (f::PerimeterFun)(x::AbstractVector)
    @warn "A vector input was passed in to the perimeter function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return f(PseudoDensities(x))
end

function (f::PerimeterFun)(x::PseudoDensities)
    vals = x.x
    Base.require_one_based_indexing(vals)
    length(vals) == f.ncells || throw(
        DimensionMismatch(
            "PerimeterFun: expected $(f.ncells) cell densities, got $(length(vals))."
        ),
    )
    eps = f.eps
    eps2 = eps * eps
    total = zero(promote_type(eltype(vals), eltype(f.weights), typeof(eps)))
    for k in eachindex(f.pair_i, f.pair_j, f.weights)
        d = vals[f.pair_i[k]] - vals[f.pair_j[k]]
        total += f.weights[k] * (sqrt(d * d + eps2) - eps)
    end
    return total
end

function ChainRulesCore.rrule(f::PerimeterFun, x::PseudoDensities)
    y = f(x)
    vals = x.x
    eps = f.eps
    eps2 = eps * eps
    function pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        Tout = promote_type(eltype(vals), eltype(f.weights), typeof(eps), typeof(Δ))
        grad = zeros(Tout, f.ncells)
        for k in eachindex(f.pair_i, f.pair_j, f.weights)
            i = f.pair_i[k]
            j = f.pair_j[k]
            d = vals[i] - vals[j]
            g = Δ * f.weights[k] * d / sqrt(d * d + eps2)
            grad[i] += g
            grad[j] -= g
        end
        return (NoTangent(), Tangent{typeof(x)}(; x=grad))
    end
    return y, pullback
end
