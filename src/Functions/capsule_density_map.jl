"""
    CapsuleDensityMap(problem::StiffnessTopOptProblem;
        nfeatures::Integer, interface_width::Real, alpha::Bool=false,
        boundary::Symbol=:quintic, combine::Symbol=:max, p::Real=4,
        alpha_power::Real=1, mask=getdomainmask(problem))

Differentiable map from capsule ("pill") feature parameters to element densities
(feature mapping), the capsule counterpart of `SignedDistanceDensityMap` and
[`MorphableComponentDensityMap`](@ref). The spatial dimension (2D or 3D) is
taken from `problem`.

Each feature is a straight capsule described by two endpoints `P`, `Q` and a
radius `r`; when `alpha=true`, an additional existence variable `a` multiplies
the feature density. The design vector stores one contiguous block per feature
with layout `[P..., Q..., r]` or `[P..., Q..., r, a]`, where each point has
`dim` coordinates. The map evaluates the capsule signed distance at every cell
centroid, applies a smooth boundary transition of half-width `interface_width`
(`boundary=:linear` or `boundary=:quintic`), multiplies by `a^alpha_power`, and
combines overlapping features with `combine=:max` or `combine=:pnorm` using
exponent `p`. Densities are clamped to `[0, 1]` after `p`-norm combination.
Excluded cells from `mask` are held at zero density with zero gradient.

This capsule feature-mapping formulation is inspired by openCFS's
`FeatureMappingDesign`, reimplemented for TopOpt's differentiable
`AbstractDesignRepresentation` interface.

Use [`feature_variable_bounds`](@ref) to obtain optimizer bounds and
[`design_dimension`](@ref) for the number of design variables.

Example:

```julia
rep = CapsuleDensityMap(problem; nfeatures=2, interface_width=0.5, alpha=true)
lower, upper = feature_variable_bounds(rep)
x = 0.5 .* (lower .+ upper)
rho = rep(x)
```
"""
struct CapsuleDensityMap{T,TProb,TM} <: AbstractDesignRepresentation
    problem::TProb
    centroids::Matrix{T}
    mask::TM
    nfeatures::Int
    alpha::Bool
    interface_width::T
    boundary::Symbol
    combine::Symbol
    p::T
    alpha_power::T
    box_min::Vector{T}
    box_max::Vector{T}
end

@inline function _capsule_variables_per_feature(rep::CapsuleDensityMap)
    return 2 * size(rep.centroids, 1) + 1 + (rep.alpha ? 1 : 0)
end

function CapsuleDensityMap(
    problem::StiffnessTopOptProblem;
    nfeatures::Integer,
    interface_width::Real,
    alpha::Bool=false,
    boundary::Symbol=:quintic,
    combine::Symbol=:max,
    p::Real=4,
    alpha_power::Real=1,
    mask=getdomainmask(problem),
)
    nfeatures >= 1 || throw(
        ArgumentError(
            "CapsuleDensityMap: nfeatures must be a positive integer, got $nfeatures."
        ),
    )
    isfinite(interface_width) && interface_width > 0 || throw(
        ArgumentError(
            "CapsuleDensityMap: interface_width must be finite and positive, got $interface_width.",
        ),
    )
    boundary in (:linear, :quintic) || throw(
        ArgumentError(
            "CapsuleDensityMap: boundary must be :linear or :quintic, got :$boundary."
        ),
    )
    combine in (:max, :pnorm) || throw(
        ArgumentError("CapsuleDensityMap: combine must be :max or :pnorm, got :$combine."),
    )
    isfinite(p) && p > 0 ||
        throw(ArgumentError("CapsuleDensityMap: p must be finite and positive, got $p."))
    isfinite(alpha_power) && alpha_power >= 1 || throw(
        ArgumentError(
            "CapsuleDensityMap: alpha_power must be finite and at least 1, got $alpha_power.",
        ),
    )

    grid = getdh(problem).grid
    ncells = Ferrite.getncells(grid)
    ncells >= 1 || throw(ArgumentError("CapsuleDensityMap: problem has no cells."))
    dim = TopOptProblems.getdim(problem)

    mask_t = if mask === nothing
        nothing
    else
        length(mask) == ncells || throw(
            DimensionMismatch(
                "CapsuleDensityMap: mask has length $(length(mask)); expected $ncells.",
            ),
        )
        BitVector(mask)
    end

    raw_centroids = getcentroids(problem)
    length(raw_centroids) == ncells || throw(
        DimensionMismatch(
            "CapsuleDensityMap: expected $ncells cell centroids, got $(length(raw_centroids)).",
        ),
    )
    T = float(
        promote_type(
            TopOptProblems.floattype(problem),
            typeof(float(interface_width)),
            typeof(float(p)),
            typeof(float(alpha_power)),
        ),
    )
    centroids = Matrix{T}(undef, dim, ncells)
    for j in 1:ncells
        centroid = raw_centroids[j]
        length(centroid) == dim || throw(
            DimensionMismatch(
                "CapsuleDensityMap: centroid $j has length $(length(centroid)); expected $dim.",
            ),
        )
        for d in 1:dim
            centroids[d, j] = convert(T, centroid[d])
        end
    end

    box_min = fill(T(Inf), dim)
    box_max = fill(T(-Inf), dim)
    for node in grid.nodes
        for d in 1:dim
            coordinate = convert(T, node.x[d])
            box_min[d] = min(box_min[d], coordinate)
            box_max[d] = max(box_max[d], coordinate)
        end
    end
    all(isfinite, box_min) && all(isfinite, box_max) || throw(
        ArgumentError("CapsuleDensityMap: grid has non-finite bounding-box coordinates."),
    )

    return CapsuleDensityMap{T,typeof(problem),typeof(mask_t)}(
        problem,
        centroids,
        mask_t,
        Int(nfeatures),
        alpha,
        convert(T, interface_width),
        boundary,
        combine,
        convert(T, p),
        convert(T, alpha_power),
        box_min,
        box_max,
    )
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::CapsuleDensityMap)
    return println(io, "TopOpt capsule-to-density map")
end

function DensityRepresentation(rep::CapsuleDensityMap)
    return DensityRepresentation(rep.problem; mask=rep.mask)
end

function design_dimension(rep::CapsuleDensityMap)
    return rep.nfeatures * _capsule_variables_per_feature(rep)
end

"""
    feature_variable_bounds(rep::CapsuleDensityMap;
        endpoint_bounds=(rep.box_min, rep.box_max),
        radius_bounds=(zero(T), norm(rep.box_max .- rep.box_min)),
        alpha_bounds=(zero(T), one(T))) -> (lower, upper)

Return per-variable lower and upper bounds in the layout of
[`CapsuleDensityMap`](@ref). All endpoints share `endpoint_bounds`; radii share
`radius_bounds`; and the optional `alpha` variables share `alpha_bounds`. Each
bound is a `(lower, upper)` tuple with scalar bounds for radius and alpha and
coordinate vectors for endpoints. Bounds must be finite and ordered
(`lower <= upper`); radii must be nonnegative.

Pass these vectors to an optimizer and edit individual entries to fix or
restrict variables.
"""
function feature_variable_bounds(
    rep::CapsuleDensityMap;
    endpoint_bounds=(rep.box_min, rep.box_max),
    radius_bounds=nothing,
    alpha_bounds=(zero(eltype(rep.centroids)), one(eltype(rep.centroids))),
)
    dim = size(rep.centroids, 1)
    T = promote_type(eltype(rep.centroids), eltype(rep.box_min), eltype(rep.box_max))

    endpoint_lower, endpoint_upper = endpoint_bounds
    endpoint_lower = collect(T, endpoint_lower)
    endpoint_upper = collect(T, endpoint_upper)
    length(endpoint_lower) == dim || throw(
        DimensionMismatch(
            "feature_variable_bounds: endpoint lower bound has length $(length(endpoint_lower)); expected $dim.",
        ),
    )
    length(endpoint_upper) == dim || throw(
        DimensionMismatch(
            "feature_variable_bounds: endpoint upper bound has length $(length(endpoint_upper)); expected $dim.",
        ),
    )
    all(isfinite, endpoint_lower) && all(isfinite, endpoint_upper) ||
        throw(ArgumentError("feature_variable_bounds: endpoint bounds must be finite."))
    for d in 1:dim
        endpoint_lower[d] <= endpoint_upper[d] || throw(
            ArgumentError(
                "feature_variable_bounds: endpoint lower bound exceeds upper bound in coordinate $d: $(endpoint_lower[d]) > $(endpoint_upper[d]).",
            ),
        )
    end

    if radius_bounds === nothing
        diagonal = norm(rep.box_max .- rep.box_min)
        diagonal > zero(T) || throw(
            ArgumentError(
                "feature_variable_bounds: default radius upper bound requires a positive domain diagonal.",
            ),
        )
        radius_lower, radius_upper = zero(T), diagonal
    else
        radius_lower, radius_upper = radius_bounds
        radius_lower = convert(T, radius_lower)
        radius_upper = convert(T, radius_upper)
    end
    isfinite(radius_lower) && isfinite(radius_upper) ||
        throw(ArgumentError("feature_variable_bounds: radius bounds must be finite."))
    radius_lower >= zero(T) || throw(
        ArgumentError(
            "feature_variable_bounds: radius lower bound must be nonnegative, got $radius_lower.",
        ),
    )
    radius_lower <= radius_upper || throw(
        ArgumentError(
            "feature_variable_bounds: radius lower bound $radius_lower exceeds upper bound $radius_upper.",
        ),
    )

    alpha_lower, alpha_upper = alpha_bounds
    alpha_lower = convert(T, alpha_lower)
    alpha_upper = convert(T, alpha_upper)
    isfinite(alpha_lower) && isfinite(alpha_upper) ||
        throw(ArgumentError("feature_variable_bounds: alpha bounds must be finite."))
    alpha_lower <= alpha_upper || throw(
        ArgumentError(
            "feature_variable_bounds: alpha lower bound $alpha_lower exceeds upper bound $alpha_upper.",
        ),
    )

    vpf = _capsule_variables_per_feature(rep)
    n = rep.nfeatures * vpf
    lower = Vector{T}(undef, n)
    upper = Vector{T}(undef, n)
    for feature in 1:(rep.nfeatures)
        base = (feature - 1) * vpf
        for d in 1:dim
            lower[base + d] = endpoint_lower[d]
            upper[base + d] = endpoint_upper[d]
            lower[base + dim + d] = endpoint_lower[d]
            upper[base + dim + d] = endpoint_upper[d]
        end
        lower[base + 2 * dim + 1] = radius_lower
        upper[base + 2 * dim + 1] = radius_upper
        if rep.alpha
            lower[base + 2 * dim + 2] = alpha_lower
            upper[base + 2 * dim + 2] = alpha_upper
        end
    end
    return lower, upper
end

"""
Evaluate one capsule feature and optionally fill its gradient with respect to
the feature's variables in `g`. `base` is the zero-based offset of the feature
block in `x`; `centroids[:, j]` is the cell centroid.
"""
function _capsule_value_grad!(
    g::Union{Nothing,AbstractVector},
    centroids::AbstractMatrix,
    j::Integer,
    x::AbstractVector,
    base::Integer,
    dim::Integer,
    interface_width,
    boundary::Symbol,
    has_alpha::Bool,
    alpha_power,
)
    T = promote_type(
        eltype(x), eltype(centroids), typeof(interface_width), typeof(alpha_power)
    )
    if g !== nothing
        fill!(g, zero(T))
    end

    v2 = zero(T)
    dotwv = zero(T)
    for k in 1:dim
        pk = x[base + k]
        qk = x[base + dim + k]
        vk = qk - pk
        wk = centroids[k, j] - pk
        v2 += vk * vk
        dotwv += wk * vk
    end
    tseg = v2 > zero(T) ? clamp(dotwv / v2, zero(T), one(T)) : zero(T)

    d2 = zero(T)
    for k in 1:dim
        pk = x[base + k]
        qk = x[base + dim + k]
        vk = qk - pk
        closest = pk + tseg * vk
        diff = centroids[k, j] - closest
        d2 += diff * diff
    end
    d = sqrt(d2)
    radius = x[base + 2 * dim + 1]
    signed_distance = radius - d
    t = clamp((signed_distance + interface_width) / (2 * interface_width), zero(T), one(T))

    if t <= zero(T)
        shape = zero(T)
        dshape_dt = zero(T)
    elseif t >= one(T)
        shape = one(T)
        dshape_dt = zero(T)
    else
        if boundary === :linear
            shape = t
            dshape_dt = one(T)
        else
            t2 = t * t
            shape = t2 * t * (10 - 15 * t + 6 * t2)
            one_minus_t = one(T) - t
            dshape_dt = 30 * t2 * one_minus_t * one_minus_t
        end
    end

    alpha_value = has_alpha ? x[base + 2 * dim + 2] : one(T)
    alpha_factor = has_alpha ? alpha_value^alpha_power : one(T)
    value = alpha_factor * shape

    if g !== nothing
        if zero(T) < t < one(T)
            dshape_dd = dshape_dt * (-inv(2 * interface_width))
            dshape_dr = dshape_dt * inv(2 * interface_width)
            if d > zero(T)
                inv_d = inv(d)
                for k in 1:dim
                    pk = x[base + k]
                    qk = x[base + dim + k]
                    vk = qk - pk
                    closest = pk + tseg * vk
                    diff = centroids[k, j] - closest
                    coefficient = -diff * inv_d
                    g[k] = alpha_factor * dshape_dd * coefficient * (one(T) - tseg)
                    g[dim + k] = alpha_factor * dshape_dd * coefficient * tseg
                end
            end
            g[2 * dim + 1] = alpha_factor * dshape_dr
        end
        if has_alpha
            dalpha = if alpha_power == one(T)
                shape
            else
                alpha_power * alpha_value^(alpha_power - one(T)) * shape
            end
            g[2 * dim + 2] = dalpha
        end
    end
    return value
end

function (rep::CapsuleDensityMap)(x::AbstractVector)
    Base.require_one_based_indexing(x)
    n = design_dimension(rep)
    length(x) == n || throw(
        DimensionMismatch(
            "CapsuleDensityMap: expected $n design variables, got $(length(x))."
        ),
    )
    dim = size(rep.centroids, 1)
    ncells = size(rep.centroids, 2)
    vpf = _capsule_variables_per_feature(rep)
    Tout = promote_type(
        eltype(x),
        eltype(rep.centroids),
        typeof(rep.interface_width),
        typeof(rep.p),
        typeof(rep.alpha_power),
    )
    out = Vector{Tout}(undef, ncells)
    values = Vector{Tout}(undef, rep.nfeatures)

    for j in 1:ncells
        if rep.mask !== nothing && !rep.mask[j]
            out[j] = zero(Tout)
            continue
        end
        for feature in 1:(rep.nfeatures)
            base = (feature - 1) * vpf
            values[feature] = _capsule_value_grad!(
                nothing,
                rep.centroids,
                j,
                x,
                base,
                dim,
                rep.interface_width,
                rep.boundary,
                rep.alpha,
                rep.alpha_power,
            )
        end
        if rep.combine === :max
            combined = maximum(values)
        else
            p = convert(Tout, rep.p)
            if p == one(Tout)
                combined = sum(values)
            else
                total = zero(Tout)
                for value in values
                    total += value^p
                end
                combined = iszero(total) ? zero(Tout) : total^(inv(p))
            end
            combined = min(combined, one(Tout))
        end
        out[j] = combined
    end
    return PseudoDensities(out)
end

function ChainRulesCore.rrule(rep::CapsuleDensityMap, x::AbstractVector)
    Base.require_one_based_indexing(x)
    y = rep(x)
    n = length(x)
    dim = size(rep.centroids, 1)
    ncells = size(rep.centroids, 2)
    vpf = _capsule_variables_per_feature(rep)

    function pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), zero(x)
        Δy = hasproperty(Δ, :x) ? Δ.x : Δ
        length(Δy) == ncells || throw(
            DimensionMismatch(
                "CapsuleDensityMap rrule: expected $ncells density cotangents, got $(length(Δy)).",
            ),
        )
        Tout = promote_type(
            eltype(x),
            eltype(Δy),
            eltype(rep.centroids),
            typeof(rep.interface_width),
            typeof(rep.p),
            typeof(rep.alpha_power),
        )
        grad = zeros(Tout, n)
        values = Vector{Tout}(undef, rep.nfeatures)
        gfeat = Vector{Tout}(undef, vpf)

        for j in 1:ncells
            Δj = Δy[j]
            iszero(Δj) && continue
            if rep.mask !== nothing && !rep.mask[j]
                continue
            end
            for feature in 1:(rep.nfeatures)
                base = (feature - 1) * vpf
                values[feature] = _capsule_value_grad!(
                    nothing,
                    rep.centroids,
                    j,
                    x,
                    base,
                    dim,
                    rep.interface_width,
                    rep.boundary,
                    rep.alpha,
                    rep.alpha_power,
                )
            end

            if rep.combine === :max
                best = 1
                for feature in 2:(rep.nfeatures)
                    if values[feature] > values[best]
                        best = feature
                    end
                end
                base = (best - 1) * vpf
                _capsule_value_grad!(
                    gfeat,
                    rep.centroids,
                    j,
                    x,
                    base,
                    dim,
                    rep.interface_width,
                    rep.boundary,
                    rep.alpha,
                    rep.alpha_power,
                )
                for k in 1:vpf
                    grad[base + k] += Δj * gfeat[k]
                end
            else
                p = convert(Tout, rep.p)
                total = zero(Tout)
                for value in values
                    total += p == one(Tout) ? value : value^p
                end
                combined = if p == one(Tout)
                    total
                else
                    iszero(total) ? zero(Tout) : total^(inv(p))
                end
                if combined > one(Tout)
                    continue
                end
                if p == one(Tout)
                    for feature in 1:(rep.nfeatures)
                        base = (feature - 1) * vpf
                        _capsule_value_grad!(
                            gfeat,
                            rep.centroids,
                            j,
                            x,
                            base,
                            dim,
                            rep.interface_width,
                            rep.boundary,
                            rep.alpha,
                            rep.alpha_power,
                        )
                        for k in 1:vpf
                            grad[base + k] += Δj * gfeat[k]
                        end
                    end
                elseif combined > zero(Tout)
                    prefactor = combined / total
                    for feature in 1:(rep.nfeatures)
                        value = values[feature]
                        iszero(value) && continue
                        coefficient = Δj * prefactor * value^(p - one(Tout))
                        base = (feature - 1) * vpf
                        _capsule_value_grad!(
                            gfeat,
                            rep.centroids,
                            j,
                            x,
                            base,
                            dim,
                            rep.interface_width,
                            rep.boundary,
                            rep.alpha,
                            rep.alpha_power,
                        )
                        for k in 1:vpf
                            grad[base + k] += coefficient * gfeat[k]
                        end
                    end
                end
            end
        end
        return NoTangent(), grad
    end
    return y, pullback
end
