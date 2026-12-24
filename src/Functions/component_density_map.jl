"""
    MorphableComponentDensityMap(problem::StiffnessTopOptProblem; ncomponents::Integer,
        p::Real=6, lambda::Real=100, interface_width::Real=0.2,
        void_density::Real=1e-3, void::Bool=false, mask=getdomainmask(problem))

Moving morphable components (MMC) design representation for 2D and 3D
problems [Guo, Zhang and Zhong 2014; Zhang et al. 2016; Du et al. 2022].

In 2D each component is a super-ellipse-like bar with center `(x0, y0)`,
half-length `L`, half-widths `t1` and `t2` at its two ends (the half-width
varies linearly along the bar) and inclination `θ`; the design vector stores
one block `[x0, y0, L, t1, t2, θ]` per component. In local coordinates
`x' = cosθ (x - x0) + sinθ (y - y0)`, `y' = -sinθ (x - x0) + cosθ (y - y0)`,
the half-width at `x'` is `l(x') = (t1 + t2)/2 + (t2 - t1) x' / (2L)` and the
topology description function (TDF) of the component is

    φᵢ = 1 - ((x'/L)^p + (y'/l)^p)^(1/p).

In 3D each component is a super-ellipsoid ("rounded cuboid") with center
`(x0, y0, z0)`, half-dimensions `L1, L2, L3` and rotation angles `α, β, γ`; the
block is `[x0, y0, z0, L1, L2, L3, α, β, γ]`, the local coordinates are
`(x', y', z') = R(α, β, γ) (x - x0)` with the rotation matrix of the MMC3d code
(Du et al. 2022, Eq. 3) and

    φᵢ = 1 - ((x'/L1)^p + (y'/L2)^p + (z'/L3)^p)^(1/p).

The TDF is positive inside the component, zero on its boundary and negative
outside. The
TDFs are combined at the mesh nodes by the Kreisselmeier-Steinhauser function
`φ = log(Σᵢ exp(λ φᵢ)) / λ` (`lambda = Inf` takes the plain maximum), mapped
through the smoothed Heaviside function `H(φ)` with transition half-width
`interface_width` (in TDF units: the TDF is dimensionless, 1 at the component
centre) and lower value `void_density`, and averaged over the nodes of each
cell (the ersatz material model). The spatial dimension is taken from
`problem`, as for `SignedDistanceDensityMap` and [`CapsuleDensityMap`](@ref). With `void = true` the components are holes
(moving morphable voids): the structure is the complement of their union,
`φ = -KS(φ₁, ..., φₙ)`.

Excluded cells from `mask` are held at zero density with zero gradient. Use
[`feature_variable_bounds`](@ref) for optimizer bounds and
[`design_dimension`](@ref) for the number of variables.

Example:

```julia
rep = MorphableComponentDensityMap(problem; ncomponents=16)
x0 = initial_components(rep; grid=(4, 2), half_length=0.4, half_width=0.05, angle=asin(0.7))
lower, upper = feature_variable_bounds(rep)
rho = rep(x0)  # PseudoDensities, one per cell
```
"""
struct MorphableComponentDensityMap{T,TProb,TM} <: AbstractDesignRepresentation
    problem::TProb
    dim::Int
    nodes::Matrix{T}
    cellnodes::Vector{Vector{Int}}
    mask::TM
    ncomponents::Int
    p::T
    lambda::T
    interface_width::T
    void_density::T
    void::Bool
    box_min::Vector{T}
    box_max::Vector{T}
    hmin::T
end

_mmc_nvars(dim::Integer) = dim == 2 ? 6 : 9
_mmc_nvars(rep::MorphableComponentDensityMap) = _mmc_nvars(rep.dim)

function MorphableComponentDensityMap(
    problem::StiffnessTopOptProblem;
    ncomponents::Integer,
    p::Real=6,
    lambda::Real=100,
    interface_width::Real=0.2,
    void_density::Real=1e-3,
    void::Bool=false,
    mask=getdomainmask(problem),
)
    ncomponents >= 1 || throw(
        ArgumentError(
            "MorphableComponentDensityMap: ncomponents must be a positive integer, got $ncomponents.",
        ),
    )
    isfinite(p) && p >= 2 || throw(
        ArgumentError(
            "MorphableComponentDensityMap: p must be finite and at least 2, got $p."
        ),
    )
    lambda > 0 || throw(
        ArgumentError(
            "MorphableComponentDensityMap: lambda must be positive (or Inf), got $lambda.",
        ),
    )
    isfinite(interface_width) && interface_width > 0 || throw(
        ArgumentError(
            "MorphableComponentDensityMap: interface_width must be finite and positive, got $interface_width.",
        ),
    )
    isfinite(void_density) && 0 <= void_density < 1 || throw(
        ArgumentError(
            "MorphableComponentDensityMap: void_density must be in [0, 1), got $void_density.",
        ),
    )

    grid = getdh(problem).grid
    dim = TopOptProblems.getdim(problem)
    dim in (2, 3) || throw(
        ArgumentError(
            "MorphableComponentDensityMap: only 2D and 3D problems are supported, got dim = $dim.",
        ),
    )
    ncells = Ferrite.getncells(grid)
    ncells >= 1 ||
        throw(ArgumentError("MorphableComponentDensityMap: problem has no cells."))
    mask_t = if mask === nothing
        nothing
    else
        length(mask) == ncells || throw(
            DimensionMismatch(
                "MorphableComponentDensityMap: mask has length $(length(mask)); expected $ncells.",
            ),
        )
        BitVector(mask)
    end

    T = float(
        promote_type(
            TopOptProblems.floattype(problem),
            typeof(float(p)),
            typeof(float(interface_width)),
            typeof(float(void_density)),
        ),
    )
    nnodes = length(grid.nodes)
    nodes = Matrix{T}(undef, dim, nnodes)
    for (n, node) in enumerate(grid.nodes)
        for k in 1:dim
            nodes[k, n] = node.x[k]
        end
    end
    box_min = vec(minimum(nodes; dims=2))
    box_max = vec(maximum(nodes; dims=2))
    cellnodes = [collect(Int, Ferrite.get_node_ids(c)) for c in Ferrite.getcells(grid)]
    hmin = T(Inf)
    for nds in cellnodes
        for a in eachindex(nds), b in eachindex(nds)
            a < b || continue
            h = norm(view(nodes, :, nds[a]) .- view(nodes, :, nds[b]))
            hmin = min(hmin, h)
        end
    end
    return MorphableComponentDensityMap{T,typeof(problem),typeof(mask_t)}(
        problem,
        dim,
        nodes,
        cellnodes,
        mask_t,
        Int(ncomponents),
        T(p),
        T(lambda),
        T(interface_width),
        T(void_density),
        void,
        box_min,
        box_max,
        hmin,
    )
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, rep::MorphableComponentDensityMap)
    kind = rep.void ? "moving morphable voids" : "moving morphable components"
    return println(io, "TopOpt morphable-component-to-density map ($(rep.dim)D, $kind)")
end

function DensityRepresentation(rep::MorphableComponentDensityMap)
    return DensityRepresentation(rep.problem; mask=rep.mask)
end

design_dimension(rep::MorphableComponentDensityMap) = rep.ncomponents * _mmc_nvars(rep)

"""
    feature_variable_bounds(rep::MorphableComponentDensityMap;
        center_bounds=(rep.box_min, rep.box_max),
        length_bounds=(hmin, diagonal / 2),
        thickness_bounds=(hmin / 10, minimum(rep.box_max .- rep.box_min) / 2),
        angle_bounds=(-π, π)) -> (lower, upper)

Return per-variable lower and upper bounds in the layout of
[`MorphableComponentDensityMap`](@ref): `[x0, y0, L, t1, t2, θ]` per component in 2D and
`[x0, y0, z0, L1, L2, L3, α, β, γ]` in 3D. `length_bounds` applies to `L`
(2D) or `L1` (3D), `thickness_bounds` to `t1, t2` (2D) or `L2, L3` (3D) and
`angle_bounds` to every angle. `hmin` is the smallest node distance in a cell
and `diagonal` the diagonal of the mesh bounding box. The half-length and
half-width lower bounds must be positive.
"""
function feature_variable_bounds(
    rep::MorphableComponentDensityMap{T};
    center_bounds=(rep.box_min, rep.box_max),
    length_bounds=(rep.hmin, norm(rep.box_max .- rep.box_min) / 2),
    thickness_bounds=(rep.hmin / 10, minimum(rep.box_max .- rep.box_min) / 2),
    angle_bounds=(-T(π), T(π)),
) where {T}
    clo, chi = collect(T, center_bounds[1]), collect(T, center_bounds[2])
    dim = rep.dim
    length(clo) == dim && length(chi) == dim || throw(
        DimensionMismatch("feature_variable_bounds: center bounds must have length $dim."),
    )
    blocks = (
        ("half-length", length_bounds),
        ("half-width", thickness_bounds),
        ("angle", angle_bounds),
    )
    for (name, (lo, hi)) in blocks
        isfinite(lo) && isfinite(hi) && lo <= hi || throw(
            ArgumentError(
                "feature_variable_bounds: $name bounds must be finite and ordered, got ($lo, $hi).",
            ),
        )
    end
    all(isfinite, clo) && all(isfinite, chi) && all(clo .<= chi) || throw(
        ArgumentError("feature_variable_bounds: center bounds must be finite and ordered."),
    )
    length_bounds[1] > 0 && thickness_bounds[1] > 0 || throw(
        ArgumentError(
            "feature_variable_bounds: half-length and half-width lower bounds must be positive.",
        ),
    )
    lo1 = T[
        clo;
        length_bounds[1];
        fill(thickness_bounds[1], 2);
        fill(angle_bounds[1], dim == 2 ? 1 : 3)
    ]
    hi1 = T[
        chi;
        length_bounds[2];
        fill(thickness_bounds[2], 2);
        fill(angle_bounds[2], dim == 2 ? 1 : 3)
    ]
    return repeat(lo1, rep.ncomponents), repeat(hi1, rep.ncomponents)
end

"""
    initial_components(rep::MorphableComponentDensityMap; grid, half_length,
        half_width, angle) -> Vector

Return a start design in the layout of `rep` with components in crossing
groups at the centres of a regular `grid` of the mesh bounding box, the
initial layout of the MMC codes (Zhang et al. 2016; Du et al. 2022), in the
spirit of `initial_signed_distance(rep, holes)` for level sets.

In 2D `grid = (nx, ny)` and each of the `nx * ny` centres gets a crossing pair
inclined at `±angle`, so `rep.ncomponents` must be `2 nx ny`. In 3D
`grid = (nx, ny, nz)` and each centre gets four components with
`(α, β, γ) = (0, ±angle, ±angle)`, so `rep.ncomponents` must be `4 nx ny nz`.
Every component has half-length `half_length` and half-width `half_width`
(`t1 = t2` in 2D, `L2 = L3` in 3D).
"""
function initial_components(
    rep::MorphableComponentDensityMap{T}; grid, half_length, half_width, angle
) where {T}
    dim = rep.dim
    length(grid) == dim || throw(
        DimensionMismatch("initial_components: grid must have $dim entries, got $grid.")
    )
    all(>=(1), grid) || throw(
        ArgumentError("initial_components: grid entries must be positive, got $grid.")
    )
    per = dim == 2 ? 2 : 4
    rep.ncomponents == per * prod(grid) || throw(
        ArgumentError(
            "initial_components: a $grid grid with $per components per centre needs $(per * prod(grid)) components; the map has $(rep.ncomponents).",
        ),
    )
    half_length > 0 && half_width > 0 || throw(
        ArgumentError("initial_components: half_length and half_width must be positive."),
    )
    centres = [
        [
            rep.box_min[k] + (I[k] - T(0.5)) * (rep.box_max[k] - rep.box_min[k]) / grid[k]
            for k in 1:dim
        ] for I in CartesianIndices(Tuple(grid))
    ]
    x = T[]
    for c in vec(centres)
        if dim == 2
            for s in (1, -1)
                append!(x, (c[1], c[2], half_length, half_width, half_width, s * angle))
            end
        else
            for sb in (1, -1), sg in (1, -1)
                append!(
                    x,
                    (
                        c[1],
                        c[2],
                        c[3],
                        half_length,
                        half_width,
                        half_width,
                        0,
                        sb * angle,
                        sg * angle,
                    ),
                )
            end
        end
    end
    return x
end

# 2D TDF of one component at the point (x, y); d = (x0, y0, L, t1, t2, θ).
@inline function _mmc_tdf(d, x, y, p)
    x0, y0, L, t1, t2, θ = d
    s, c = sincos(θ)
    dx, dy = x - x0, y - y0
    xl = c * dx + s * dy
    yl = -s * dx + c * dy
    l = (t1 + t2) / 2 + (t2 - t1) / (2 * L) * xl
    # A half-width that vanishes or turns negative far beyond the bar's ends
    # is replaced by a tiny positive value: such points are outside anyway.
    l = max(l, oftype(l, 1e-12) * L)
    w = (xl / L)^p + (yl / l)^p
    # At the component center w = 0 and w^(1/p) is not differentiable; the
    # TDF has its maximum 1 there, with zero gradient.
    return w <= 0 ? one(w) - w : one(w) - w^inv(p)
end

# 3D TDF at (x, y, z); d = (x0, y0, z0, L1, L2, L3, α, β, γ), rotation of the
# MMC3d code (Du et al. 2022, Eq. 3).
@inline function _mmc_tdf(d, x, y, z, p)
    x0, y0, z0, L1, L2, L3, α, β, γ = d
    sa, ca = sincos(α)
    sb, cb = sincos(β)
    sg, cg = sincos(γ)
    dx, dy, dz = x - x0, y - y0, z - z0
    xl = cb * cg * dx + cb * sg * dy - sb * dz
    yl = (sa * sb * cg - ca * sg) * dx + (sa * sb * sg + ca * cg) * dy + sa * cb * dz
    zl = (ca * sb * cg + sa * sg) * dx + (ca * sb * sg - sa * cg) * dy + ca * cb * dz
    w = (xl / L1)^p + (yl / L2)^p + (zl / L3)^p
    return w <= 0 ? one(w) - w : one(w) - w^inv(p)
end

@inline _mmc_tdf_at(d::SVector{6}, nodes, n, p) = _mmc_tdf(d, nodes[1, n], nodes[2, n], p)
@inline _mmc_tdf_at(d::SVector{9}, nodes, n, p) =
    _mmc_tdf(d, nodes[1, n], nodes[2, n], nodes[3, n], p)

function _mmc_tdf_grad(d::SVector, nodes, n, p)
    return ForwardDiff.gradient(dd -> _mmc_tdf_at(dd, nodes, n, p), d)
end

@inline function _mmc_heaviside(φ, ε, α)
    φ > ε && return one(φ)
    φ < -ε && return oftype(φ, α)
    return 3 * (1 - α) / 4 * (φ / ε - φ^3 / (3 * ε^3)) + (1 + α) / 2
end

@inline function _mmc_dheaviside(φ, ε, α)
    abs(φ) > ε && return zero(φ)
    return 3 * (1 - α) / (4 * ε) * (1 - φ^2 / ε^2)
end

function _mmc_block(rep::MorphableComponentDensityMap, x, i)
    if rep.dim == 2
        return SVector{6}(ntuple(k -> x[(i - 1) * 6 + k], 6))
    else
        return SVector{9}(ntuple(k -> x[(i - 1) * 9 + k], 9))
    end
end

"""
    component_tdfs(rep::MorphableComponentDensityMap, x) -> Matrix

Return the TDF values of every component at every mesh node, as an
`nnodes × ncomponents` matrix (column `i` is `φᵢ`).
"""
function component_tdfs(rep::MorphableComponentDensityMap, x::AbstractVector)
    nn = size(rep.nodes, 2)
    T = promote_type(eltype(x), eltype(rep.nodes))
    Φ = Matrix{T}(undef, nn, rep.ncomponents)
    for i in 1:(rep.ncomponents)
        _mmc_fill_tdf!(view(Φ, :, i), _mmc_block(rep, x, i), rep.nodes, rep.p)
    end
    return Φ
end

# function barrier: the block type (SVector{6} or SVector{9}) is known inside
function _mmc_fill_tdf!(φ, d, nodes, p)
    for n in eachindex(φ)
        φ[n] = _mmc_tdf_at(d, nodes, n, p)
    end
    return φ
end

# Combined nodal TDF and the weights ∂φ/∂φᵢ (KS softmax or argmax indicator).
function _mmc_combine(rep::MorphableComponentDensityMap, Φ::AbstractMatrix)
    nn, nc = size(Φ)
    T = eltype(Φ)
    φ = Vector{T}(undef, nn)
    W = zeros(T, nn, nc)
    sgn = rep.void ? -one(T) : one(T)
    λ = rep.lambda
    for n in 1:nn
        m, im = Φ[n, 1], 1
        for i in 2:nc
            if Φ[n, i] > m
                m, im = Φ[n, i], i
            end
        end
        if isinf(λ)
            φ[n] = sgn * m
            W[n, im] = sgn
        else
            s = zero(T)
            for i in 1:nc
                s += exp(λ * (Φ[n, i] - m))
            end
            φ[n] = sgn * (m + log(s) / λ)
            for i in 1:nc
                W[n, i] = sgn * exp(λ * (Φ[n, i] - m)) / s
            end
        end
    end
    return φ, W
end

"""
    nodal_tdf(rep::MorphableComponentDensityMap, x) -> Vector

Return the combined TDF `φ` of the design at every mesh node: positive in the
solid, negative in the void.
"""
function nodal_tdf(rep::MorphableComponentDensityMap, x::AbstractVector)
    return first(_mmc_combine(rep, component_tdfs(rep, x)))
end

function _mmc_check_length(rep::MorphableComponentDensityMap, x)
    Base.require_one_based_indexing(x)
    n = design_dimension(rep)
    return length(x) == n || throw(
        DimensionMismatch(
            "MorphableComponentDensityMap: expected $n design variables, got $(length(x))."
        ),
    )
end

function _mmc_densities(rep::MorphableComponentDensityMap, φ::AbstractVector)
    T = eltype(φ)
    H = map(v -> _mmc_heaviside(v, rep.interface_width, rep.void_density), φ)
    ρ = Vector{T}(undef, length(rep.cellnodes))
    for (e, nds) in enumerate(rep.cellnodes)
        if rep.mask !== nothing && !rep.mask[e]
            ρ[e] = zero(T)
        else
            ρ[e] = sum(H[k] for k in nds) / length(nds)
        end
    end
    return ρ
end

function (rep::MorphableComponentDensityMap)(x::AbstractVector)
    _mmc_check_length(rep, x)
    φ = nodal_tdf(rep, x)
    return PseudoDensities(_mmc_densities(rep, φ))
end

# Σₙ Δφₙ wₙ ∂φᵢ(node n)/∂d over the nodes in the transition band.
function _mmc_component_grad(d::SVector{N,T}, nodes, Δφ, w, p) where {N,T}
    Tg = promote_type(T, eltype(Δφ))
    gi = zero(SVector{N,Tg})
    wtol = sqrt(eps(Tg))
    for n in eachindex(Δφ)
        iszero(Δφ[n]) && continue
        abs(w[n]) < wtol && continue
        gi += (Δφ[n] * w[n]) * _mmc_tdf_grad(d, nodes, n, p)
    end
    return gi
end

function ChainRulesCore.rrule(rep::MorphableComponentDensityMap, x::AbstractVector)
    _mmc_check_length(rep, x)
    Φ = component_tdfs(rep, x)
    φ, W = _mmc_combine(rep, Φ)
    y = PseudoDensities(_mmc_densities(rep, φ))
    nn = length(φ)

    function pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), zero(x)
        Δρ = hasproperty(Δ, :x) ? Δ.x : Δ
        length(Δρ) == length(rep.cellnodes) || throw(
            DimensionMismatch(
                "MorphableComponentDensityMap rrule: expected $(length(rep.cellnodes)) density cotangents, got $(length(Δρ)).",
            ),
        )
        Tg = promote_type(eltype(x), eltype(Δρ), eltype(Φ))
        # cells -> nodal Heaviside values -> combined nodal TDF
        Δφ = zeros(Tg, nn)
        for (e, nds) in enumerate(rep.cellnodes)
            rep.mask !== nothing && !rep.mask[e] && continue
            iszero(Δρ[e]) && continue
            c = Δρ[e] / length(nds)
            for k in nds
                Δφ[k] += c
            end
        end
        for n in 1:nn
            Δφ[n] *= _mmc_dheaviside(φ[n], rep.interface_width, rep.void_density)
        end
        # combined TDF -> component TDFs -> component parameters; only nodes in
        # the Heaviside transition band contribute
        grad = zeros(Tg, length(x))
        nv = _mmc_nvars(rep)
        for i in 1:(rep.ncomponents)
            gi = _mmc_component_grad(
                _mmc_block(rep, x, i), rep.nodes, Δφ, view(W, :, i), rep.p
            )
            for k in 1:nv
                grad[(i - 1) * nv + k] = gi[k]
            end
        end
        return NoTangent(), grad
    end
    return y, pullback
end
