"""
    ElasticityProblem(grid, E, ν; supports, loads, planestress=false)

Canonical constructor for a linear-elasticity topology optimization problem on
a Ferrite grid.

Arguments:
- `grid`: a [`RectilinearGrid`](@ref) or a `Ferrite.Grid`.
- `E`, `ν`: Young's modulus and Poisson's ratio.
- `supports`: a collection of `(predicate, components)` pairs. For each pair,
  nodes whose coordinate `x` satisfies `predicate(x)` are fixed with zero
  displacement on `components` (an integer, range, or vector of displacement
  components).
- `loads`: a collection of `(coordinate, force_vector)` pairs. Each load is
  applied to the grid node at `coordinate`; multiple loads on the same node are
  summed.
- `planestress`: use the plane-stress constitutive law (`true`) or plane strain
  (`false`, default) for 2D problems.
- `domain_mask`: optional `AbstractVector{Bool}` of length `getncells(problem)`
  marking active design-domain cells (`true`) and excluded cells (`false`).
  Excluded cells are handled uniformly by design representations and volume
  constraints.

Example:

```julia
grid = RectilinearGrid((40, 20), (1.0, 1.0))
problem = ElasticityProblem(
    grid,
    1.0,
    0.3;
    supports = [(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads = [((40.0, 10.0), (0.0, -0.5))],
    planestress = true,
)
```
"""
struct ElasticityProblem{dim,T,TR,TCh,TM} <: StiffnessTopOptProblem{dim,T}
    rect_grid::TR
    E::T
    ν::T
    ch::TCh
    loads::Dict{Int,Vector{T}}
    metadata::TM
    planestress::Bool
    domain_mask::Union{Nothing,BitVector}
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::ElasticityProblem)
    return println(io, "TopOpt elasticity problem")
end
getplanestress(p::ElasticityProblem) = p.planestress
TopOptProblems.getcloaddict(p::ElasticityProblem) = p.loads
TopOptProblems.getfacesets(p::ElasticityProblem) = getdh(p).grid.facetsets
getrectgrid(p::ElasticityProblem) = p.rect_grid
getdomainmask(p::ElasticityProblem) = p.domain_mask
getrectgrid(p::PointLoadCantilever) = p.rect_grid
getrectgrid(p::HalfMBB) = p.rect_grid
getrectgrid(p::LBeam) = p.rect_grid
getdomainmask(p::LBeam) = p.domain_mask
function TopOptProblems.nnodespercell(p::ElasticityProblem)
    return nnodes(eltype(getdh(p).grid.cells))
end

_grid_dim(::AbstractGrid{dim}) where {dim} = dim
_grid_dim(::Ferrite.AbstractGrid{dim}) where {dim} = dim
_ferrite_grid(grid::RectilinearGrid) = grid.grid
_ferrite_grid(grid::Ferrite.AbstractGrid) = grid
_rect_grid_wrapper(grid::RectilinearGrid) = grid
_rect_grid_wrapper(::Ferrite.AbstractGrid) = nothing

function _normalize_support_components(components, dim)
    comps = components isa Integer ? [Int(components)] : collect(Int, components)
    isempty(comps) && throw(
        ArgumentError(
            "ElasticityProblem: a support must constrain at least one component."
        ),
    )
    all(1 <= c <= dim for c in comps) || throw(
        ArgumentError(
            "ElasticityProblem: support components must lie in 1:$dim, got $components."
        ),
    )
    return comps
end

function _normalize_supports(supports, dim)
    if supports isa Tuple &&
        length(supports) == 2 &&
        !(supports[1] isa Tuple) &&
        (
            supports[2] isa Integer ||
            supports[2] isa AbstractVector ||
            supports[2] isa AbstractUnitRange
        )
        supports = (supports,)
    end
    specs = Tuple{Any,Vector{Int}}[]
    for spec in supports
        (spec isa Tuple && length(spec) == 2) || throw(
            ArgumentError(
                "ElasticityProblem: each support must be a (predicate, components) tuple; got $spec.",
            ),
        )
        predicate, components = spec
        push!(specs, (predicate, _normalize_support_components(components, dim)))
    end
    isempty(specs) && throw(
        ArgumentError("ElasticityProblem: at least one displacement support is required."),
    )
    return specs
end

function _find_load_node(grid::Ferrite.AbstractGrid{dim}, coord) where {dim}
    length(coord) == dim || throw(
        DimensionMismatch(
            "ElasticityProblem: load coordinate has length $(length(coord)); expected $dim.",
        ),
    )
    all(isfinite, coord) || throw(
        ArgumentError(
            "ElasticityProblem: load coordinate contains non-finite values: $coord."
        ),
    )
    best = 0
    best_d2 = Inf
    mins = [minimum(n -> Float64(n.x[k]), grid.nodes) for k in 1:dim]
    maxs = [maximum(n -> Float64(n.x[k]), grid.nodes) for k in 1:dim]
    scale = max(sqrt(sum((maxs .- mins) .^ 2)), 1.0)
    tol = 1e-8 * scale
    for (i, node) in enumerate(grid.nodes)
        d2 = zero(Float64)
        for k in 1:dim
            d2 += abs2(Float64(node.x[k]) - Float64(coord[k]))
        end
        if d2 < best_d2
            best_d2 = d2
            best = i
        end
    end
    best > 0 && best_d2 <= tol^2 || throw(
        ArgumentError(
            "ElasticityProblem: no grid node matches load coordinate $coord within tolerance $tol.",
        ),
    )
    return best
end

function _normalize_loads(loads, grid::Ferrite.AbstractGrid{dim}) where {dim}
    out = Dict{Int,Vector{Float64}}()
    for load in loads
        (load isa Tuple && length(load) == 2) || throw(
            ArgumentError(
                "ElasticityProblem: each load must be a (coordinate, force_vector) tuple; got $load.",
            ),
        )
        coord, force = load
        length(force) == dim || throw(
            DimensionMismatch(
                "ElasticityProblem: force vector has length $(length(force)); expected $dim.",
            ),
        )
        all(isfinite, force) || throw(
            ArgumentError(
                "ElasticityProblem: load force contains non-finite values: $force."
            ),
        )
        node = _find_load_node(grid, coord)
        f = Float64[force[k] for k in 1:dim]
        if haskey(out, node)
            out[node] .+= f
        else
            out[node] = f
        end
    end
    return out
end

function ElasticityProblem(
    grid::Union{RectilinearGrid,<:Ferrite.AbstractGrid},
    E,
    ν;
    supports,
    loads=(),
    planestress::Bool=false,
    domain_mask=nothing,
)
    dim = _grid_dim(grid)
    dim in (2, 3) || throw(
        ArgumentError(
            "ElasticityProblem: only 2D and 3D grids are supported, got dim=$dim."
        ),
    )
    planestress &&
        dim != 2 &&
        throw(
            ArgumentError(
                "ElasticityProblem: planestress=true is only valid for 2D problems."
            ),
        )
    ferrite_grid = _ferrite_grid(grid)
    support_specs = _normalize_supports(supports, dim)
    load_dict = _normalize_loads(loads, ferrite_grid)

    T = float(promote_type(typeof(E), typeof(ν), eltype(ferrite_grid.nodes[1].x)))
    for f in values(load_dict)
        T = promote_type(T, eltype(f))
    end
    E_t = convert(T, E)
    ν_t = convert(T, ν)
    loads_t = Dict{Int,Vector{T}}(node => convert(Vector{T}, f) for (node, f) in load_dict)
    mask_t = if domain_mask === nothing
        nothing
    else
        ncells = Ferrite.getncells(ferrite_grid)
        length(domain_mask) == ncells || throw(
            DimensionMismatch(
                "ElasticityProblem: domain_mask has length $(length(domain_mask)); expected $ncells.",
            ),
        )
        BitVector(domain_mask)
    end

    dh = DofHandler(ferrite_grid)
    refshape = Ferrite.getrefshape(eltype(ferrite_grid.cells))
    geo_ip = Ferrite.geometric_interpolation(eltype(ferrite_grid.cells))
    order = Ferrite.getorder(geo_ip)
    ip = Lagrange{refshape,order}()
    add!(dh, :u, ip^dim)
    close!(dh)

    ch = ConstraintHandler(T, dh)
    for (k, (predicate, components)) in enumerate(support_specs)
        setname = "_elasticity_support_$k"
        haskey(ferrite_grid.nodesets, setname) && pop!(ferrite_grid.nodesets, setname)
        addnodeset!(ferrite_grid, setname, predicate)
        nodes = getnodeset(ferrite_grid, setname)
        isempty(nodes) && throw(
            ArgumentError(
                "ElasticityProblem: support predicate $k selected no grid nodes."
            ),
        )
        dbc = Dirichlet(:u, nodes, (x, t) -> zeros(T, length(components)), components)
        add!(ch, dbc)
    end
    close!(ch)
    update!(ch, zero(T))

    metadata = Metadata(dh)
    rect_grid = _rect_grid_wrapper(grid)
    return ElasticityProblem{dim,T,typeof(rect_grid),typeof(ch),typeof(metadata)}(
        rect_grid, E_t, ν_t, ch, loads_t, metadata, planestress, mask_t
    )
end
