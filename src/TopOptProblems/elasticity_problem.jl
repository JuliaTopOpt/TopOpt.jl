"""
    ElasticityProblem(grid, E, ν; supports, loads, planestress=false)

Canonical constructor for a linear-elasticity topology optimization problem on
a Ferrite grid.

Arguments:
- `grid`: a [`RectilinearGrid`](@ref) or a `Ferrite.Grid`.
- `E`, `ν`: Young's modulus and Poisson's ratio.
- `supports`: a collection of `(predicate, components)` pairs or
  `(predicate, components, value)` triples. For each pair/triple, nodes whose
  coordinate `x` satisfies `predicate(x)` have the listed displacement
  components constrained. `components` is an integer, range, or vector of
  component indices. The optional `value` is zero when omitted, a scalar or
  vector of length `length(components)`, or a callable `(x, t) -> values`
  returning one value per constrained component. This supports both standard
  homogeneous Dirichlet supports and prescribed finite-deformation boundary
  displacements for verification and hyperelastic benchmarks.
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
# Geometric order from the cell type, so quadratic triangles, tetrahedra and
# serendipity cells (6, 10, 8 and 20 nodes) get the full quadrature rule.
function TopOptProblems.getgeomorder(p::ElasticityProblem)
    return Ferrite.getorder(Ferrite.geometric_interpolation(eltype(getdh(p).grid.cells)))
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

function _is_support_spec(spec)
    return spec isa Tuple &&
           (length(spec) == 2 || length(spec) == 3) &&
           !(spec[1] isa Tuple) &&
           (
               spec[2] isa Integer ||
               spec[2] isa AbstractVector ||
               spec[2] isa AbstractUnitRange
           )
end

function _normalize_supports(supports, dim)
    if _is_support_spec(supports)
        supports = (supports,)
    end
    specs = Tuple{Any,Vector{Int},Any}[]
    for spec in supports
        (spec isa Tuple && (length(spec) == 2 || length(spec) == 3)) || throw(
            ArgumentError(
                "ElasticityProblem: each support must be a (predicate, components) tuple or (predicate, components, value) triple; got $spec.",
            ),
        )
        predicate = spec[1]
        components = spec[2]
        value = length(spec) == 3 ? spec[3] : nothing
        push!(specs, (predicate, _normalize_support_components(components, dim), value))
    end
    isempty(specs) && throw(
        ArgumentError("ElasticityProblem: at least one displacement support is required."),
    )
    return specs
end

function _support_value_function(value, components, ::Type{T}) where {T}
    n = length(components)
    if value === nothing
        zeros_t = zeros(T, n)
        return (x, t) -> zeros_t
    elseif value isa Real
        scalar = convert(T, value)
        isfinite(scalar) || throw(
            ArgumentError("ElasticityProblem: support value must be finite; got $value."),
        )
        vals = fill(scalar, n)
        return (x, t) -> vals
    elseif value isa AbstractVector
        length(value) == n || throw(
            DimensionMismatch(
                "ElasticityProblem: support value has length $(length(value)); expected $n (one per constrained component).",
            ),
        )
        vals = T[convert(T, v) for v in value]
        all(isfinite, vals) || throw(
            ArgumentError("ElasticityProblem: support values must be finite; got $value."),
        )
        return (x, t) -> vals
    elseif value isa Function
        return (x, t) -> begin
            raw = value(x, t)
            vals = raw isa Real ? [raw] : collect(raw)
            length(vals) == n || throw(
                DimensionMismatch(
                    "ElasticityProblem: support value function returned $(length(vals)) values; expected $n.",
                ),
            )
            out = T[convert(T, v) for v in vals]
            all(isfinite, out) || throw(
                ArgumentError(
                    "ElasticityProblem: support value function returned non-finite values $(out).",
                ),
            )
            return out
        end
    else
        throw(
            ArgumentError(
                "ElasticityProblem: support value must be a number, vector, function, or omitted; got $(typeof(value)).",
            ),
        )
    end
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
    # Isoparametric: the displacement uses the cell's own geometric
    # interpolation. This is Lagrange for Q4/Q9/T4/T10/H8/H27 and serendipity
    # for 8-node quadrilaterals and 20-node hexahedra, whose node counts do
    # not match a full Lagrange{refshape,2} space.
    ip = Ferrite.geometric_interpolation(eltype(ferrite_grid.cells))
    add!(dh, :u, ip^dim)
    close!(dh)

    ch = ConstraintHandler(T, dh)
    for (k, (predicate, components, value)) in enumerate(support_specs)
        setname = "_elasticity_support_$k"
        haskey(ferrite_grid.nodesets, setname) && pop!(ferrite_grid.nodesets, setname)
        addnodeset!(ferrite_grid, setname, predicate)
        nodes = getnodeset(ferrite_grid, setname)
        isempty(nodes) && throw(
            ArgumentError(
                "ElasticityProblem: support predicate $k selected no grid nodes."
            ),
        )
        value_fn = _support_value_function(value, components, T)
        dbc = Dirichlet(:u, nodes, value_fn, components)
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
