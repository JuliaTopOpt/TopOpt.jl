"""
    MultiLoad(problem, N, load_rules)
    MultiLoad(problem, N, dist=Uniform(-2, 2))

Multi-load-case wrapper for stochastic load scenarios in robust topology
optimization. `N` is the number of load cases to draw. Use with
`MeanComplianceFun` or `BlockComplianceFun`.

The `load_rules` form takes a vector of `position => sampler` pairs, where
`position` is the point passed to `find_nearest_dofs` and `sampler` returns a
vector with one magnitude per component of the selected node. The
distribution form samples `N` random load cases: each case selects one
unconstrained surface node uniformly at random and gives it a random unit
direction (in the problem dimension) scaled by a scalar draw from `dist`.

Usage example:

```
using Distributions, LinearAlgebra, TopOpt

f1 = RandomMagnitudeFun([0.0, -1.0], Uniform(0.5, 1.5))
f2 = RandomMagnitudeFun(normalize([1.0, -1.0]), Uniform(0.5, 1.5))
f3 = RandomMagnitudeFun(normalize([-1.0, -1.0]), Uniform(0.5, 1.5))

base_problem = PointLoadCantilever((160, 40), (1.0, 1.0), 1.0, 0.3, 1.0)
problem = MultiLoad(
    base_problem,
    10000,
    [(160, 20) => f1, (80, 40) => f2, (120, 0) => f3],
)
```
"""
struct MultiLoad{dim,T,TP<:StiffnessTopOptProblem{dim,T},TF} <:
       StiffnessTopOptProblem{dim,T}
    problem::TP
    F::TF
end
@forward_property MultiLoad problem
for F in (
    :getE,
    :getν,
    :getplanestress,
    :nnodespercell,
    :getcloaddict,
    :getdim,
    :getpressuredict,
    :getfacesets,
)
    @eval $F(p::MultiLoad) = $F(p.problem)
end
function MultiLoad(problem::StiffnessTopOptProblem, N::Int, load_rules::Vector{<:Pair})
    N >= 1 || throw(ArgumentError("MultiLoad: N must be a positive integer, got $N."))
    T = floattype(problem)
    rule_dofs = Vector{Vector{Int}}(undef, length(load_rules))
    total = 0
    for (idx, (pos, _)) in enumerate(load_rules)
        dofs = find_nearest_dofs(problem, pos)
        rule_dofs[idx] = dofs
        total += N * length(dofs)
    end
    I = Vector{Int}(undef, total)
    J = Vector{Int}(undef, total)
    V = Vector{T}(undef, total)
    pos = 0
    for (idx, (rule_pos, f)) in enumerate(load_rules)
        dofs = rule_dofs[idx]
        for i in 1:N
            load = f()
            load isa AbstractVector || throw(
                ArgumentError(
                    "MultiLoad: load sampler for position $rule_pos must return a vector with one entry per DOF (got $(typeof(load))).",
                ),
            )
            length(load) == length(dofs) || throw(
                DimensionMismatch(
                    "MultiLoad: load sampler for position $rule_pos returned length $(length(load)); expected $(length(dofs)).",
                ),
            )
            all(isfinite, load) || throw(
                ArgumentError(
                    "MultiLoad: load sampler for position $rule_pos returned a non-finite value.",
                ),
            )
            for j in eachindex(dofs)
                pos += 1
                I[pos] = dofs[j]
                J[pos] = i
                V[pos] = load[j]
            end
        end
    end
    F = sparse(I, J, V, ndofs(problem.ch.dh), N)
    return MultiLoad(problem, F)
end
function MultiLoad(
    problem::StiffnessTopOptProblem, N::Int, dist::Distributions.Distribution=Uniform(-2, 2)
)
    F = generate_random_loads(problem, N, dist, random_direction)
    return MultiLoad(problem, F)
end

function find_nearest_dofs(problem::StiffnessTopOptProblem, p)
    grid = problem.ch.dh.grid
    dim = getdim(problem)
    length(p) == dim || throw(
        DimensionMismatch(
            "find_nearest_dofs: point has $(length(p)) coordinates; expected $dim."
        ),
    )
    node_dofs = problem.metadata.node_dofs
    prescribed = Set(problem.ch.prescribed_dofs)
    shortest = Inf
    closest = 0
    for (i, n) in enumerate(grid.nodes)
        dofs = @view node_dofs[:, i]
        all(d -> d ∉ prescribed, dofs) || continue
        dist2 = zero(Float64)
        for d in 1:dim
            dist2 += abs2(Float64(n.x[d]) - Float64(p[d]))
        end
        if dist2 < shortest
            shortest = dist2
            closest = i
        end
    end
    closest != 0 || throw(
        ArgumentError(
            "MultiLoad: no unconstrained node found near the specified coordinates $p."
        ),
    )
    return node_dofs[:, closest]
end

"""
    RandomMagnitudeFun(f, dist)

Random load-magnitude sampler used inside `MultiLoad`. `f` may be a scalar or
a vector of component weights; each call draws a scalar from `dist` and
returns `f .* draw` (a scalar or vector, respectively).
"""
struct RandomMagnitudeFun{Tf,Tdist} <: Function
    f::Tf
    dist::Tdist
    function RandomMagnitudeFun(f::Tf, dist::Tdist) where {Tf,Tdist}
        (f isa Number || f isa AbstractVector) || throw(
            ArgumentError(
                "RandomMagnitudeFun: f must be a number or an AbstractVector, got $(typeof(f)).",
            ),
        )
        return new{Tf,Tdist}(f, dist)
    end
end
function (rm::RandomMagnitudeFun)()
    draw = rand(rm.dist)
    draw isa Number || throw(
        ArgumentError(
            "RandomMagnitudeFun: dist must sample scalar values, got $(typeof(draw))."
        ),
    )
    return rm.f .* draw
end

function random_direction(dim::Integer=2)
    dim >= 2 ||
        throw(ArgumentError("random_direction: dimension must be at least 2, got $dim."))
    if dim == 2
        theta = rand() * 2 * π
        return [cos(theta), sin(theta)]
    end
    v = randn(dim)
    nrm = norm(v)
    nrm == 0 && return random_direction(dim)
    return v ./ nrm
end

function get_surface_dofs(problem::StiffnessTopOptProblem)
    dh = problem.ch.dh
    grid = dh.grid
    node_dofs = problem.metadata.node_dofs

    surface_node_inds = Int[]
    for (setname, facets) in grid.facetsets
        for (cellind, faceind) in facets
            cell = getcells(grid, cellind)
            face = Ferrite.facets(cell)[faceind]
            append!(surface_node_inds, face)
        end
    end
    unique!(surface_node_inds)

    # Filter out constrained DOFs *per node* before flattening. Removing
    # individual DOFs from the flattened list breaks the fixed-width per-node
    # grouping used by `generate_random_loads` (nodes with a constrained DOF
    # contribute fewer entries, so the grouping silently assigns loads to
    # DOFs belonging to different nodes).
    prescribed = Set(problem.ch.prescribed_dofs)
    dofs = Int[]
    for n in surface_node_inds
        node_d = @view node_dofs[:, n]
        all(d -> d ∉ prescribed, node_d) && append!(dofs, node_d)
    end
    return dofs
end

function generate_random_loads(
    problem::StiffnessTopOptProblem,
    N::Int,
    scalar::Distributions.Distribution=Distributions.Uniform(-2, 2),
    direction::Function=random_direction,
)
    N >= 1 ||
        throw(ArgumentError("generate_random_loads: N must be a positive integer, got $N."))
    surface_dofs = get_surface_dofs(problem)
    isempty(surface_dofs) && throw(
        ArgumentError(
            "generate_random_loads: problem has no unconstrained surface DOFs to load."
        ),
    )

    # surface_dofs is a flat vector of DOFs grouped by node: every unconstrained
    # node contributes `n_dofs_per_node` consecutive entries.
    n_dofs_per_node = size(problem.metadata.node_dofs, 1)
    dim = getdim(problem)
    length(surface_dofs) % n_dofs_per_node == 0 || throw(
        DimensionMismatch(
            "generate_random_loads: surface_dofs length $(length(surface_dofs)) is not a multiple of the per-node DOF count $n_dofs_per_node.",
        ),
    )
    n_surface_nodes = length(surface_dofs) ÷ n_dofs_per_node
    n_surface_nodes >= 1 || throw(
        ArgumentError(
            "generate_random_loads: problem has no unconstrained surface nodes to load."
        ),
    )

    sample_direction = if direction === random_direction
        () -> random_direction(dim)
    else
        () -> begin
            v = direction()
            length(v) == n_dofs_per_node || throw(
                DimensionMismatch(
                    "generate_random_loads: direction function returned length $(length(v)); expected $n_dofs_per_node.",
                ),
            )
            v
        end
    end
    T = floattype(problem)
    total = N * n_dofs_per_node
    FI = Vector{Int}(undef, total)
    FJ = Vector{Int}(undef, total)
    FV = Vector{T}(undef, total)
    selected_nodes = rand(1:n_surface_nodes, N)
    pos = 0
    for i in 1:N
        load = sample_direction() .* rand(scalar)
        length(load) == n_dofs_per_node || throw(
            DimensionMismatch(
                "generate_random_loads: sampled load has length $(length(load)); expected $n_dofs_per_node.",
            ),
        )
        all(isfinite, load) ||
            throw(ArgumentError("generate_random_loads: sampled a non-finite load value."))
        base = (selected_nodes[i] - 1) * n_dofs_per_node
        for j in 1:n_dofs_per_node
            pos += 1
            FI[pos] = surface_dofs[base + j]
            FJ[pos] = i
            FV[pos] = load[j]
        end
    end
    return sparse(FI, FJ, FV, ndofs(problem.ch.dh), N)
end
