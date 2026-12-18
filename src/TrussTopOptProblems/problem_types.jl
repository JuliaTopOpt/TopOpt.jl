using ..TopOpt.TopOptProblems:
    StiffnessTopOptProblem,
    Metadata,
    RectilinearGrid,
    left,
    right,
    middley,
    middlez,
    _celltype_tag

get_fixities_node_set_name(i) = "fixed_u$(i)"

"""
    TrussProblem(node_points, elements, loads, fixities, mats, crosssecs; celltype=:Linear)

Truss topology optimization problem. Construct from node coordinates,
element connectivity, loads, fixities, material and cross-section data.
Use `load_truss_json` to load these from a JSON file. `celltype` selects the
element order; only `:Linear` (axial bar elements) is currently supported.
"""
struct TrussProblem{
    xdim,
    T,
    N,
    M,
    Tt<:TrussGrid{xdim,T,N,M},
    Tm1<:Vector{<:TrussFEAMaterial{T}},
    Tc<:ConstraintHandler{<:DofHandler,T},
    Tm2<:Metadata,
} <: StiffnessTopOptProblem{xdim,T}
    truss_grid::Tt # ground truss mesh
    materials::Tm1
    ch::Tc
    force::Dict{Int,SVector{xdim,T}}
    metadata::Tm2
end
# - `force_dof`: dof number at which the force is applied

gettrussgrid(sp::TrussProblem) = sp.truss_grid
getFerritegrid(sp::TrussProblem) = sp.truss_grid.grid

struct _TrussFieldVector{T,V<:AbstractVector,F} <: AbstractVector{T}
    source::V
end
Base.IndexStyle(::Type{<:_TrussFieldVector}) = IndexLinear()
Base.size(v::_TrussFieldVector) = size(v.source)
function Base.getindex(v::_TrussFieldVector{T,V,F}, i::Integer) where {T,V,F}
    return getfield(v.source[i], F)
end

function TopOpt.TopOptProblems.getE(sp::TrussProblem{<:Any,T}) where {T}
    return _TrussFieldVector{T,typeof(sp.materials),:E}(sp.materials)
end
function TopOpt.TopOptProblems.getν(sp::TrussProblem{<:Any,T}) where {T}
    return _TrussFieldVector{T,typeof(sp.materials),:ν}(sp.materials)
end
function getA(sp::TrussProblem{<:Any,T}) where {T}
    crosssecs = sp.truss_grid.crosssecs
    return _TrussFieldVector{T,typeof(crosssecs),:A}(crosssecs)
end
function TrussProblem(
    node_points::Dict{iT,SVector{xdim,T}},
    elements::Dict{iT,Tuple{iT,iT}},
    loads::Dict{iT,SVector{xdim,T}},
    supports::Dict{iT,SVector{xdim,fT}},
    mats=TrussFEAMaterial{T}(1.0, 0.3),
    crosssecs=TrussFEACrossSec{T}(1.0);
    celltype::Symbol=:Linear,
) where {xdim,T,iT,fT}
    return _TrussProblem(
        _celltype_tag(celltype), node_points, elements, loads, supports, mats, crosssecs
    )
end
function _TrussProblem(
    ::Val{CellType},
    node_points::Dict{iT,SVector{xdim,T}},
    elements::Dict{iT,Tuple{iT,iT}},
    loads::Dict{iT,SVector{xdim,T}},
    supports::Dict{iT,SVector{xdim,fT}},
    mats=TrussFEAMaterial{T}(1.0, 0.3),
    crosssecs=TrussFEACrossSec{T}(1.0),
) where {xdim,T,iT,fT,CellType}
    if CellType !== :Linear
        throw(
            ArgumentError(
                "TrussProblem: cell type :$CellType not implemented (only :Linear supported)",
            ),
        )
    end
    truss_grid = TrussGrid(node_points, elements; crosssecs)
    ncells = getncells(truss_grid)

    if mats isa Vector
        length(mats) == ncells || throw(
            DimensionMismatch(
                "TrussProblem: expected $(ncells) materials, got $(length(mats))"
            ),
        )
        mats = convert(Vector{TrussFEAMaterial{T}}, mats)
    elseif mats isa TrussFEAMaterial
        mats = [convert(TrussFEAMaterial{T}, mats) for i in 1:ncells]
    else
        throw(
            ArgumentError(
                "TrussProblem: mats must be a TrussFEAMaterial or a Vector of TrussFEAMaterial, got $(typeof(mats)).",
            ),
        )
    end

    n_nodes = getnnodes(truss_grid.grid)
    for (nodeidx, load) in loads
        1 <= nodeidx <= n_nodes || throw(
            ArgumentError(
                "TrussProblem: load node index $nodeidx is outside the grid node range 1:$n_nodes.",
            ),
        )
        all(isfinite, load) || throw(
            ArgumentError(
                "TrussProblem: load at node $nodeidx contains a non-finite component: $load.",
            ),
        )
    end
    for (nodeidx, condition) in supports
        1 <= nodeidx <= n_nodes || throw(
            ArgumentError(
                "TrussProblem: support node index $nodeidx is outside the grid node range 1:$n_nodes.",
            ),
        )
    end

    # * load nodeset
    # the grid node ordering coincides with the input node_points
    if haskey(truss_grid.grid.nodesets, "load")
        pop!(truss_grid.grid.nodesets, "load")
    end
    load_nodesets = Set{Int}()
    for (k, _) in loads
        push!(load_nodesets, k)
    end
    addnodeset!(truss_grid.grid, "load", load_nodesets)

    # * support nodeset
    for i in 1:xdim
        if haskey(truss_grid.grid.nodesets, get_fixities_node_set_name(i))
            pop!(truss_grid.grid.nodesets, get_fixities_node_set_name(i))
        end
        support_nodesets = Set{Int}()
        for (nodeidx, condition) in supports
            if condition[i]
                push!(support_nodesets, nodeidx)
            end
        end
        addnodeset!(truss_grid.grid, get_fixities_node_set_name(i), support_nodesets)
    end

    # Create displacement field u
    dh = DofHandler(truss_grid.grid)
    ip = Lagrange{RefLine,1}()
    add!(dh, :u, ip^xdim)
    close!(dh)

    ch = ConstraintHandler(T, dh)
    for i in 1:xdim
        dbc = Dirichlet(
            :u,
            getnodeset(truss_grid.grid, get_fixities_node_set_name(i)),
            (x, t) -> zeros(T, 1),
            [i],
        )
        add!(ch, dbc)
    end
    close!(ch)

    # update the DBC to current time
    t = T(0)
    update!(ch, t)

    metadata = Metadata(dh)

    return TrussProblem(truss_grid, mats, ch, loads, metadata)
end

function Base.show(io::Base.IO, mime::MIME"text/plain", sp::TrussProblem)
    println(io, "TrussProblem:")
    print(io, "    ")
    Base.show(io, mime, sp.truss_grid)
    println(io, "    point loads: $(length(sp.force))")
    return println(io, "    ncells: $(getncells(sp.truss_grid.grid))")
end

#########################################

TopOpt.TopOptProblems.nnodespercell(p::TrussProblem) = nnodespercell(p.truss_grid)

"""
    getcloaddict(TrussProblem{xdim,T})

Get a dict (node_idx => force vector) for concentrated loads
"""
function TopOpt.TopOptProblems.getcloaddict(p::TrussProblem{xdim,T}) where {xdim,T}
    return p.force
end

#########################################

"""
    PointLoadCantileverTruss(nels::NTuple{dim,Int}, sizes::NTuple{dim}, E = 1.0, ν = 0.3, force = 1.0; k_connect=1) where {dim, CellType}

# Inputs

- `nels`: number of elements in each direction, a 2-tuple for 2D problems and a 3-tuple for 3D problems
- `sizes`: the size of each element in each direction, a 2-tuple for 2D problems and a 3-tuple for 3D problems
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the center right of the cantilever beam (positive is downward)
- `k_connect`: k-ring of a node to connect to form the ground mesh. Defaults to 1. In `dim` dimensions a node is connected to at most `(2k_connect + 1)^dim - 1` neighboring nodes (within the domain boundary).

# Returns
- `TrussProblem`

# Example
```
nels = (60,20);
sizes = (1.0,1.0);
E = 1.0;
ν = 0.3;
force = 1.0;
problem = PointLoadCantileverTruss(nels, sizes, E, ν, force; k_connect=2)
```
"""
function PointLoadCantileverTruss(
    nels::NTuple{dim,Int}, sizes::NTuple{dim}, E=1.0, ν=0.3, force=1.0; k_connect=1
) where {dim}
    (dim == 2 || dim == 3) || throw(
        ArgumentError(
            "PointLoadCantileverTruss: only 2D and 3D ground meshes are supported; got $dim dimensions.",
        ),
    )
    k_connect isa Integer && k_connect >= 1 || throw(
        ArgumentError(
            "PointLoadCantileverTruss: k_connect must be a positive integer; got $k_connect.",
        ),
    )
    iseven(nels[2]) && (length(nels) < 3 || iseven(nels[3])) || throw(
        ArgumentError(
            "Grid does not have an even number of elements along the y and/or z axes."
        ),
    )
    T = float(promote_type(eltype(sizes), typeof(E), typeof(ν), typeof(force)))
    # only for the convience of getting all the node points
    rect_grid = RectilinearGrid(nels, T.(sizes))
    grid_nodes = rect_grid.grid.nodes
    nnodes_grid = length(grid_nodes)
    node_mat = Matrix{T}(undef, dim, nnodes_grid)
    for (nodeidx, node) in enumerate(grid_nodes)
        for d in 1:dim
            node_mat[d, nodeidx] = node.x[d]
        end
    end
    neighbor_count = (2 * k_connect + 1)^dim - 1
    neighbor_count + 1 <= nnodes_grid || throw(
        ArgumentError(
            "PointLoadCantileverTruss: k_connect=$k_connect requires $neighbor_count neighbors plus the node itself, but the mesh has only $nnodes_grid nodes.",
        ),
    )
    kdtree = KDTree(node_mat)
    k_ = neighbor_count
    idxs, _ = knn(kdtree, node_mat, k_ + 1, true)
    # The kNN neighborhood is symmetric, so (i, j) and (j, i) both appear in
    # the raw result. Build the ground structure from *unordered* member pairs
    # so each physical member gets exactly one element (previously every
    # member was duplicated, doubling its stiffness/volume contribution).
    pairs = Set{Tuple{Int,Int}}()
    for (i, v) in enumerate(idxs)
        for j in v[2:end] # skip the point itself
            push!(pairs, (min(i, j), max(i, j)))
        end
    end
    pair_vec = sort!(collect(pairs))
    connect_mat = Matrix{Int}(undef, 2, length(pair_vec))
    for (k, (i, j)) in enumerate(pair_vec)
        connect_mat[1, k] = i
        connect_mat[2, k] = j
    end
    truss_grid = TrussGrid(node_mat, connect_mat)

    ncells = getncells(truss_grid)
    mats = [TrussFEAMaterial{T}(E, ν) for i in 1:ncells]

    # * support nodeset
    for i in 1:dim
        addnodeset!(truss_grid.grid, get_fixities_node_set_name(i), x -> left(rect_grid, x))
    end

    # * load nodeset
    if dim == 2
        addnodeset!(
            truss_grid.grid, "force", x -> right(rect_grid, x) && middley(rect_grid, x)
        )
    else
        addnodeset!(
            truss_grid.grid,
            "force",
            x -> right(rect_grid, x) && middley(rect_grid, x) && middlez(rect_grid, x),
        )
    end

    # * Create displacement field u
    dh = DofHandler(truss_grid.grid)
    ip = Lagrange{RefLine,1}()
    add!(dh, :u, ip^dim)
    close!(dh)

    ch = ConstraintHandler(T, dh)
    for i in 1:dim
        dbc = Dirichlet(
            :u,
            getnodeset(truss_grid.grid, get_fixities_node_set_name(i)),
            (x, t) -> zeros(T, 1),
            [i],
        )
        add!(ch, dbc)
    end
    close!(ch)
    # update the DBC to current time
    t = T(0)
    update!(ch, t)

    metadata = Metadata(dh)

    loadset = getnodeset(truss_grid.grid, "force")
    length(loadset) == 1 || throw(
        ArgumentError(
            "PointLoadCantileverTruss: expected exactly one midpoint load node, found $(length(loadset)).",
        ),
    )
    ploads = Dict{Int,SVector{dim,T}}()
    for node_id in loadset
        # Positive `force` points downward along -y, matching the docstring
        # and the continuum `PointLoadCantilever` convention.
        f = zeros(T, dim)
        f[2] = -T(force)
        ploads[node_id] = SVector{dim,T}(f)
    end

    return TrussProblem(truss_grid, mats, ch, ploads, metadata)
end
