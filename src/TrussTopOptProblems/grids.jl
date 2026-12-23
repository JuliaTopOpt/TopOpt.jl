using ..TopOpt.TopOptProblems: AbstractGrid
const Vec = Ferrite.Vec

"""
    TrussGrid(node_points, elements; crosssecs=TrussFEACrossSec(1.0))
    TrussGrid(node_points::Dict, elements::Dict; crosssecs=...)

Ferrite grid for truss problems, built from node coordinates and element
connectivity. The matrix form takes `xdim × nnodes` node coordinates and
`2 × nelements` connectivity; the dictionary form requires contiguous 1-based
keys `1:nnodes` and `1:nelements`. `crosssecs` is either one cross section or
one per element (length validated against the element count).
"""
struct TrussGrid{xdim,T,N,M,TG<:Ferrite.Grid{xdim,<:Ferrite.AbstractCell,T}} <:
       AbstractGrid{xdim,T}
    grid::TG
    crosssecs::Vector{TrussFEACrossSec{T}}
end

function TrussGrid(
    grid::Ferrite.Grid{xdim,C,T}, crosssecs::Vector{TrussFEACrossSec{T}}
) where {xdim,C,T}
    ncells = getncells(grid)
    ncells > 0 ||
        throw(ArgumentError("TrussGrid: cannot construct a truss grid with no cells."))
    length(crosssecs) == ncells || throw(
        DimensionMismatch(
            "TrussGrid: expected $ncells cross sections, got $(length(crosssecs))"
        ),
    )
    cell = first(grid.cells)
    N = Ferrite.nnodes(cell)
    M = Ferrite.nfacets(cell)
    return TrussGrid{xdim,T,N,M,typeof(grid)}(grid, crosssecs)
end
# nels::NTuple{dim, Int} # num of elements in x,y,z direction in the ground mesh, not applicable to truss
# sizes::NTuple{dim, T}  # length of the ground mesh in x,y,z direction, not applicaiton to truss
# corners::NTuple{2, Vec{dim, T}} # corner of the ground mesh

nnodespercell(::TrussGrid{xdim,T,N,M}) where {xdim,T,N,M} = N
nfacespercell(::TrussGrid{xdim,T,N,M}) where {xdim,T,N,M} = M
nnodes(cell::Ferrite.AbstractCell) = Ferrite.nnodes(cell)
Ferrite.getncells(tg::TrussGrid) = Ferrite.getncells(tg.grid)

function _validate_truss_crosssecs(crosssecs, ncells::Int, ::Type{T}) where {T}
    if crosssecs isa AbstractVector
        length(crosssecs) == ncells || throw(
            DimensionMismatch(
                "TrussGrid: expected $ncells cross sections, got $(length(crosssecs))"
            ),
        )
        return convert(Vector{TrussFEACrossSec{T}}, crosssecs)
    elseif crosssecs isa TrussFEACrossSec
        return [convert(TrussFEACrossSec{T}, crosssecs) for _ in 1:ncells]
    else
        throw(
            ArgumentError(
                "TrussGrid: crosssecs must be a TrussFEACrossSec or a Vector of TrussFEACrossSec, got $(typeof(crosssecs)).",
            ),
        )
    end
end

function TrussGrid(
    node_points::Matrix{T}, elements::Matrix{iT}; crosssecs=TrussFEACrossSec{T}(1.0)
) where {T,iT}
    grid = _LinearTrussGrid(node_points, elements)
    ncells = getncells(grid)
    crosssecs = _validate_truss_crosssecs(crosssecs, ncells, T)
    return TrussGrid(grid, crosssecs)
end

function TrussGrid(
    node_points::Dict{iT,SVector{xdim,T}},
    elements::Dict{iT,Tuple{iT,iT}};
    crosssecs=TrussFEACrossSec{T}(1.0),
) where {xdim,T,iT}
    grid = _LinearTrussGrid(node_points, elements)
    ncells = getncells(grid)
    crosssecs = _validate_truss_crosssecs(crosssecs, ncells, T)
    return TrussGrid(grid, crosssecs)
end

function _LinearTrussGrid(node_points::Matrix{T}, elements::Matrix{iT}) where {T,iT}
    xdim, n_nodes = size(node_points)
    nconnect, n_elems = size(elements)

    # * Generate cells, Line2d or Line3d
    xdim ∈ (2, 3) || throw(
        ArgumentError("_LinearTrussGrid: expected 2D or 3D truss, got $xdim dimensions")
    )
    n_nodes > 0 || throw(
        ArgumentError("_LinearTrussGrid: node_points must contain at least one node.")
    )
    n_elems > 0 || throw(
        ArgumentError("_LinearTrussGrid: elements must contain at least one element.")
    )
    nconnect == 2 || throw(
        ArgumentError(
            "_LinearTrussGrid: expected 2-node elements, got $nconnect nodes per element",
        ),
    )
    for e_ind in 1:n_elems
        a, b = elements[1, e_ind], elements[2, e_ind]
        1 <= a <= n_nodes && 1 <= b <= n_nodes || throw(
            ArgumentError(
                "_LinearTrussGrid: element $e_ind references node indices ($a, $b) outside 1:$n_nodes.",
            ),
        )
        a != b || throw(
            ArgumentError("_LinearTrussGrid: element $e_ind connects node $a to itself."),
        )
    end
    CellType = Line
    cells = Vector{CellType}(undef, n_elems)
    for e_ind in 1:n_elems
        cells[e_ind] = CellType((elements[1, e_ind], elements[2, e_ind]))
    end

    # * Generate nodes
    nodes = Vector{Node{xdim,T}}(undef, n_nodes)
    if xdim == 2
        for n_id in 1:n_nodes
            nodes[n_id] = Node((node_points[1, n_id], node_points[2, n_id]))
        end
    else
        for n_id in 1:n_nodes
            nodes[n_id] = Node((
                node_points[1, n_id], node_points[2, n_id], node_points[3, n_id]
            ))
        end
    end

    return Grid(cells, nodes)
end

function _LinearTrussGrid(
    node_points::Dict{iT,SVector{xdim,T}}, elements::Dict{iT,Tuple{iT,iT}}
) where {xdim,T,iT}
    n_nodes = length(node_points)
    n_elems = length(elements)

    # * Generate cells, Line2d or Line3d
    xdim ∈ (2, 3) || throw(
        ArgumentError("_LinearTrussGrid: expected 2D or 3D truss, got $xdim dimensions")
    )
    n_nodes > 0 || throw(
        ArgumentError("_LinearTrussGrid: node_points must contain at least one node.")
    )
    n_elems > 0 || throw(
        ArgumentError("_LinearTrussGrid: elements must contain at least one element.")
    )
    Set(keys(node_points)) == Set(1:n_nodes) || throw(
        ArgumentError("_LinearTrussGrid: node_points keys must be exactly 1:$n_nodes.")
    )
    Set(keys(elements)) == Set(1:n_elems) ||
        throw(ArgumentError("_LinearTrussGrid: elements keys must be exactly 1:$n_elems."))
    for (e_ind, element) in elements
        a, b = element
        1 <= a <= n_nodes && 1 <= b <= n_nodes || throw(
            ArgumentError(
                "_LinearTrussGrid: element $e_ind references node indices ($a, $b) outside 1:$n_nodes.",
            ),
        )
        a != b || throw(
            ArgumentError("_LinearTrussGrid: element $e_ind connects node $a to itself."),
        )
    end
    CellType = Line
    cells = Vector{CellType}(undef, n_elems)
    for (e_ind, element) in elements
        cells[e_ind] = CellType((element...,))
    end

    # * Generate nodes
    nodes = Vector{Node{xdim,T}}(undef, n_nodes)
    for (n_id, node_point) in node_points
        nodes[n_id] = Node((node_point...,))
    end

    return Grid(cells, nodes)
end

################################

function Base.show(io::Base.IO, mime::MIME"text/plain", tg::TrussGrid)
    println(io, "TrussGrid:")
    print(io, "\t-")
    print(
        io,
        " $(typeof(tg.grid)) with $(getncells(tg.grid)) $(extra_celltypes[eltype(tg.grid.cells)]) cells and $(getnnodes(tg.grid)) nodes",
    )
    return println(io, "")
end

const extra_celltypes = Dict{DataType,String}(Line => "Line")
