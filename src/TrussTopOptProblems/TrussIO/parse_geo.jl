# FileIO.add_format(format"GEO", "TrussGEO", [".geo"])

function _geo_next_line(io::IO, context::AbstractString)
    while !eof(io)
        line = strip(chomp(readline(io)))
        (isempty(line) || startswith(line, "#") || startswith(line, "//")) && continue
        return line
    end
    return throw(
        ArgumentError("load_truss_geo: unexpected end of file while reading $context.")
    )
end

function _geo_float(s::AbstractString, context::AbstractString)
    cleaned = replace(strip(s), r"[dD]" => "e")
    try
        return parse(Float64, cleaned)
    catch err
        throw(
            ArgumentError(
                "load_truss_geo: invalid number $(repr(s)) in $context: $(sprint(showerror, err))",
            ),
        )
    end
end

function _geo_int(s::AbstractString, context::AbstractString)
    cleaned = strip(s)
    occursin(r"^[-+]?\d+$", cleaned) ||
        throw(ArgumentError("load_truss_geo: invalid integer $(repr(s)) in $context."))
    return parse(Int, cleaned)
end

"""
    load_truss_geo(path)
    load_truss_geo(io::IO)

Load truss geometry from a .geo file (2D or 3D). Returns `(node_points,
elements, fixities, load_cases)`.
"""
function load_truss_geo(filepath::AbstractString)
    open(filepath) do io
        return load_truss_geo(io)
    end
end

function load_truss_geo(io::IO)
    iT = Int
    T = Float64

    name = _geo_next_line(io, "geometry name")
    counts_line = _geo_next_line(io, "node/element counts")
    counts = split(counts_line)
    length(counts) == 2 || throw(
        ArgumentError(
            "load_truss_geo: expected two integers `nnodes nelements`, got $(repr(counts_line)).",
        ),
    )
    nnodes = _geo_int(counts[1], "node count")
    nelements = _geo_int(counts[2], "element count")
    nnodes > 0 || throw(ArgumentError("load_truss_geo: node count must be positive."))
    nelements > 0 || throw(ArgumentError("load_truss_geo: element count must be positive."))

    raw_nodes = Tuple{Int,Vector{Float64}}[]
    ndim = 0
    for i in 1:nnodes
        strs = split(_geo_next_line(io, "node $i"))
        node_id = _geo_int(strs[1], "node id")
        node_id == i ||
            throw(ArgumentError("load_truss_geo: expected node id $i, got $node_id."))
        point = [_geo_float(s, "node $i coordinates") for s in strs[2:end]]
        if i == 1
            ndim = length(point)
            ndim in (2, 3) || throw(
                ArgumentError(
                    "load_truss_geo: expected 2- or 3-dimensional node coordinates, got $ndim.",
                ),
            )
        elseif length(point) != ndim
            throw(
                DimensionMismatch(
                    "load_truss_geo: node $i has $(length(point)) coordinates; expected $ndim.",
                ),
            )
        end
        push!(raw_nodes, (node_id, point))
    end
    node_points = _build_geo_nodes(Val(ndim), raw_nodes)

    elements = Dict{iT,Tuple{iT,iT}}()
    for i in 1:nelements
        strs = split(_geo_next_line(io, "element $i"))
        length(strs) == 3 || throw(
            ArgumentError(
                "load_truss_geo: expected element row `<id> <node1> <node2>`, got $(join(strs, ' ')).",
            ),
        )
        elem_id = _geo_int(strs[1], "element id")
        elem_id == i ||
            throw(ArgumentError("load_truss_geo: expected element id $i, got $elem_id."))
        n1 = _geo_int(strs[2], "element node id")
        n2 = _geo_int(strs[3], "element node id")
        1 <= n1 <= nnodes && 1 <= n2 <= nnodes || throw(
            ArgumentError(
                "load_truss_geo: element $i references nodes ($n1, $n2) outside 1:$nnodes.",
            ),
        )
        n1 != n2 ||
            throw(ArgumentError("load_truss_geo: element $i connects node $n1 to itself."))
        elements[elem_id] = (n1, n2)
    end

    nloadcases = _geo_int(_geo_next_line(io, "load case count"), "load case count")
    nloadcases >= 1 ||
        throw(ArgumentError("load_truss_geo: load case count must be positive."))
    load_cases = Dict{Int,Dict{iT,SVector{ndim,T}}}()
    for lc_ind in 1:nloadcases
        nloaded_nodes = _geo_int(
            _geo_next_line(io, "loaded node count for load case $lc_ind"),
            "loaded node count",
        )
        nloaded_nodes >= 0 ||
            throw(ArgumentError("load_truss_geo: loaded node count must be non-negative."))
        loads = Dict{iT,SVector{ndim,T}}()
        for pl in 1:nloaded_nodes
            strs = split(_geo_next_line(io, "load $pl of load case $lc_ind"))
            length(strs) == ndim + 1 || throw(
                DimensionMismatch(
                    "load_truss_geo: load row for node expects $ndim components, got $(length(strs) - 1).",
                ),
            )
            node_id = _geo_int(strs[1], "loaded node id")
            1 <= node_id <= nnodes || throw(
                ArgumentError("load_truss_geo: load node $node_id is outside 1:$nnodes."),
            )
            load = SVector{ndim,T}(map(s -> _geo_float(s, "load components"), strs[2:end]))
            loads[node_id] = load
        end
        load_cases[lc_ind] = loads
    end

    nfixities = _geo_int(_geo_next_line(io, "fixity count"), "fixity count")
    nfixities >= 0 ||
        throw(ArgumentError("load_truss_geo: fixity count must be non-negative."))
    fixities = Dict{iT,SVector{ndim,Bool}}()
    for i in 1:nfixities
        strs = split(_geo_next_line(io, "fixity $i"))
        length(strs) == ndim + 1 || throw(
            DimensionMismatch(
                "load_truss_geo: fixity row expects $ndim entries, got $(length(strs) - 1).",
            ),
        )
        node_id = _geo_int(strs[1], "fixity node id")
        1 <= node_id <= nnodes || throw(
            ArgumentError("load_truss_geo: fixity node $node_id is outside 1:$nnodes.")
        )
        flags = Bool[]
        for s in strs[2:end]
            flag = _geo_int(s, "fixity flag")
            flag in (0, 1) || throw(
                ArgumentError("load_truss_geo: fixity flag must be 0 or 1, got $flag.")
            )
            push!(flags, !Bool(flag))
        end
        fixities[node_id] = SVector{ndim,Bool}(flags)
    end

    return node_points, elements, fixities, load_cases
end

function _build_geo_nodes(
    ::Val{ndim}, raw_nodes::Vector{Tuple{Int,Vector{Float64}}}
) where {ndim}
    T = Float64
    node_points = Dict{Int,SVector{ndim,T}}()
    for (node_id, point) in raw_nodes
        node_points[node_id] = SVector{ndim,T}(ntuple(i -> point[i], ndim))
    end
    return node_points
end
