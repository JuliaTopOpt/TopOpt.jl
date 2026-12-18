function extract_nodes(file, (::Type{TF})=Float64, (::Type{TI})=Int) where {TF,TI}
    line = next_data_line(file)
    line === nothing && throw(ArgumentError("Missing data row in *Node section."))
    _is_heading(line) &&
        throw(ArgumentError("Empty *Node section before heading $(repr(line))."))

    fields = _split_fields(line)
    length(fields) in (3, 4) || throw(
        ArgumentError(
            "Malformed *Node row $(repr(line)): expected node index and 2 or 3 coordinates.",
        ),
    )
    first_node_idx = parse_index(TI, fields[1], "node index in *Node section")
    first_node_idx == one(TI) ||
        throw(ArgumentError("First node index is not 1 (got $first_node_idx)."))
    if length(fields) == 3
        first_coords = (parse_number(TF, fields[2]), parse_number(TF, fields[3]))
        node_coords = NTuple{2,TF}[first_coords]
    else
        first_coords = (
            parse_number(TF, fields[2]),
            parse_number(TF, fields[3]),
            parse_number(TF, fields[4]),
        )
        node_coords = NTuple{3,TF}[first_coords]
    end
    nextline = _extract_nodes!(node_coords, file, one(TI), TF)
    return node_coords, nextline
end

function _extract_nodes!(
    node_coords::AbstractVector, file, prev_node_idx::TI, ::Type{TF}
) where {TI,TF}
    N = length(first(node_coords))
    nextline = consume_section(file) do line
        fields = _split_fields(line)
        length(fields) == N + 1 || throw(
            ArgumentError(
                "Malformed *Node row $(repr(line)): expected a node index and $N coordinates.",
            ),
        )
        node_idx = parse_index(TI, fields[1], "node index in *Node section")
        expected = prev_node_idx + one(TI)
        node_idx == expected || throw(
            ArgumentError(
                "Node indices are not consecutive: expected $expected, got $node_idx (row: $(repr(line))).",
            ),
        )
        coords = ntuple(i -> parse_number(TF, fields[i + 1]), N)
        push!(node_coords, coords)
        return prev_node_idx = node_idx
    end
    return nextline
end
