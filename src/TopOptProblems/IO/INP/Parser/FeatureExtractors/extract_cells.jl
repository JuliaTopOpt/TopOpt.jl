function extract_cells(file, (::Type{TI})=Int) where {TI}
    line = next_data_line(file)
    line === nothing && throw(ArgumentError("Missing data row in *Element section."))
    _is_heading(line) &&
        throw(ArgumentError("Empty *Element section before heading $(repr(line))."))
    fields = _split_fields(line)
    length(fields) >= 2 || throw(
        ArgumentError(
            "Malformed *Element row $(repr(line)): expected a cell index and node indices.",
        ),
    )
    first_cell_idx = parse_index(TI, fields[1], "cell index in *Element section")
    nodes = TI[]
    for field in fields[2:end]
        isempty(field) && continue
        push!(nodes, parse_index(TI, field, "node index in *Element section"))
    end
    isempty(nodes) &&
        throw(ArgumentError("Cell $first_cell_idx in *Element section has no nodes."))
    all(>(0), nodes) || throw(
        ArgumentError("Cell $first_cell_idx contains a non-positive node index: $nodes."),
    )
    cells = [Tuple(nodes)]

    nextline = _extract_cells!(cells, file, first_cell_idx)
    return cells, first_cell_idx - one(TI), nextline
end

function _extract_cells!(
    cells::AbstractVector{NTuple{nnodes,TI}}, file, prev_cell_idx::TI
) where {nnodes,TI}
    nextline = consume_section(file) do line
        fields = _split_fields(line)
        length(fields) >= 2 || throw(
            ArgumentError(
                "Malformed *Element row $(repr(line)): expected a cell index and node indices.",
            ),
        )
        cell_idx = parse_index(TI, fields[1], "cell index in *Element section")
        expected = prev_cell_idx + one(TI)
        cell_idx == expected || throw(
            ArgumentError(
                "Cell indices are not consecutive: expected $expected, got $cell_idx (row: $(repr(line))).",
            ),
        )
        node_fields = filter(f -> !isempty(f), fields[2:end])
        length(node_fields) == nnodes || throw(
            ArgumentError(
                "Cell $cell_idx has $(length(node_fields)) nodes; expected $nnodes."
            ),
        )
        nodes = ntuple(
            i -> parse_index(TI, node_fields[i], "node index in *Element section"), nnodes
        )
        all(>(0), nodes) || throw(
            ArgumentError("Cell $cell_idx contains a non-positive node index: $nodes.")
        )
        push!(cells, nodes)
        return prev_cell_idx = cell_idx
    end

    return nextline
end
