function extract_nodedbcs!(node_dbcs::Dict{String,Vector{Tuple{TI,TF}}}, file) where {TI,TF}
    return consume_section(file) do line
        fields = filter(f -> !isempty(f), _split_fields(line))
        length(fields) in (2, 3, 4) || throw(
            ArgumentError(
                "Malformed *BOUNDARY row $(repr(line)): expected `<node_set>, <dof>[, <last_dof>[, <value>]]`.",
            ),
        )
        nodesetname = fields[1]
        dof1 = parse_index(TI, fields[2], "dof in *BOUNDARY section")
        dof1 >= one(TI) ||
            throw(ArgumentError("*BOUNDARY dof must be positive; got $dof1."))
        dof2 = if length(fields) >= 3
            parse_index(TI, fields[3], "last dof in *BOUNDARY section")
        else
            dof1
        end
        dof2 >= dof1 || throw(
            ArgumentError(
                "*BOUNDARY dof range is reversed: first dof $dof1 > last dof $dof2."
            ),
        )
        val = length(fields) == 4 ? parse_number(TF, fields[4]) : zero(TF)
        entry = get!(node_dbcs, nodesetname, Tuple{TI,TF}[])
        for dof in dof1:dof2
            push!(entry, (dof, val))
        end
        return nothing
    end
end
