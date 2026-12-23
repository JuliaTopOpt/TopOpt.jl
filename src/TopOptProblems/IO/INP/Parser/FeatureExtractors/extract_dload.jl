function extract_dload!(
    dloads::Dict{String,TF},
    facesets::Dict{String,Vector{Tuple{TI,TI}}},
    file,
    ::Type{Val{dim}},
    offset::TI,
) where {TI,TF,dim}
    faceset_name = "DLOAD_SET_$(length(dloads)+1)"
    facesets[faceset_name] = Tuple{TI,TI}[]

    first = true
    load = zero(TF)
    face_pattern = r"^[Pp](\d+)$"

    nextline = consume_section(file) do line
        fields = filter(f -> !isempty(f), _split_fields(line))
        length(fields) == 3 || throw(
            ArgumentError(
                "Malformed *DLOAD row $(repr(line)): expected `<element>, <P#>, <magnitude>` (element-set DLOAD rows are not supported).",
            ),
        )
        occursin(r"^[-+]?\d+$", fields[1]) || throw(
            ArgumentError(
                "Unsupported *DLOAD row $(repr(line)): DLOAD rows referencing element sets are not supported; use numeric element indices.",
            ),
        )
        cellidx = parse_index(TI, fields[1], "element index in *DLOAD section") - offset
        cellidx > zero(TI) || throw(
            ArgumentError(
                "*DLOAD element index $(fields[1]) maps to a non-positive cell index $cellidx.",
            ),
        )
        mface = match(face_pattern, fields[2])
        mface === nothing && throw(
            ArgumentError(
                "Unsupported face specification $(repr(fields[2])) in *DLOAD row $(repr(line)); expected P1, P2, ...",
            ),
        )
        faceidx = parse(TI, something(mface[1]))
        faceidx > zero(TI) ||
            throw(ArgumentError("*DLOAD face index must be positive; got $faceidx."))
        thisload = parse_number(TF, fields[3])
        if first
            load = thisload
            first = false
        elseif thisload != load
            throw(
                ArgumentError(
                    "Loads in the same *DLOAD set are not equal: expected $load, got $thisload (row: $(repr(line))).",
                ),
            )
        end
        push!(facesets[faceset_name], (cellidx, faceidx))
        return nothing
    end
    first && throw(ArgumentError("Found *DLOAD section without any load rows."))
    dloads[faceset_name] = load

    return nextline
end
