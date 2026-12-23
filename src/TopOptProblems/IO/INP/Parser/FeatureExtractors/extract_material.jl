function extract_density!(file, (::Type{TF})=Float64) where {TF}
    line = next_data_line(file)
    line === nothing && throw(ArgumentError("*DENSITY section is missing a data row."))
    _is_heading(line) && throw(
        ArgumentError("*DENSITY section has no data row before heading $(repr(line)).")
    )
    fields = filter(f -> !isempty(f), _split_fields(line))
    isempty(fields) && throw(ArgumentError("*DENSITY data row is empty."))
    density = parse_number(TF, fields[1])
    nextline = eof(file) ? nothing : _normalize_line(readline(file))
    return density, nextline
end

function extract_material(file, (::Type{TF})=Float64) where {TF}
    density = nothing
    pending = nothing
    while true
        line = pending === nothing ? next_data_line(file) : pending
        pending = nothing
        line === nothing &&
            throw(ArgumentError("Expected *ELASTIC section in material definition."))
        _is_heading(line) || throw(
            ArgumentError(
                "Expected a material subheading in *MATERIAL section, got $(repr(line)).",
            ),
        )
        keyword, _ = parse_heading(line)
        if keyword == "elastic"
            break
        elseif keyword == "density"
            density, pending = extract_density!(file)
        else
            throw(
                ArgumentError(
                    "Unsupported material subheading $(repr(line)) before *ELASTIC."
                ),
            )
        end
    end

    data = next_data_line(file)
    data === nothing && throw(
        ArgumentError("*ELASTIC section is missing Young's modulus and Poisson ratio.")
    )
    _is_heading(data) && throw(
        ArgumentError("*ELASTIC section has no data row before heading $(repr(data)).")
    )
    fields = filter(f -> !isempty(f), _split_fields(data))
    length(fields) >= 2 || throw(
        ArgumentError(
            "Malformed *ELASTIC data row $(repr(data)): expected Young's modulus and Poisson ratio.",
        ),
    )
    E = parse_number(TF, fields[1])
    mu = parse_number(TF, fields[2])
    nextline = eof(file) ? nothing : _normalize_line(readline(file))
    return E, mu, density, nextline
end
