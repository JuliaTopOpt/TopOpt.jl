"""
    extract_set!(sets, setname, file, offset=0; generated=false)

Extract a node/element set definition from an INP file. With `generated=true`
(the `*Nset/*Elset, ..., generate` construct), the single data row
`<first>, <last>[, <increment>]` is expanded into the full (inclusive) range,
with element indices shifted by `offset` (1-based conversion). Without
`generate`, plain indices and named references to previously defined sets are
collected.
"""
function _parse_set_line!(
    sets::Dict{String,TV}, setname::AbstractString, line::AbstractString, ::Type{TI}, offset
) where {TI,TV<:AbstractVector{TI}}
    fields = filter(f -> !isempty(f), _split_fields(line))
    isempty(fields) && return nothing
    for field in fields
        if occursin(r"^[-+]?\d+$", field)
            value = parse(TI, field) - offset
            value > zero(TI) || throw(
                ArgumentError(
                    "Set $(repr(setname)) contains non-positive index $value after offset conversion.",
                ),
            )
            push!(sets[setname], value)
        else
            subsetname = field
            if haskey(sets, subsetname)
                append!(sets[setname], sets[subsetname])
            else
                throw(
                    ArgumentError(
                        "INP set \"$subsetname\" references a set that has not " *
                        "been defined yet (forward references are not supported).",
                    ),
                )
            end
        end
    end
    return nothing
end

function extract_set!(
    sets::Dict{String,TV}, setname::AbstractString, file, offset=0; generated::Bool=false
) where {TI,TV<:AbstractVector{TI}}
    sets[setname] = TI[]

    if generated
        line = next_data_line(file)
        if line === nothing || _is_heading(line)
            return line
        end
        fields = filter(f -> !isempty(f), _split_fields(line))
        length(fields) in (2, 3) || throw(
            ArgumentError(
                "Malformed generated set row $(repr(line)): expected `<first>, <last>[, <increment>]`.",
            ),
        )
        first = parse_index(TI, fields[1], "set start index")
        last = parse_index(TI, fields[2], "set end index")
        inc = length(fields) == 3 ? parse_index(TI, fields[3], "set increment") : one(TI)
        first <= last || throw(
            ArgumentError(
                "Generated set $(repr(setname)) has start index $first greater than end index $last.",
            ),
        )
        inc > zero(TI) || throw(
            ArgumentError(
                "Generated set $(repr(setname)) must have a positive increment; got $inc.",
            ),
        )
        values = collect(first:inc:last) .- offset
        all(>(zero(TI)), values) || throw(
            ArgumentError(
                "Generated set $(repr(setname)) contains non-positive index after offset conversion: $values.",
            ),
        )
        append!(sets[setname], values)
        # Return the following section heading (or nothing at EOF).
        return eof(file) ? nothing : _normalize_line(readline(file))
    end

    nextline = consume_section(file) do line
        return _parse_set_line!(sets, setname, line, TI, offset)
    end
    return nextline
end
