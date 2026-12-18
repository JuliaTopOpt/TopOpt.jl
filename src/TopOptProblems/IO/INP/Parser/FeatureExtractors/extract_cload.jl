function extract_cload!(
    cloads::Dict{TI,Vector{TF}}, file, ::Type{Val{dim}}
) where {TI,TF,dim}
    return consume_section(file) do line
        fields = filter(f -> !isempty(f), _split_fields(line))
        length(fields) == 3 || throw(
            ArgumentError(
                "Malformed *CLOAD row $(repr(line)): expected `<node>, <dof>, <load>` (node-set references are not supported).",
            ),
        )
        nodeidx = parse_index(TI, fields[1], "node index in *CLOAD section")
        dof = parse_index(Int, fields[2], "dof in *CLOAD section")
        1 <= dof <= dim ||
            throw(ArgumentError("*CLOAD dof $dof is outside the problem dimension 1:$dim."))
        load = parse_number(TF, fields[3])
        nodeidx > zero(TI) ||
            throw(ArgumentError("*CLOAD node index must be positive; got $nodeidx."))
        if haskey(cloads, nodeidx)
            cloads[nodeidx][dof] += load
        else
            cloads[nodeidx] = zeros(TF, dim)
            cloads[nodeidx][dof] = load
        end
        return nothing
    end
end
