module Parser

using Ferrite, SparseArrays

export extract_inp, InpContent

"""
```
struct InpContent{dim, TF, N, TI}
    node_coords::Vector{NTuple{dim,TF}}
    celltype::String
    cells::Vector{NTuple{N,TI}}
    nodesets::Dict{String,Vector{TI}}
    cellsets::Dict{String,Vector{TI}}
    E::TF
    ν::TF
    density::TF
    nodedbcs::Dict{String, Vector{Tuple{TI,TF}}}
    cloads::Dict{Int, Vector{TF}}
    facesets::Dict{String, Vector{Tuple{TI,TI}}}
    dloads::Dict{String, TF}
end
```

- `node_coords`: a vector of node coordinates.
- `celltype`: a cell type code in the INP convention 
- `cells`: a vector of cell connectivities
- `nodesets`: a dictionary mapping a node set name to a vector of node indices
- `cellsets`: a dictionary mapping a cell set name to a vector of cell indices
- `E`: Young's modulus
- `ν`: Poisson ratio
- `density`: physical density of the material
- `nodedbcs`: a dictionary mapping a node set name to a vector of tuples of type `Tuple{Int, Float64}` specifying a Dirichlet boundary condition on that node set. Each tuple in the vector specifies the local index of a constrained degree of freedom and its fixed value. A 3-dimensional field has 3 degrees of freedom per node for example. So the index can be 1, 2 or 3.
- `cloads`: a dictionary mapping a node index to a load vector on that node.
- `facesets`: a dictionary mapping a face set name to a vector of `Tuple{Int,Int}` tuples where each tuple is a face index. The first integer is the cell index where the face is and the second integer is the local face index in the cell according to the VTK convention.
- `dloads`: a dictionary of distributed loads mapping face set names to a normal traction load value.
"""
struct InpContent{dim,TF,N,TI}
    node_coords::Vector{NTuple{dim,TF}}
    celltype::String
    cells::Vector{NTuple{N,TI}}
    nodesets::Dict{String,Vector{TI}}
    cellsets::Dict{String,Vector{TI}}
    E::TF
    ν::TF
    density::TF
    nodedbcs::Dict{String,Vector{Tuple{TI,TF}}}
    cloads::Dict{Int,Vector{TF}}
    facesets::Dict{String,Vector{Tuple{TI,TI}}}
    dloads::Dict{String,TF}
end

const stopping_pattern = r"^\*[^\*]"
const NUMBER_PATTERN = "[-+]?(?:(?:\\d+(?:\\.\\d*)?)|(?:\\.\\d+))(?:[eEdD][-+]?\\d+)?"

_normalize_line(line::AbstractString) = strip(chomp(line))
_is_comment(line::AbstractString) = startswith(line, "**") || startswith(line, "#")
_is_heading(line::AbstractString) = startswith(line, "*") && !_is_comment(line)

function parse_number(::Type{T}, s::AbstractString) where {T}
    cleaned = replace(strip(s), r"[dD]" => "e")
    try
        return parse(T, cleaned)
    catch err
        throw(
            ArgumentError(
                "Invalid numeric value $(repr(s)) for type $T: $(sprint(showerror, err))"
            ),
        )
    end
end

function parse_index(::Type{TI}, s::AbstractString, context::AbstractString) where {TI}
    cleaned = strip(s)
    occursin(r"^[-+]?\d+$", cleaned) ||
        throw(ArgumentError("Invalid $context $(repr(s)); expected an integer."))
    return parse(TI, cleaned)
end

function _split_fields(line::AbstractString)
    fields = [strip(f) for f in split(_normalize_line(line), ',')]
    while !isempty(fields) && isempty(last(fields))
        pop!(fields)
    end
    return fields
end

"""
    next_data_line(file) -> Union{String,Nothing}

Read the next non-blank, non-comment line from `file` (normalized of CR/LF and
surrounding whitespace), or `nothing` at end-of-file. Heading lines are
returned unchanged so callers can detect a missing data row or hand them back.
"""
function next_data_line(file)
    while !eof(file)
        line = _normalize_line(readline(file))
        isempty(line) && continue
        _is_comment(line) && continue
        return line
    end
    return nothing
end

"""
    parse_heading(line) -> (keyword, params)

Parse an INP keyword line into its lowercase keyword and a dictionary of
uppercase parameter names to values (bare flags map to `""`). Keyword matching
is case-insensitive and whitespace around commas/values is ignored.
"""
function parse_heading(line::AbstractString)
    parts = split(_normalize_line(line), ',')
    keyword = lowercase(strip(strip(parts[1]), '*'))
    params = Dict{String,String}()
    for part in parts[2:end]
        p = strip(part)
        isempty(p) && continue
        if occursin('=', p)
            k, v = split(p, '='; limit=2)
            params[uppercase(strip(k))] = replace(strip(v), r"^[\"']|[\"']$" => "")
        else
            params[uppercase(p)] = ""
        end
    end
    return keyword, params
end

"""
    consume_section(f, file) -> Union{String,Nothing}

Read lines from `file` until a section-heading line is found, calling `f(line)`
for every data line in between. Blank lines and `**` comments are skipped and
CRLF endings/whitespace are stripped. Returns the normalized stopping heading
so the caller can dispatch on it, or `nothing` at end-of-file.
"""
function consume_section(process::F, file) where {F}
    while !eof(file)
        line = _normalize_line(readline(file))
        isempty(line) && continue
        _is_comment(line) && continue
        if _is_heading(line)
            return line
        end
        process(line)
    end
    return nothing
end

# Import
include(joinpath("FeatureExtractors", "extract_cells.jl"))
include(joinpath("FeatureExtractors", "extract_cload.jl"))
include(joinpath("FeatureExtractors", "extract_dbcs.jl"))
include(joinpath("FeatureExtractors", "extract_dload.jl"))
include(joinpath("FeatureExtractors", "extract_material.jl"))
include(joinpath("FeatureExtractors", "extract_nodes.jl"))
include(joinpath("FeatureExtractors", "extract_set.jl"))
include(joinpath("inp_to_ferrite.jl"))

function _extract_inp(file)
    node_coords = nothing
    celltype = nothing
    cells = nothing
    offset = 0
    nodesets = Dict{String,Vector{Int}}()
    cellsets = Dict{String,Vector{Int}}()
    E = nothing
    mu = nothing
    nodedbcs = Dict{String,Vector{Tuple{Int,Float64}}}()
    cloads = Dict{Int,Vector{Float64}}()
    facesets = Dict{String,Vector{Tuple{Int,Int}}}()
    dloads = Dict{String,Float64}()
    density = 0.0

    line = nothing
    dim = 0
    while !eof(file)
        if line === nothing
            raw = _normalize_line(readline(file))
            (isempty(raw) || _is_comment(raw)) && continue
            if !_is_heading(raw)
                continue
            end
            line = raw
        end
        if !_is_heading(line)
            line = nothing
            continue
        end
        keyword, params = parse_heading(line)

        if keyword == "node"
            node_coords === nothing ||
                throw(ArgumentError("Multiple *Node sections are not supported."))
            node_coords, line = extract_nodes(file)
            dim = length(first(node_coords))
            nset = get(params, "NSET", nothing)
            if nset !== nothing && !isempty(nset)
                nodesets[nset] = collect(1:length(node_coords))
            end
            continue
        elseif keyword == "element"
            block_type_raw = get(params, "TYPE", nothing)
            block_type_raw === nothing &&
                throw(ArgumentError("*Element heading is missing a TYPE=... parameter."))
            block_type = uppercase(strip(block_type_raw))
            elset = get(params, "ELSET", nothing)
            block_cells, block_offset, line = extract_cells(file)
            if celltype === nothing
                celltype = block_type
                offset = block_offset
                cells = block_cells
                start_idx = 1
            else
                block_type == celltype || throw(
                    ArgumentError(
                        "Mixed *Element cell types are not supported: encountered $block_type after $celltype.",
                    ),
                )
                cells === nothing &&
                    throw(ArgumentError("*Element block encountered without cell storage."))
                expected_first = offset + length(cells) + 1
                actual_first = block_offset + 1
                actual_first == expected_first || throw(
                    ArgumentError(
                        "Element blocks must use consecutive cell indices: expected block to start at $expected_first, got $actual_first.",
                    ),
                )
                length(block_cells) == 0 && throw(
                    ArgumentError("*Element block for $block_type contains no cells.")
                )
                start_idx = length(cells) + 1
                append!(cells, block_cells)
            end
            if elset !== nothing && !isempty(elset)
                indices = collect(start_idx:length(cells))
                if haskey(cellsets, elset)
                    append!(cellsets[elset], indices)
                else
                    cellsets[elset] = indices
                end
            end
            continue
        elseif keyword == "nset"
            nodesetname = get(params, "NSET", nothing)
            (nodesetname === nothing || isempty(nodesetname)) &&
                throw(ArgumentError("*NSET heading is missing an NSET=... parameter."))
            generated = haskey(params, "GENERATE")
            line = extract_set!(nodesets, nodesetname, file; generated=generated)
            continue
        elseif keyword == "elset"
            cellsetname = get(params, "ELSET", nothing)
            (cellsetname === nothing || isempty(cellsetname)) &&
                throw(ArgumentError("*ELSET heading is missing an ELSET=... parameter."))
            generated = haskey(params, "GENERATE")
            line = extract_set!(cellsets, cellsetname, file, offset; generated=generated)
            continue
        elseif keyword == "material"
            E, mu, mat_density, line = extract_material(file)
            mat_density !== nothing && (density = mat_density)
            continue
        elseif keyword == "density"
            density, line = extract_density!(file)
            continue
        elseif keyword == "boundary"
            line = extract_nodedbcs!(nodedbcs, file)
            continue
        elseif keyword == "cload"
            line = extract_cload!(cloads, file, Val{dim})
            continue
        elseif keyword == "dload"
            line = extract_dload!(dloads, facesets, file, Val{dim}, offset)
            continue
        else
            line = nothing
        end
    end

    node_coords === nothing && throw(ArgumentError("INP file missing *Node section"))
    celltype === nothing && throw(ArgumentError("INP file missing *Element section"))
    cells === nothing && throw(ArgumentError("INP file missing *Element section"))
    E === nothing && throw(ArgumentError("INP file missing *Material section"))
    mu === nothing && throw(ArgumentError("INP file missing *Material section"))
    dim == 0 &&
        throw(ArgumentError("INP file missing *Node section (cannot determine dimension)"))
    if !isempty(cells)
        max_node = maximum(maximum(c) for c in cells)
        max_node <= length(node_coords) || throw(
            ArgumentError(
                "Element connectivity references node $max_node but the file defines only $(length(node_coords)) nodes.",
            ),
        )
    end

    return InpContent(
        node_coords,
        celltype,
        cells,
        nodesets,
        cellsets,
        E,
        mu,
        density,
        nodedbcs,
        cloads,
        facesets,
        dloads,
    )
end

"""
    extract_inp(filepath_or_io) -> InpContent

Parse an Abaqus/CalculiX INP file from a path or an open IO stream. When a
path is given the file is always closed, including on parse errors.
"""
function extract_inp(filepath::AbstractString)
    file = open(filepath, "r")
    try
        return _extract_inp(file)
    finally
        close(file)
    end
end
function extract_inp(file::IO)
    return _extract_inp(file)
end

end
