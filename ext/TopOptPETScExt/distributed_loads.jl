const _DMDA_FACE_SYMBOLS = Dict{Symbol,Tuple{Int,Int}}(
    :left => (1, 0),
    :right => (1, 1),
    :bottom => (2, 0),
    :top => (2, 1),
    :front => (3, 0),
    :back => (3, 1),
)

function _dmda_face_symbol(face::Symbol, D::Int)
    haskey(_DMDA_FACE_SYMBOLS, face) || throw(
        ArgumentError(
            "unknown DMDA boundary face $(repr(face)); expected :left, :right, :bottom, :top" *
            (D == 3 ? ", :front, or :back" : "") *
            ".",
        ),
    )
    axis, side = _DMDA_FACE_SYMBOLS[face]
    axis <= D || throw(
        ArgumentError(
            "DMDA boundary face $(repr(face)) is not available in $(D)D; valid faces are :left, :right, :bottom, :top" *
            (D == 3 ? ", :front, :back" : "") *
            ".",
        ),
    )
    return axis, side
end

function _petsc_surface_value(
    spec,
    x::NTuple{D,T},
    ndof::Int,
    ::Type{T};
    pressure::Bool=false,
    normal::NTuple{D,T}=ntuple(_ -> zero(T), Val(D)),
) where {D,T}
    if pressure
        ndof == D || throw(
            ArgumentError("pressure boundary conditions require a structural problem.")
        )
        p = spec isa Function ? spec(x) : spec
        p isa Real && isfinite(p) || throw(
            ArgumentError("boundary pressure must be a finite real value, got $(repr(p))."),
        )
        return ntuple(d -> -convert(T, p) * normal[d], Val(D))
    end
    value = spec isa Function ? spec(x) : spec
    if ndof == 1
        value isa Real || throw(
            ArgumentError(
                "thermal boundary flux must be a finite real value or a function returning one, got $(typeof(value)).",
            ),
        )
        isfinite(value) ||
            throw(ArgumentError("thermal boundary flux must be finite, got $value."))
        return (convert(T, value),)
    end
    value isa Tuple ||
        value isa AbstractVector ||
        throw(
            ArgumentError(
                "structural traction must be a $D-component tuple/vector or a function returning one, got $(typeof(value)).",
            ),
        )
    length(value) == D || throw(
        DimensionMismatch(
            "structural traction has $(length(value)) components; expected $D."
        ),
    )
    out = ntuple(d -> convert(T, value[d]), Val(D))
    all(isfinite, out) ||
        throw(ArgumentError("structural traction must be finite, got $value."))
    return out
end

function _dmda_body_value(spec, x::NTuple{D,T}, ndof::Int, ::Type{T}) where {D,T}
    value = spec isa Function ? spec(x) : spec
    if ndof == 1
        value isa Real || throw(
            ArgumentError(
                "thermal body source must be a finite real value or a function returning one, got $(typeof(value)).",
            ),
        )
        isfinite(value) ||
            throw(ArgumentError("thermal body source must be finite, got $value."))
        return (convert(T, value),)
    end
    value isa Tuple ||
        value isa AbstractVector ||
        throw(
            ArgumentError(
                "structural body force must be a $D-component tuple/vector or a function returning one, got $(typeof(value)).",
            ),
        )
    length(value) == D || throw(
        DimensionMismatch(
            "structural body force has $(length(value)) components; expected $D."
        ),
    )
    out = ntuple(d -> convert(T, value[d]), Val(D))
    all(isfinite, out) ||
        throw(ArgumentError("structural body force must be finite, got $value."))
    return out
end

function _dmda_parse_traction_specs(
    tractions, D::Int, ::Type{T}; structural::Bool
) where {T}
    tractions === nothing && return NamedTuple[]
    entries = if tractions isa NamedTuple
        (tractions,)
    elseif tractions isa Tuple && length(tractions) > 0 && tractions[1] isa NamedTuple
        tractions
    else
        tractions
    end
    parsed = NamedTuple[]
    for entry in entries
        entry isa NamedTuple || throw(
            ArgumentError(
                "traction entries must be named tuples with face and value (or pressure) fields, got $(repr(entry)).",
            ),
        )
        haskey(entry, :face) || throw(
            ArgumentError("traction entries require a face field, got $(keys(entry)).")
        )
        has_value = haskey(entry, :value)
        has_pressure = haskey(entry, :pressure)
        has_value != has_pressure || throw(
            ArgumentError(
                "traction entries must specify exactly one of value or pressure."
            ),
        )
        if has_pressure && !structural
            throw(
                ArgumentError(
                    "pressure boundary conditions are only valid for structural problems."
                ),
            )
        end
        face = entry.face
        if !(face isa Symbol || face isa Function)
            throw(
                ArgumentError(
                    "traction face must be a Symbol or predicate function, got $(typeof(face)).",
                ),
            )
        end
        if face isa Symbol
            _dmda_face_symbol(face, D)
        end
        payload = has_value ? entry.value : entry.pressure
        payload isa Function ||
            payload isa Real ||
            payload isa Tuple ||
            payload isa AbstractVector ||
            throw(
                ArgumentError(
                    "traction value must be a number, tuple/vector, or function, got $(typeof(payload)).",
                ),
            )
        push!(
            parsed,
            (;
                face,
                value=has_value ? payload : nothing,
                pressure=has_pressure ? payload : nothing,
            ),
        )
    end
    return parsed
end

function _dmda_face_matches(face, xcenter, normal, axis::Int, side::Int, D::Int)
    if face isa Symbol
        return _dmda_face_symbol(face, D) == (axis, side)
    end
    result = face(xcenter, normal)
    result isa Bool || throw(
        ArgumentError("traction face predicate must return Bool, got $(typeof(result))."),
    )
    return result
end

function _dmda_facet_shape_matrix(
    ::Type{T}, ::Val{D}, corners, axis::Int, side::Int, sizes
) where {T,D}
    nb = length(corners)
    nq = 2^(D - 1)
    values = Matrix{T}(undef, nb, nq)
    gp = -one(T) / sqrt(T(3))
    signs = [corners[a][d] == 1 ? one(T) : -one(T) for a in 1:nb, d in 1:D]
    other_axes = [d for d in 1:D if d != axis]
    q = 0
    for bits in 0:(nq - 1)
        q += 1
        ξ = ntuple(Val(D)) do d
            if d == axis
                side == 0 ? -one(T) : one(T)
            else
                pos = findfirst(==(d), other_axes)
                ((bits >> (pos - 1)) & 1) == 1 ? gp : -gp
            end
        end
        for a in 1:nb
            if corners[a][axis] != side
                values[a, q] = zero(T)
            else
                values[a, q] = prod((one(T) + signs[a, d] * ξ[d]) / T(2) for d in 1:D)
            end
        end
    end
    return values
end

function _dmda_build_cell_loads(
    ::Type{T},
    ::Val{D},
    nels::NTuple{D,Int},
    sizes::NTuple{D,T},
    owned_cells::Vector{CartesianIndex{D}},
    ndof::Int,
    body_force,
    tractions;
    structural::Bool,
) where {T,D}
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    ne = length(owned_cells)
    body_loads = [zeros(T, nb * ndof) for _ in 1:ne]
    traction_loads = [zeros(T, nb * ndof) for _ in 1:ne]
    if body_force !== nothing
        gp = -one(T) / sqrt(T(3))
        signs = [corners[a][d] == 1 ? one(T) : -one(T) for a in 1:nb, d in 1:D]
        detJ = prod(sizes) / T(2)^D
        for (e, cell) in enumerate(owned_cells)
            fe = body_loads[e]
            for bits in 0:(2 ^ D - 1)
                ξ = ntuple(d -> ((bits >> (d - 1)) & 1) == 1 ? gp : -gp, Val(D))
                x = ntuple(
                    d -> (convert(T, cell[d] - 1) + (one(T) + ξ[d]) / T(2)) * sizes[d],
                    Val(D),
                )
                force = _dmda_body_value(body_force, x, ndof, T)
                for a in 1:nb
                    N = prod((one(T) + signs[a, d] * ξ[d]) / T(2) for d in 1:D)
                    iszero(N) && continue
                    for comp in 1:ndof
                        fe[(a - 1) * ndof + comp] += N * force[comp] * detJ
                    end
                end
            end
        end
    end
    specs = _dmda_parse_traction_specs(tractions, D, T; structural)
    if !isempty(specs)
        for axis in 1:D, side in 0:1
            shape = _dmda_facet_shape_matrix(T, Val(D), corners, axis, side, sizes)
            dΓ = prod(sizes[d] for d in 1:D if d != axis) / T(2)^(D - 1)
            normal = ntuple(
                d -> d == axis ? (side == 0 ? -one(T) : one(T)) : zero(T), Val(D)
            )
            other_axes = [d for d in 1:D if d != axis]
            active_specs = [
                spec for spec in specs if
                spec.face isa Function || _dmda_face_symbol(spec.face, D) == (axis, side)
            ]
            isempty(active_specs) && continue
            gp = -one(T) / sqrt(T(3))
            for (e, cell) in enumerate(owned_cells)
                boundary = side == 0 ? cell[axis] == 1 : cell[axis] == nels[axis]
                boundary || continue
                xcenter = ntuple(Val(D)) do d
                    if d == axis
                        if side == 0
                            convert(T, cell[d] - 1) * sizes[d]
                        else
                            convert(T, cell[d]) * sizes[d]
                        end
                    else
                        (convert(T, cell[d] - 1) + one(T) / T(2)) * sizes[d]
                    end
                end
                matching = [
                    spec for spec in active_specs if
                    _dmda_face_matches(spec.face, xcenter, normal, axis, side, D)
                ]
                isempty(matching) && continue
                fe = traction_loads[e]
                for q in 1:size(shape, 2)
                    bits = q - 1
                    ξ = ntuple(Val(D)) do d
                        if d == axis
                            side == 0 ? -one(T) : one(T)
                        else
                            pos = findfirst(==(d), other_axes)
                            ((bits >> (pos - 1)) & 1) == 1 ? gp : -gp
                        end
                    end
                    x = ntuple(
                        d -> (convert(T, cell[d] - 1) + (one(T) + ξ[d]) / T(2)) * sizes[d],
                        Val(D),
                    )
                    total = zeros(T, ndof)
                    for spec in matching
                        if spec.pressure !== nothing
                            t = _petsc_surface_value(
                                spec.pressure, x, ndof, T; pressure=true, normal=normal
                            )
                        else
                            t = _petsc_surface_value(
                                spec.value, x, ndof, T; pressure=false, normal=normal
                            )
                        end
                        for comp in 1:ndof
                            total[comp] += t[comp]
                        end
                    end
                    for a in 1:nb
                        N = shape[a, q]
                        iszero(N) && continue
                        for comp in 1:ndof
                            fe[(a - 1) * ndof + comp] += N * total[comp] * dΓ
                        end
                    end
                end
            end
        end
    end
    return body_loads, traction_loads
end

function _dmda_add_distributed_loads!(
    arr, prob::PETScDMDAProblem{T,D,P}; density, penalty, xmin, stiffness_factors=nothing
) where {T,D,P}
    corners = _corner_offsets(Val(D))
    ndof = prob.dofs_per_node
    p = convert(T, penalty)
    xm = convert(T, xmin)
    for (e, cell) in enumerate(prob.owned_cells)
        body = prob.cell_body_loads[e]
        traction = prob.cell_traction_loads[e]
        (isempty(body) && isempty(traction)) && continue
        # Structural body forces follow TopOpt's SIMP self-weight scaling;
        # external tractions and thermal sources are density independent.
        px = if P !== LinearElasticity
            one(T)
        elseif stiffness_factors === nothing
            xm + (one(T) - xm) * density[e]^p
        else
            stiffness_factors[e]
        end
        for (a, off) in enumerate(corners)
            node = ntuple(d -> cell[d] + off[d], Val(D))
            for comp in 1:ndof
                prob.fixed_pred(node, comp) && continue
                idx = (a - 1) * ndof + comp
                value = px * body[idx] + traction[idx]
                iszero(value) || (arr[comp, node...] += value)
            end
        end
    end
    return arr
end

function _dmda_add_lifting!(
    arr, prob::PETScDMDAProblem{T,D,P}; density, penalty, xmin
) where {T,D,P}
    _dmda_has_inhomogeneous(prob) || return arr
    corners = _corner_offsets(Val(D))
    ndof = prob.dofs_per_node
    p = convert(T, penalty)
    xm = convert(T, xmin)
    for (e, cell) in enumerate(prob.owned_cells)
        rho = convert(T, density[e])
        px = xm + (one(T) - xm) * rho^p
        mask = prob.cell_masks[e]
        for (a, off) in enumerate(corners), comp in 1:ndof
            idx = (a - 1) * ndof + comp
            mask[idx] || continue
            node = ntuple(d -> cell[d] + off[d], Val(D))
            v = get(prob.fixed_values, (node, comp), zero(T))
            iszero(v) && continue
            for (bnode, off2) in enumerate(corners), comp2 in 1:ndof
                idx2 = (bnode - 1) * ndof + comp2
                mask[idx2] && continue
                node2 = ntuple(d -> cell[d] + off2[d], Val(D))
                arr[comp2, node2...] -= px * prob.Ke0[idx2, idx] * v
            end
        end
    end
    return arr
end

function _dmda_local_load_array(prob::PETScDMDAProblem{T,D,P}) where {T,D,P}
    lvec = PETSc.local_vec(prob.dm)
    return lvec
end

function _dmplex_parse_traction_specs(
    tractions, grid, ::Type{T}; structural::Bool
) where {T}
    tractions === nothing && return NamedTuple[]
    entries = if tractions isa NamedTuple
        (tractions,)
    elseif (tractions isa Tuple && length(tractions) > 0 && tractions[1] isa NamedTuple)
        tractions
    else
        tractions
    end
    facetsets = Ferrite.getfacetsets(grid)
    parsed = NamedTuple[]
    for entry in entries
        entry isa NamedTuple || throw(
            ArgumentError(
                "traction entries must be named tuples with face and value (or pressure) fields, got $(repr(entry)).",
            ),
        )
        haskey(entry, :face) || throw(
            ArgumentError("traction entries require a face field, got $(keys(entry)).")
        )
        has_value = haskey(entry, :value)
        has_pressure = haskey(entry, :pressure)
        has_value != has_pressure || throw(
            ArgumentError(
                "traction entries must specify exactly one of value or pressure."
            ),
        )
        if has_pressure && !structural
            throw(
                ArgumentError(
                    "pressure boundary conditions are only valid for structural problems."
                ),
            )
        end
        face = entry.face
        face isa Function ||
            face isa String ||
            face isa Symbol ||
            throw(
                ArgumentError(
                    "DMPlex traction face must be a faceset name or predicate function, got $(typeof(face)).",
                ),
            )
        if !(face isa Function)
            name = String(face)
            haskey(facetsets, name) || throw(
                ArgumentError(
                    "unknown DMPlex faceset $(repr(name)); available facesets: $(collect(keys(facetsets))).",
                ),
            )
            face = name
        end
        payload = has_value ? entry.value : entry.pressure
        payload isa Function ||
            payload isa Real ||
            payload isa Tuple ||
            payload isa AbstractVector ||
            throw(
                ArgumentError(
                    "traction value must be a number, tuple/vector, or function, got $(typeof(payload)).",
                ),
            )
        push!(
            parsed,
            (;
                face,
                value=has_value ? payload : nothing,
                pressure=has_pressure ? payload : nothing,
            ),
        )
    end
    return parsed
end

function _dmplex_build_cell_loads(
    problem,
    elementinfo,
    local_cell_ids::Vector{Int},
    body_force,
    tractions;
    structural::Bool,
)
    T = TopOpt.TopOptProblems.floattype(problem)
    D = TopOpt.TopOptProblems.getdim(problem)
    grid = problem.ch.dh.grid
    cell_dofs = elementinfo.metadata.cell_dofs
    local_ndof = size(cell_dofs, 1)
    ndof_node = size(elementinfo.metadata.node_dofs, 1)
    nlocal = length(local_cell_ids)
    cell_body_loads = [zeros(T, local_ndof) for _ in 1:nlocal]
    cell_traction_loads = [zeros(T, local_ndof) for _ in 1:nlocal]
    cellvalues = deepcopy(elementinfo.cellvalues)
    facevalues = deepcopy(elementinfo.facevalues)
    coords_cache = Vector{Any}(undef, 0)
    function cell_coords(cellid::Int)
        cell = Ferrite.getcells(grid, cellid)
        coords = zeros(Ferrite.Vec{D,T}, length(cell.nodes))
        Ferrite.getcoordinates!(coords, grid, cellid)
        return coords
    end
    if body_force !== nothing
        for (k, cellid) in enumerate(local_cell_ids)
            coords = cell_coords(cellid)
            Ferrite.reinit!(cellvalues, coords)
            fe = cell_body_loads[k]
            for qp in 1:Ferrite.getnquadpoints(cellvalues)
                xv = Ferrite.spatial_coordinate(cellvalues, qp, coords)
                x = ntuple(d -> convert(T, xv[d]), Val(D))
                force = _dmda_body_value(body_force, x, ndof_node, T)
                dΩ = convert(T, Ferrite.getdetJdV(cellvalues, qp))
                for a in 1:Ferrite.getnbasefunctions(cellvalues)
                    N = convert(T, Ferrite.shape_value(cellvalues, qp, a))
                    iszero(N) && continue
                    for comp in 1:ndof_node
                        fe[(a - 1) * ndof_node + comp] += N * force[comp] * dΩ
                    end
                end
            end
        end
    end
    specs = _dmplex_parse_traction_specs(tractions, grid, T; structural)
    if !isempty(specs)
        cell_to_local = Dict{Int,Int}(
            cellid => k for (k, cellid) in enumerate(local_cell_ids)
        )
        facetsets = Ferrite.getfacetsets(grid)
        for spec in specs
            selected_facets = if spec.face isa Function
                haskey(facetsets, "boundary") || throw(
                    ArgumentError(
                        "predicate DMPlex tractions require a 'boundary' faceset on the grid.",
                    ),
                )
                collect(facetsets["boundary"])
            else
                collect(facetsets[spec.face])
            end
            for facet in selected_facets
                cellid, faceid = facet
                k = get(cell_to_local, Int(cellid), 0)
                k == 0 && continue
                coords = cell_coords(Int(cellid))
                Ferrite.reinit!(facevalues, coords, Int(faceid))
                nq = Ferrite.getnquadpoints(facevalues)
                if spec.face isa Function
                    xc = zeros(T, D)
                    nc = zeros(T, D)
                    for qp in 1:nq
                        xv = Ferrite.spatial_coordinate(facevalues, qp, coords)
                        nv = Ferrite.getnormal(facevalues, qp)
                        for d in 1:D
                            xc[d] += convert(T, xv[d])
                            nc[d] += convert(T, nv[d])
                        end
                    end
                    xc ./= T(nq)
                    nc ./= T(nq)
                    nrm = sqrt(sum(abs2, nc))
                    nc ./= nrm
                    xct = ntuple(d -> xc[d], Val(D))
                    nct = ntuple(d -> nc[d], Val(D))
                    keep = spec.face(xct, nct)
                    keep isa Bool || throw(
                        ArgumentError(
                            "traction face predicate must return Bool, got $(typeof(keep)).",
                        ),
                    )
                    keep || continue
                end
                fe = cell_traction_loads[k]
                for qp in 1:nq
                    xv = Ferrite.spatial_coordinate(facevalues, qp, coords)
                    x = ntuple(d -> convert(T, xv[d]), Val(D))
                    nv = Ferrite.getnormal(facevalues, qp)
                    normal = ntuple(d -> convert(T, nv[d]), Val(D))
                    dΓ = convert(T, Ferrite.getdetJdV(facevalues, qp))
                    local_total = if spec.pressure !== nothing
                        _petsc_surface_value(
                            spec.pressure, x, ndof_node, T; pressure=true, normal
                        )
                    else
                        _petsc_surface_value(
                            spec.value, x, ndof_node, T; pressure=false, normal
                        )
                    end
                    for a in 1:Ferrite.getnbasefunctions(facevalues)
                        N = convert(T, Ferrite.shape_value(facevalues, qp, a))
                        iszero(N) && continue
                        for comp in 1:ndof_node
                            fe[(a - 1) * ndof_node + comp] += N * local_total[comp] * dΓ
                        end
                    end
                end
            end
        end
    end
    return cell_body_loads, cell_traction_loads
end
