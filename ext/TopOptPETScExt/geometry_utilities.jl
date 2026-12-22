function _petsc_validate_points(points, ::Val{D}, ::Type{T}) where {D,T}
    out = NTuple{D,T}[]
    for point in points
        point isa Tuple ||
            point isa AbstractVector ||
            point isa Ferrite.Vec ||
            throw(
                ArgumentError(
                    "query points must be coordinate tuples/vectors of length $D, got $(typeof(point)).",
                ),
            )
        length(point) == D || throw(
            DimensionMismatch(
                "query point $point has length $(length(point)); expected $D."
            ),
        )
        coords = ntuple(d -> convert(T, point[d]), Val(D))
        all(isfinite, coords) ||
            throw(ArgumentError("query points must be finite, got $point."))
        push!(out, coords)
    end
    return out
end

"""
    petsc_dmda_interpolate_field(prob, field, points)

Interpolate a local owned-node nodal field from a `PETScDMDAProblem` at
arbitrary physical query points using Q1 trilinear/bilinear shape functions.
`field` uses the node-major component layout of `solution` from
`petsc_dmda_forward`. Returns an `npoints × ndof` matrix. Points outside the
structured domain fail with an error.
"""
function petsc_dmda_interpolate_field(
    prob::PETScDMDAProblem{T,D,P}, field, points
) where {T,D,P}
    prob.active ||
        throw(ArgumentError("PETScDMDAProblem has been destroyed; rebuild it first."))
    owned = _dmda_owned_nodes(prob)
    ndof = prob.dofs_per_node
    expected = ndof * length(owned)
    length(field) == expected || throw(
        DimensionMismatch(
            "field has length $(length(field)); expected $expected local nodal entries."
        ),
    )
    all(isfinite, field) || throw(ArgumentError("field must contain finite values."))
    query = _petsc_validate_points(points, Val(D), T)
    local_vals = Matrix{T}(undef, length(owned), ndof)
    pos = 1
    for node in eachindex(owned), comp in 1:ndof
        local_vals[node, comp] = convert(T, field[pos])
        pos += 1
    end
    # Gather local owned-node values and coordinates to every rank so any rank
    # can evaluate its local query points.
    flat_keys = Int[]
    for node in owned, d in 1:D
        push!(flat_keys, node[d])
    end
    all_keys = _petsc_allgatherv_local(flat_keys, prob.comm)
    counts = vec(MPI.Allgather(Int[length(owned)], prob.comm))
    total_nodes = sum(counts)
    # vec(local_vals) is node-major if we transpose via explicit flat field.
    flat_node_field = Vector{T}(undef, ndof * length(owned))
    pos = 1
    for node in eachindex(owned), comp in 1:ndof
        flat_node_field[pos] = local_vals[node, comp]
        pos += 1
    end
    all_vals = _petsc_allgatherv_local(flat_node_field, prob.comm)
    node_values = Dict{NTuple{D,Int},Vector{T}}()
    kpos = 1
    vpos = 1
    for _ in 1:total_nodes
        key = ntuple(d -> all_keys[kpos + d - 1], Val(D))
        kpos += D
        vals = Vector{T}(undef, ndof)
        for comp in 1:ndof
            vals[comp] = all_vals[vpos]
            vpos += 1
        end
        node_values[key] = vals
    end
    corners = _corner_offsets(Val(D))
    out = Matrix{T}(undef, length(query), ndof)
    for (qi, point) in enumerate(query)
        rel = ntuple(d -> point[d] / prob.sizes[d], Val(D))
        for d in 1:D
            (-1e-10 <= rel[d] <= prob.nels[d] + 1e-10) ||
                throw(ArgumentError("query point $point is outside the structured domain."))
        end
        cell = ntuple(d -> clamp(floor(Int, rel[d]) + 1, 1, prob.nels[d]), Val(D))
        ξ = ntuple(d -> T(2) * (rel[d] - T(cell[d] - 1)) - one(T), Val(D))
        vals = zeros(T, ndof)
        for (a, off) in enumerate(corners)
            node = ntuple(d -> cell[d] + off[d], Val(D))
            N = prod((one(T) + (off[d] == 1 ? one(T) : -one(T)) * ξ[d]) / T(2) for d in 1:D)
            iszero(N) && continue
            nv = node_values[node]
            for comp in 1:ndof
                vals[comp] += N * nv[comp]
            end
        end
        out[qi, :] .= vals
    end
    return out
end

"""
    petsc_dmplex_interpolate_field(prob, field, points; warn=false)

Interpolate a local owned-vertex nodal field from a `PETScDMPlexProblem` at
arbitrary physical query points using Ferrite's point-location and shape
functions. Returns an `npoints × ndof_node` matrix and fails if a point lies
outside the mesh.
"""
function petsc_dmplex_interpolate_field(
    prob::PETScDMPlexProblem{T,D}, field, points; warn::Bool=false
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    ndof_node = size(prob.elementinfo.metadata.node_dofs, 1)
    owned_nodes = _dmplex_owned_node_ids(prob)
    expected = ndof_node * length(owned_nodes)
    length(field) == expected || throw(
        DimensionMismatch(
            "field has length $(length(field)); expected $expected local nodal entries."
        ),
    )
    all(isfinite, field) || throw(ArgumentError("field must contain finite values."))
    query = _petsc_validate_points(points, Val(D), T)
    all_vals = _petsc_allgatherv_local(Vector{T}(field), prob.comm)
    counts = vec(MPI.Allgather(Int[length(owned_nodes)], prob.comm))
    total_nodes = sum(counts)
    node_field = Matrix{T}(undef, ndof_node, size(prob.problem.ch.dh.grid.nodes, 1))
    vpos = 1
    for node in owned_nodes, comp in 1:ndof_node
        node_field[comp, node] = all_vals[vpos]
        vpos += 1
    end
    # The local owned-node gather covers all nodes on the original serial grid.
    # On every rank the serial Ferrite grid is complete, so this reconstructs
    # the full nodal field.
    ndofs = TopOpt.TopOptProblems.ndofs(prob.problem.ch.dh)
    uh = zeros(T, ndofs)
    node_dofs = prob.elementinfo.metadata.node_dofs
    for node in 1:size(node_dofs, 2), comp in 1:ndof_node
        dof = Int(node_dofs[comp, node])
        dof > 0 && (uh[dof] = node_field[comp, node])
    end
    grid = prob.problem.ch.dh.grid
    pts = Ferrite.Vec{D,T}[Ferrite.Vec{D,T}(p) for p in query]
    ph = Ferrite.PointEvalHandler(grid, pts; warn=warn)
    for (i, cell) in enumerate(ph.cells)
        cell === nothing &&
            throw(ArgumentError("query point $query[i] is outside the DMPlex mesh."))
    end
    vals = Ferrite.evaluate_at_points(ph, prob.problem.ch.dh, uh)
    out = Matrix{T}(undef, length(query), ndof_node)
    for (i, val) in enumerate(vals)
        if ndof_node == 1
            out[i, 1] = convert(T, val)
        else
            length(val) == ndof_node || throw(
                DimensionMismatch(
                    "interpolated field has $(length(val)) components; expected $ndof_node.",
                ),
            )
            for comp in 1:ndof_node
                out[i, comp] = convert(T, val[comp])
            end
        end
    end
    return out
end

function _dmplex_cell_point_map(prob::PETScDMPlexProblem)
    pc = prob.petsclib
    dm = prob.dm
    is = nothing
    try
        is = PETSc.LibPETSc.DMPlexGetCellNumbering(pc, dm)
        raw = PETSc.LibPETSc.ISGetIndices(pc, is)
        cnum = collect(Int, raw)
        PETSc.LibPETSc.ISRestoreIndices(pc, is, raw)
        cstart, cend = PETSc.LibPETSc.DMPlexGetHeightStratum(pc, dm, 0)
        points = collect(cstart:(cend - 1))
        length(cnum) == length(points) || throw(
            DimensionMismatch(
                "DMPlex cell numbering has $(length(cnum)) entries for $(length(points)) local cell points.",
            ),
        )
        return Dict{Int,Int}(cnum[k] + 1 => points[k] for k in eachindex(points))
    finally
        is === nothing || is.ptr == C_NULL || PETSc.destroy!(is)
    end
end

"""
    petsc_dmplex_mark_indicator(prob, indicator; fraction=0.25,
                                label_name="adapt", strategy=:dorfler)

Mark local cells in a `DMLabel` for PETSc adaptivity using a nonnegative local
cell indicator (for example recovered von Mises stress or strain energy).
`strategy=:dorfler` selects the largest cells until the selected fraction of
the global indicator sum reaches `fraction`. Selected cells receive
`DM_ADAPT_REFINE` and the remaining local cells `DM_ADAPT_KEEP`; use the label
with [`petsc_dm_adapt_label`](@ref). Returns `(; label, threshold,
marked_cell_ids, fraction)`.
"""
function petsc_dmplex_mark_indicator(
    prob::PETScDMPlexProblem,
    indicator;
    fraction::Real=0.25,
    label_name::AbstractString="adapt",
    strategy::Symbol=:dorfler,
)
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    strategy === :dorfler || throw(
        ArgumentError(
            "indicator marking strategy must be :dorfler, got $(repr(strategy))."
        ),
    )
    length(indicator) == length(prob.local_cell_ids) || throw(
        DimensionMismatch(
            "indicator has length $(length(indicator)); expected $(length(prob.local_cell_ids)) local cell entries.",
        ),
    )
    T = eltype(prob.density)
    vals = Float64.(indicator)
    all(x -> isfinite(x) && x >= 0, vals) ||
        throw(ArgumentError("indicator must contain finite nonnegative values."))
    (isfinite(fraction) && zero(fraction) < fraction <= one(fraction)) ||
        throw(ArgumentError("fraction must be in (0, 1], got $fraction."))
    counts = vec(MPI.Allgather(Int[length(vals)], prob.comm))
    all_vals = _petsc_allgatherv_local(vals, prob.comm)
    all_ids = _petsc_allgatherv_local(prob.local_cell_ids, prob.comm)
    total = sum(all_vals)
    threshold = if total > 0
        perm = sortperm(all_vals; rev=true)
        acc = 0.0
        target = Float64(fraction) * total
        threshold_value = 0.0
        for idx in perm
            acc += all_vals[idx]
            threshold_value = all_vals[idx]
            acc >= target && break
        end
        threshold_value
    else
        0.0
    end
    selected = Set{Int}()
    if total > 0
        for (cid, val) in zip(all_ids, all_vals)
            val >= threshold && push!(selected, cid)
        end
    end
    points = _dmplex_cell_point_map(prob)
    for cid in prob.local_cell_ids
        point = get(points, cid, nothing)
        point === nothing && continue
        tag =
            cid in selected ? PETSc.LibPETSc.DM_ADAPT_REFINE : PETSc.LibPETSc.DM_ADAPT_KEEP
        petsc_dm_set_label!(prob, label_name, point, Int(tag))
    end
    marked = Int[cid for cid in prob.local_cell_ids if cid in selected]
    return (;
        label=String(label_name),
        threshold=Float64(threshold),
        marked_cell_ids=marked,
        fraction=Float64(fraction),
    )
end

function _dmplex_point_centroid(prob, point::Int)
    pc = prob.petsclib
    dm = prob.dm
    D = TopOpt.TopOptProblems.getdim(prob.problem)
    PETSc.LibPETSc.DMGetCoordinatesLocalSetUp(pc, dm)
    cvec = PETSc.LibPETSc.DMGetCoordinatesLocal(pc, dm)
    csec = PETSc.LibPETSc.DMGetCoordinateSection(pc, dm)
    cvals = PETSc.with_local_array!(cvec; read=true, write=false) do arr
        return Float64.(collect(arr))
    end
    vstart, vend = PETSc.LibPETSc.DMPlexGetDepthStratum(pc, dm, 0)
    numPoints, pts = PETSc.LibPETSc.DMPlexGetTransitiveClosure(
        pc, dm, point, PETSc.LibPETSc.PETSC_TRUE
    )
    try
        acc = zeros(Float64, D)
        countv = 0
        for k in 1:Int(numPoints)
            p = Int(pts[2k - 1])
            vstart <= p < vend || continue
            off = Int(PETSc.LibPETSc.PetscSectionGetOffset(pc, csec, p))
            off >= 0 || continue
            for d in 1:D
                acc[d] += cvals[off + d]
            end
            countv += 1
        end
        countv > 0 ||
            throw(ArgumentError("DMPlex point $point has no coordinate-bearing vertices."))
        return ntuple(d -> acc[d] / countv, Val(D))
    finally
        PETSc.LibPETSc.DMPlexRestoreTransitiveClosure(
            pc, dm, point, PETSc.LibPETSc.PETSC_TRUE, numPoints, pts
        )
    end
end

"""
    petsc_dmplex_label_faceset(prob, label_name, value; name=nothing, atol=1e-8)

Find boundary facets whose local DMPlex points carry `label_name[point] == value`
and register a matching Ferrite `FacetIndex` set on the problem grid's
`facetsets` under `name` (default `"\$(label_name)_\$(value)"`). Returns the
faceset. This connects PETSc `DMLabel` boundary data to the Ferrite
faceset/predicate traction and heat-flux APIs.
"""
function petsc_dmplex_label_faceset(
    prob::PETScDMPlexProblem{T,D},
    label_name::AbstractString,
    value::Integer;
    name=nothing,
    atol::Real=1e-8,
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    _dm_has_label(prob.dm, prob.petsclib, label_name) ||
        throw(ArgumentError("label '$label_name' does not exist on the DMPlex."))
    atol > 0 || throw(ArgumentError("atol must be positive."))
    local_points = petsc_dm_label_stratum(prob, label_name, value)
    facet_points = Int[]
    for point in local_points
        depth = Int(PETSc.LibPETSc.DMPlexGetPointDepth(prob.petsclib, prob.dm, point))
        depth == D - 1 && push!(facet_points, point)
    end
    flat = Float64[]
    for point in facet_points
        c = _dmplex_point_centroid(prob, point)
        for d in 1:D
            push!(flat, c[d])
        end
    end
    allflat = _petsc_allgatherv_local(flat, prob.comm)
    centers = NTuple{D,Float64}[]
    pos = 1
    while pos + D - 1 <= length(allflat)
        push!(centers, ntuple(d -> allflat[pos + d - 1], Val(D)))
        pos += D
    end
    grid = prob.problem.ch.dh.grid
    faceset = Set{Ferrite.FacetIndex}()
    ncells = Ferrite.getncells(grid)
    tol2 = Float64(atol)^2
    for cellid in 1:ncells
        cell = Ferrite.getcells(grid, cellid)
        facets = Ferrite.facets(cell)
        for (faceid, facet_nodes) in enumerate(facets)
            c = zeros(Float64, D)
            for node in facet_nodes
                x = Ferrite.getnodes(grid, node).x
                for d in 1:D
                    c[d] += Float64(x[d])
                end
            end
            c ./= length(facet_nodes)
            matched = false
            for center in centers
                d2 = 0.0
                for d in 1:D
                    d2 += (Float64(center[d]) - c[d])^2
                end
                if d2 <= tol2
                    matched = true
                    break
                end
            end
            matched && push!(faceset, Ferrite.FacetIndex(cellid, faceid))
        end
    end
    key = name === nothing ? "$(label_name)_$(value)" : String(name)
    grid.facetsets[key] = faceset
    return faceset
end

"""
    petsc_dmplex_faceset_nodes(prob, faceset_name)

Return the global node ids belonging to the named Ferrite faceset on the
problem grid. Useful for label/faceset-driven Dirichlet or load predicates.
"""
function petsc_dmplex_faceset_nodes(prob::PETScDMPlexProblem, faceset_name::AbstractString)
    grid = prob.problem.ch.dh.grid
    facetsets = Ferrite.getfacetsets(grid)
    haskey(facetsets, String(faceset_name)) || throw(
        ArgumentError(
            "unknown faceset $(repr(faceset_name)); available facesets: $(collect(keys(facetsets))).",
        ),
    )
    nodes = Set{Int}()
    for (cellid, faceid) in facetsets[String(faceset_name)]
        cell = Ferrite.getcells(grid, cellid)
        for node in Ferrite.facets(cell)[faceid]
            push!(nodes, Int(node))
        end
    end
    return nodes
end
