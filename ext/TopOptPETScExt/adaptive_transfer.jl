function _petsc_dmplex_local_geometry(dm, pc, dim::Int)
    PETSc.LibPETSc.DMGetCoordinatesLocalSetUp(pc, dm)
    coords_vec = PETSc.LibPETSc.DMGetCoordinatesLocal(pc, dm)
    coord_sec = PETSc.LibPETSc.DMGetCoordinateSection(pc, dm)
    vstart, vend = PETSc.LibPETSc.DMPlexGetDepthStratum(pc, dm, 0)
    cstart, cend = PETSc.LibPETSc.DMPlexGetHeightStratum(pc, dm, 0)
    coord_values = PETSc.with_local_array!(coords_vec; read=true, write=false) do arr
        return Float64.(collect(arr))
    end
    vertex_coords = NTuple{dim,Float64}[]
    for vp in vstart:(vend - 1)
        dof = Int(PETSc.LibPETSc.PetscSectionGetDof(pc, coord_sec, vp))
        dof == 0 && continue
        off = Int(PETSc.LibPETSc.PetscSectionGetOffset(pc, coord_sec, vp))
        off >= 0 || continue
        push!(vertex_coords, ntuple(d -> coord_values[off + d], Val(dim)))
    end
    cell_centroids = NTuple{dim,Float64}[]
    for cp in cstart:(cend - 1)
        isDG, Nc, opaque, coords = PETSc.LibPETSc.DMPlexGetCellCoordinates(pc, dm, cp)
        try
            nverts = Int(Nc) ÷ dim
            nverts >= 1 || throw(
                ArgumentError(
                    "DMPlex cell point $cp returned $Nc coordinate entries for dimension $dim.",
                ),
            )
            vals = Float64.(collect(coords))
            c = ntuple(
                d -> sum(vals[(j - 1) * dim + d] for j in 1:nverts) / Float64(nverts),
                Val(dim),
            )
            push!(cell_centroids, c)
        finally
            PETSc.LibPETSc.DMPlexRestoreCellCoordinates(
                pc, dm, cp, isDG, Nc, opaque, coords
            )
        end
    end
    return cell_centroids, vertex_coords
end

function _petsc_source_cell_centroids(prob::PETScDMPlexProblem, dim::Int)
    local_centers = NTuple{dim,Float64}[]
    for cellid in prob.local_cell_ids
        c = _petsc_dmplex_cell_centroid(prob, cellid)
        push!(local_centers, ntuple(d -> Float64(c[d]), Val(dim)))
    end
    flat = Float64[]
    sizehint!(flat, length(local_centers) * dim)
    for c in local_centers, d in 1:dim
        push!(flat, c[d])
    end
    allflat = _petsc_allgatherv_local(flat, prob.comm)
    counts = vec(MPI.Allgather(Int[length(local_centers)], prob.comm))
    total = sum(counts)
    out = NTuple{dim,Float64}[]
    pos = 1
    for _ in 1:total
        push!(out, ntuple(d -> allflat[pos + d - 1], Val(dim)))
        pos += dim
    end
    return out
end

function _petsc_distance2(a::NTuple{D,T}, b::NTuple{D,T}) where {D,T}
    s = zero(float(T))
    for d in 1:D
        s += (Float64(a[d]) - Float64(b[d]))^2
    end
    return s
end

"""
    petsc_dmplex_adapt_transfer(source, adapted_dm; density=source.density,
                                field=nothing, method=:nearest)

Transfer local owned-cell density (and optional nodal field) from a
`PETScDMPlexProblem` onto a raw adapted/refined/repartitioned `DMPlex` DM
returned by `petsc_dm_adapt_label`, `petsc_dm_refine`, or
`petsc_dmplex_repartition`. The returned density is ordered by the adapted DM's
local cell points; `field`, when provided, is ordered by local vertex points in
the same node-major component layout as `petsc_dmplex_forward`.

`method=:nearest` (or `:auto`) maps by physical cell centroids and vertex
coordinates, so it works across refinement and repartitioning. With
`method=:interpolate`, nodal fields use Ferrite finite-element point
interpolation on the source mesh; density still uses nearest centroids. The returned
`cell_centroids` and `vertex_coordinates` can be used to build matching TopOpt
metadata for a new `PETScDMPlexProblem`.
"""
function petsc_dmplex_adapt_transfer(
    source::PETScDMPlexProblem{T,D},
    adapted_dm;
    density=source.density,
    field=nothing,
    method::Symbol=:auto,
) where {T,D}
    source.active || throw(ArgumentError("source DMPlex problem has been destroyed."))
    adapted_dm isa PETSc.LibPETSc.AbstractPetscDM ||
        throw(ArgumentError("adapted_dm must be a PETSc DM, got $(typeof(adapted_dm))."))
    method in (:auto, :nearest, :interpolate) || throw(
        ArgumentError(
            "adapt transfer method must be :auto, :nearest, or :interpolate, got $(repr(method)).",
        ),
    )
    length(density) == length(source.density) || throw(
        DimensionMismatch(
            "density must have $(length(source.density)) local source entries, got $(length(density)).",
        ),
    )
    target_centroids, target_vertices = _petsc_dmplex_local_geometry(
        adapted_dm, source.petsclib, D
    )
    source_centers = _petsc_source_cell_centroids(source, D)
    source_density = _petsc_allgatherv_local(Vector{T}(density), source.comm)
    target_density = Vector{T}(undef, length(target_centroids))
    for (i, c) in enumerate(target_centroids)
        best = 1
        best_d2 = Inf
        for j in eachindex(source_centers)
            d2 = _petsc_distance2(c, source_centers[j])
            if d2 < best_d2
                best_d2 = d2
                best = j
            end
        end
        target_density[i] = source_density[best]
    end
    target_field = nothing
    if field !== nothing
        ndof = size(source.elementinfo.metadata.node_dofs, 1)
        src_nodes = _dmplex_owned_node_ids(source)
        expected = ndof * length(src_nodes)
        length(field) == expected || throw(
            DimensionMismatch(
                "field has length $(length(field)); expected $expected local source nodal entries.",
            ),
        )
        src_coords = NTuple{D,Float64}[
            ntuple(d -> Float64(x[d]), Val(D)) for
            x in (_petsc_dmplex_node_coord(source, node) for node in src_nodes)
        ]
        # Gather source coordinates and node-major field values.
        flat_coords = Float64[]
        sizehint!(flat_coords, length(src_coords) * D)
        for x in src_coords, d in 1:D
            push!(flat_coords, x[d])
        end
        all_coords = _petsc_allgatherv_local(flat_coords, source.comm)
        all_field = _petsc_allgatherv_local(Vector{T}(field), source.comm)
        counts = vec(MPI.Allgather(Int[length(src_coords)], source.comm))
        total_nodes = sum(counts)
        gathered_coords = NTuple{D,Float64}[]
        pos = 1
        for _ in 1:total_nodes
            push!(gathered_coords, ntuple(d -> all_coords[pos + d - 1], Val(D)))
            pos += D
        end
        gathered_field = reshape(all_field, ndof, total_nodes)
        if method === :interpolate
            interp = petsc_dmplex_interpolate_field(
                source, field, target_vertices; warn=false
            )
            target_field = Vector{T}(undef, ndof * length(target_vertices))
            fpos = 0
            for i in 1:length(target_vertices), comp in 1:ndof
                fpos += 1
                target_field[fpos] = interp[i, comp]
            end
            return (;
                dm=adapted_dm,
                density=target_density,
                field=target_field,
                cell_centroids=target_centroids,
                vertex_coordinates=target_vertices,
            )
        end
        target_field = Vector{T}(undef, ndof * length(target_vertices))
        fpos = 0
        for x in target_vertices
            best = 1
            best_d2 = Inf
            for j in eachindex(gathered_coords)
                d2 = _petsc_distance2(x, gathered_coords[j])
                if d2 < best_d2
                    best_d2 = d2
                    best = j
                end
            end
            for comp in 1:ndof
                fpos += 1
                target_field[fpos] = gathered_field[comp, best]
            end
        end
    end
    return (;
        dm=adapted_dm,
        density=target_density,
        field=target_field,
        cell_centroids=target_centroids,
        vertex_coordinates=target_vertices,
    )
end

"""
    petsc_dmplex_rebuild_problem(problem; comm=MPI.COMM_WORLD, petsclib=nothing,
        load_matrix=nothing, body_force=nothing, tractions=nothing,
        transfer_from=nothing, density=nothing, field=nothing, method=:auto)

Build a `PETScDMPlexProblem` from a TopOpt problem on an adapted/rebuilt mesh
and optionally transfer density and nodal fields from an existing
`PETScDMPlexProblem`. Returns `(; problem, density, field)`.
"""
function petsc_dmplex_rebuild_problem(
    problem;
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
    load_matrix=nothing,
    body_force=nothing,
    tractions=nothing,
    transfer_from=nothing,
    density=nothing,
    field=nothing,
    method::Symbol=:auto,
)
    target = PETScDMPlexProblem(problem; comm, petsclib, load_matrix, body_force, tractions)
    try
        transfer_from === nothing && return (;
            problem=target,
            density=density === nothing ? copy(target.density) : Vector(density),
            field=field,
        )
        transfer_from isa PETScDMPlexProblem || throw(
            ArgumentError(
                "transfer_from must be a PETScDMPlexProblem or nothing, got $(typeof(transfer_from)).",
            ),
        )
        source_density = density === nothing ? transfer_from.density : density
        out_density = petsc_dmplex_transfer_density(
            transfer_from, target, source_density; method
        )
        copyto!(target.density, out_density)
        out_field = if field === nothing
            nothing
        else
            petsc_dmplex_transfer_field(transfer_from, target, field; method)
        end
        return (; problem=target, density=copy(target.density), field=out_field)
    catch
        PETSc.destroy!(target)
        rethrow()
    end
end
