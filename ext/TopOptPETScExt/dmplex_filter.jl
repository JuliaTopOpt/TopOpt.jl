mutable struct PETScDMPlexFilter{T,D}
    prob::PETScDMPlexProblem{T,D}
    rmin::T
    dm_cells::Any
    section::Any
    matrix::Any
    ksp::Any
    rhs::Any
    sol::Any
    local_slots::Vector{Int}
    active::Bool
end

function _dmplex_cell_center(grid, cellid::Int, ::Type{T}, ::Val{D}) where {T,D}
    coords = Ferrite.getcoordinates(grid, cellid)
    n = length(coords)
    return ntuple(d -> begin
        s = zero(T)
        for x in coords
            s += convert(T, x[d])
        end
        s / T(n)
    end, Val(D))
end

function _dmplex_cell_adjacency!(
    adjacency, topology, grid, local_cell_ids, centers, ::Val{D}, T
) where {D}
    for cellid in local_cell_ids
        cell = Ferrite.getcells(grid, cellid)
        cell_center = centers[cellid]
        nbs = Tuple{Int,T}[]
        nf = length(Ferrite.facets(cell))
        seen = Set{Int}()
        for f in 1:nf
            facet = Ferrite.FacetIndex(cellid, f)
            for nb in Ferrite.getneighborhood(topology, grid, facet)
                nbid = nb.idx[1]
                nbid == cellid && continue
                nbid in seen && continue
                push!(seen, nbid)
                nb_center = centers[nbid]
                dist2 = zero(T)
                for d in 1:D
                    delta = cell_center[d] - nb_center[d]
                    dist2 += delta * delta
                end
                dist = sqrt(dist2)
                dist > zero(T) || throw(
                    ArgumentError(
                        "DMPlex filter: cells $cellid and $nbid have identical centers."
                    ),
                )
                push!(nbs, (nbid, dist))
            end
        end
        adjacency[cellid] = nbs
    end
    return adjacency
end

function _dmplex_allgather_cell_map(local_ids::Vector{Int}, local_dofs::Vector{Int}, comm)
    counts = vec(MPI.Allgather(Int[length(local_ids)], comm))
    all_ids = Vector{Int}(undef, sum(counts))
    all_dofs = Vector{Int}(undef, sum(counts))
    MPI.Allgatherv!(local_ids, MPI.VBuffer(all_ids, counts), comm)
    MPI.Allgatherv!(local_dofs, MPI.VBuffer(all_dofs, counts), comm)
    cell_map = Dict{Int,Int}()
    sizehint!(cell_map, length(all_ids))
    for (cellid, dof) in zip(all_ids, all_dofs)
        haskey(cell_map, cellid) && throw(
            ArgumentError(
                "DMPlex filter: duplicate original cell id $cellid in distributed cell map.",
            ),
        )
        cell_map[cellid] = dof
    end
    return cell_map
end

"""
    PETScDMPlexFilter(prob; rmin, ksp_opts=...)

Distributed Helmholtz/cell-graph density filter for a `PETScDMPlexProblem`:
`(I + r_min^2 L) ρ_filtered = ρ`, where `L` is the weighted facet-neighbor graph
Laplacian of the cells, with edge weights `(r_min / dist)^2` between cell
centers. Natural boundary conditions correspond to dropping boundary neighbor
edges. The operator is symmetric positive definite, so the same application
provides the transpose filter needed for sensitivity filtering. Call
[`apply!`](@ref) and [`PETSc.destroy!`](@ref).
"""
function PETScDMPlexFilter(
    prob::PETScDMPlexProblem{T,D};
    rmin::Real,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-10),
) where {T,D}
    prob.active || throw(
        ArgumentError("PETScDMPlexProblem has been destroyed; cannot build a filter.")
    )
    rmin_t = convert(T, rmin)
    rmin_t > zero(T) ||
        throw(ArgumentError("PETScDMPlexFilter: rmin must be positive, got $rmin."))
    dm_cells = PETSc.clone(prob.dm)
    section = nothing
    matrix = nothing
    ksp = nothing
    rhs = nothing
    sol = nothing
    try
        pc = prob.petsclib
        comm = prob.comm
        PetscInt = PETSc.inttype(pc)
        chart = _DMPLEX_LIB.DMPlexGetChart(pc, dm_cells)
        cstart, cend = _DMPLEX_LIB.DMPlexGetHeightStratum(pc, dm_cells, 0)
        section = _DMPLEX_LIB.PetscSectionCreate(pc, comm)
        _DMPLEX_LIB.PetscSectionSetChart(pc, section, chart[1], chart[2])
        for c in cstart:(cend - 1)
            _DMPLEX_LIB.PetscSectionSetDof(pc, section, c, PetscInt(1))
        end
        _DMPLEX_LIB.PetscSectionSetUp(pc, section)
        _DMPLEX_LIB.DMSetLocalSection(pc, dm_cells, section)
        PETSc.setup!(dm_cells)
        local_section = _DMPLEX_LIB.DMGetLocalSection(pc, dm_cells)
        ltog = _DMPLEX_LIB.DMGetLocalToGlobalMapping(pc, dm_cells)
        graw = _DMPLEX_LIB.ISLocalToGlobalMappingGetIndices(pc, ltog)
        gidx = collect(Int, graw)
        _DMPLEX_LIB.ISLocalToGlobalMappingRestoreIndices(pc, ltog, graw)
        local_cell_points = collect(cstart:(cend - 1))
        length(local_cell_points) == length(prob.local_cell_ids) || throw(
            DimensionMismatch(
                "DMPlexFilter: clone has $(length(local_cell_points)) cells, problem has $(length(prob.local_cell_ids)).",
            ),
        )
        local_dofs = Int[]
        local_slots = Int[]
        for (k, cpoint) in enumerate(local_cell_points)
            off = _DMPLEX_LIB.PetscSectionGetOffset(pc, local_section, cpoint)
            gdof = gidx[off + 1]
            push!(local_dofs, gdof)
        end
        cell_map = _dmplex_allgather_cell_map(prob.local_cell_ids, local_dofs, comm)
        length(cell_map) == prob.total_cells || throw(
            DimensionMismatch(
                "DMPlexFilter: distributed cell map has $(length(cell_map)) cells, expected $(prob.total_cells).",
            ),
        )
        rhs = PETSc.global_vec(dm_cells)
        sol = PETSc.global_vec(dm_cells)
        rstart, _ = _DMPLEX_LIB.VecGetOwnershipRange(pc, rhs)
        for gdof in local_dofs
            push!(local_slots, gdof - Int(rstart) + 1)
        end
        grid = prob.problem.ch.dh.grid
        centers = [_dmplex_cell_center(grid, c, T, Val(D)) for c in 1:prob.total_cells]
        topology = Ferrite.ExclusiveTopology(grid)
        adjacency = Dict{Int,Vector{Tuple{Int,T}}}()
        sizehint!(adjacency, length(prob.local_cell_ids))
        _dmplex_cell_adjacency!(
            adjacency, topology, grid, prob.local_cell_ids, centers, Val(D), T
        )
        PETSc.set_matrix_preallocate_skip!(dm_cells, true)
        matrix = PETSc.PetscMat(dm_cells)
        for cellid in prob.local_cell_ids
            row = cell_map[cellid]
            diag = one(T)
            cols = Int[row]
            vals = T[diag]
            nbs = adjacency[cellid]
            resize!(cols, 1 + length(nbs))
            resize!(vals, 1 + length(nbs))
            diag = one(T)
            for (idx, (nbid, dist)) in enumerate(nbs)
                weight = (rmin_t / dist)^2
                diag += weight
                cols[1 + idx] = cell_map[nbid]
                vals[1 + idx] = -weight
            end
            vals[1] = diag
            PETSc.set_values!(matrix, [row], cols, vals; mode=_DMPLEX_LIB.ADD_VALUES)
        end
        PETSc.assemble!(matrix)
        ksp = PETSc.KSP(matrix; ksp_opts...)
        return PETScDMPlexFilter{T,D}(
            prob, rmin_t, dm_cells, section, matrix, ksp, rhs, sol, local_slots, true
        )
    catch
        ksp === nothing || PETSc.destroy!(ksp)
        matrix === nothing || PETSc.destroy!(matrix)
        rhs === nothing || PETSc.destroy!(rhs)
        sol === nothing || PETSc.destroy!(sol)
        dm_cells === nothing || PETSc.destroy!(dm_cells)
        section === nothing || _DMPLEX_LIB.PetscSectionDestroy(prob.petsclib, section)
        rethrow()
    end
end

function apply!(out::AbstractVector, filter::PETScDMPlexFilter, x::AbstractVector)
    filter.active ||
        throw(ArgumentError("PETScDMPlexFilter has been destroyed; build a new filter."))
    n = length(filter.local_slots)
    length(x) == n && length(out) == n || throw(
        DimensionMismatch(
            "PETScDMPlexFilter: expected local vectors of length $n, got $(length(x)) and $(length(out)).",
        ),
    )
    PETSc.with_local_array!(filter.rhs; read=false) do arr
        for k in 1:n
            arr[filter.local_slots[k]] = x[k]
        end
    end
    PETSc.solve!(filter.sol, filter.ksp, filter.rhs)
    PETSc.with_local_array!(filter.sol; read=false) do arr
        for k in 1:n
            out[k] = arr[filter.local_slots[k]]
        end
    end
    return out
end

function PETSc.destroy!(filter::PETScDMPlexFilter)
    filter.active || return nothing
    PETSc.destroy!(filter.ksp)
    PETSc.destroy!(filter.matrix)
    PETSc.destroy!(filter.rhs)
    PETSc.destroy!(filter.sol)
    PETSc.destroy!(filter.dm_cells)
    _DMPLEX_LIB.PetscSectionDestroy(filter.prob.petsclib, filter.section)
    filter.active = false
    return nothing
end

function _dmplex_region_mask(prob::PETScDMPlexProblem, spec)
    mask = falses(length(prob.local_cell_ids))
    if spec isa Function
        for (e, cellid) in enumerate(prob.local_cell_ids)
            value = spec(cellid)
            value isa Bool || throw(
                ArgumentError(
                    "constraint mask predicate must return Bool for cell $cellid, got $(typeof(value)).",
                ),
            )
            mask[e] = value
        end
        return mask
    end
    allowed = Set{Int}()
    for entry in spec
        entry isa Integer || throw(
            ArgumentError(
                "constraint mask must be a predicate on original cell ids or a collection of integer cell ids, got $(repr(entry)).",
            ),
        )
        cellid = Int(entry)
        1 <= cellid <= prob.total_cells || throw(
            ArgumentError("constraint cell $cellid is outside 1:$(prob.total_cells).")
        )
        push!(allowed, cellid)
    end
    for (e, cellid) in enumerate(prob.local_cell_ids)
        mask[e] = cellid in allowed
    end
    return mask
end

"""
    petsc_dmplex_optimize!(prob; volume_fraction=0.5, max_iter=30, ...)

Small distributed optimality-criteria (OC) optimizer for a
`PETScDMPlexProblem`, minimizing compliance or thermal compliance subject to a
global volume constraint. For a `MultiLoad` problem, load cases are the columns
of `problem.F` and can be weighted with `load_weights`. Optional `constraints`
adds disjoint regional volume constraints whose masks are predicates on original
one-based Ferrite cell ids or collections of such cell ids. Local design updates
use owned-cell sensitivities and `Allreduce` for volume and scalar dual updates.
Optional `filter_rmin` builds a [`PETScDMPlexFilter`](@ref); sensitivities use
the transpose filter. The matrix, KSP, right-hand side vectors, local/global
solution vectors, and filter are reused across iterations.
"""
function petsc_dmplex_optimize!(
    prob::PETScDMPlexProblem{T,D};
    volume_fraction::Real=0.5,
    max_iter::Int=30,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    move_limit::Real=0.2,
    tol::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    filter::Union{Nothing,PETScDMPlexFilter}=nothing,
    filter_rmin::Union{Nothing,Real}=nothing,
    filter_ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-10),
    load_weights=nothing,
    constraints=(),
    petsc_prefix::AbstractString="",
) where {T,D}
    prob.active || throw(
        ArgumentError(
            "PETScDMPlexProblem has been destroyed; rebuild it before optimizing."
        ),
    )
    vf = convert(T, volume_fraction)
    (isfinite(vf) && zero(T) < vf <= one(T)) || throw(
        ArgumentError(
            "volume_fraction must be finite and in (0, 1], got $volume_fraction."
        ),
    )
    xm = convert(T, xmin)
    move = convert(T, move_limit)
    p = convert(T, penalty)
    filter !== nothing &&
        filter_rmin !== nothing &&
        throw(
            ArgumentError(
                "petsc_dmplex_optimize!: pass either filter or filter_rmin, not both."
            ),
        )
    own_filter = false
    if filter === nothing && filter_rmin !== nothing
        filter = PETScDMPlexFilter(prob; rmin=filter_rmin, ksp_opts=filter_ksp_opts)
        own_filter = true
    end
    ncases = _dmplex_load_case_count(prob)
    weights = _petsc_load_weights(T, ncases, load_weights)
    regions, region_index = _petsc_region_constraints(
        prob, constraints, _dmplex_region_mask
    )
    fill!(prob.density, vf)
    history = T[]
    compliance = zero(T)
    case_compliances = zeros(T, ncases)
    filtered_density = similar(prob.density)
    filtered_grad = similar(prob.density)
    inhomogeneous = _dmplex_has_inhomogeneous(prob)
    A = nothing
    ksp = nothing
    u = nothing
    u_local = nothing
    adjoint_rhs = nothing
    adjoint_solution = nothing
    adjoint_local = nothing
    b_cases = PETSc.PetscVec[]
    try
        A = PETSc.PetscMat(prob.dm)
        u = PETSc.global_vec(prob.dm)
        u_local = PETSc.local_vec(prob.dm)
        if inhomogeneous
            adjoint_rhs = PETSc.global_vec(prob.dm)
            adjoint_solution = PETSc.global_vec(prob.dm)
            adjoint_local = PETSc.local_vec(prob.dm)
        end
        for c in 1:ncases
            push!(
                b_cases,
                _dmplex_build_rhs(
                    prob; case_index=c, density=prob.density, penalty=p, xmin=xm
                ),
            )
        end
        for iter in 1:max_iter
            forward_density = if filter === nothing
                prob.density
            else
                apply!(filtered_density, filter, prob.density)
            end
            _dmplex_assemble_matrix!(prob, A; density=forward_density, penalty=p, xmin=xm)
            ksp === nothing &&
                (ksp = PETSc.KSP(A; prefix=String(petsc_prefix), ksp_opts...))
            local_obj = zero(T)
            local_cases = zeros(T, ncases)
            grad = zeros(T, length(prob.density))
            for (c, b) in enumerate(b_cases)
                _dmplex_fill_rhs!(
                    b, prob; case_index=c, density=forward_density, penalty=p, xmin=xm
                )
                case_obj, case_grad = _dmplex_case_sensitivity!(
                    prob,
                    b,
                    u,
                    u_local,
                    ksp,
                    adjoint_rhs,
                    adjoint_solution,
                    adjoint_local;
                    case_index=c,
                    density=forward_density,
                    penalty=p,
                    xmin=xm,
                    inhomogeneous,
                )
                local_cases[c] = case_obj
                local_obj += weights[c] * case_obj
                grad .+= weights[c] .* case_grad
            end
            if filter !== nothing
                apply!(filtered_grad, filter, grad)
                grad = filtered_grad
            end
            compliance = MPI.Allreduce(local_obj, +, prob.comm)
            case_compliances .= [MPI.Allreduce(v, +, prob.comm) for v in local_cases]
            push!(history, compliance)
            iter == max_iter && break
            new_density = similar(prob.density)
            lower = similar(prob.density)
            upper = similar(prob.density)
            sens = similar(prob.density)
            for e in eachindex(prob.density)
                rho = prob.density[e]
                lower[e] = max(xm, rho - move)
                upper[e] = min(one(T), rho + move)
                sens[e] = max(-grad[e], zero(T))
            end
            global_lambda, region_lambdas = _petsc_solve_global_lambda(
                prob.comm,
                prob.total_cells,
                prob.density,
                sens,
                lower,
                upper,
                regions,
                region_index,
                vf,
            )
            for e in eachindex(prob.density)
                ridx = region_index[e]
                lam = global_lambda + (ridx == 0 ? zero(T) : region_lambdas[ridx])
                new_density[e] = _petsc_oc_candidate(
                    prob.density[e], sens[e], lower[e], upper[e], lam
                )
            end
            local_change =
                isempty(new_density) ? zero(T) : maximum(abs.(new_density .- prob.density))
            changed = MPI.Allreduce(local_change, max, prob.comm)
            copyto!(prob.density, new_density)
            changed < tol && break
        end
    finally
        for b in b_cases
            PETSc.destroy!(b)
        end
        adjoint_local === nothing || PETSc.destroy!(adjoint_local)
        adjoint_solution === nothing || PETSc.destroy!(adjoint_solution)
        adjoint_rhs === nothing || PETSc.destroy!(adjoint_rhs)
        u_local === nothing || PETSc.destroy!(u_local)
        ksp === nothing || PETSc.destroy!(ksp)
        u === nothing || PETSc.destroy!(u)
        A === nothing || PETSc.destroy!(A)
        own_filter && filter !== nothing && PETSc.destroy!(filter)
    end
    vol = MPI.Allreduce(sum(prob.density), +, prob.comm) / convert(T, prob.total_cells)
    region_volumes = T[]
    for region in regions
        local_sum = zero(T)
        for e in eachindex(prob.density)
            region.mask[e] && (local_sum += prob.density[e])
        end
        push!(region_volumes, MPI.Allreduce(local_sum, +, prob.comm) / T(region.cell_count))
    end
    return (;
        compliance,
        case_compliances,
        load_weights=weights,
        volume_fraction=vol,
        region_volume_fractions=region_volumes,
        iterations=length(history),
        history,
        density=copy(prob.density),
        local_density=prob.density,
    )
end
