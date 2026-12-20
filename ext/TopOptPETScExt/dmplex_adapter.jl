const _DMPLEX_LIB = PETSc.LibPETSc

mutable struct PETScDMPlexProblem{T,D}
    problem::Any
    comm::Any
    petsclib::Any
    dm::Any
    section::Any
    elementinfo::Any
    local_cell_ids::Vector{Int}
    local_vertex_nodes::Vector{Int}
    local_vertex_owned::BitVector
    serial_to_global::Vector{Int}
    serial_to_local::Vector{Int}
    serial_owned::BitVector
    fixed_mask::BitVector
    prescribed_values::Vector{T}
    owned_fixed_rows::Vector{Int}
    penalize_load::Bool
    load_matrix::Any
    body_force::Any
    tractions::Any
    cell_body_loads::Vector{Vector{T}}
    cell_traction_loads::Vector{Vector{T}}
    total_cells::Int
    density::Vector{T}
    active::Bool
end

function _dmplex_build_dm(pc, comm, cells, coords, dim::Int, nnodes::Int, num_corners::Int)
    rank = MPI.Comm_rank(comm)
    PetscInt = PETSc.inttype(pc)
    PetscReal = real(PETSc.scalartype(pc))
    cell_data = rank == 0 ? PetscInt.(cells) : PetscInt[]
    coord_data = rank == 0 ? PetscReal.(coords) : PetscReal[]
    raw = _DMPLEX_LIB.DMPlexCreateFromCellListPetsc(
        pc,
        comm,
        PetscInt(dim),
        PetscInt(rank == 0 ? length(cells) ÷ num_corners : 0),
        PetscInt(rank == 0 ? nnodes : 0),
        PetscInt(num_corners),
        _DMPLEX_LIB.PETSC_TRUE,
        cell_data,
        PetscInt(dim),
        coord_data,
    )
    serial_dm = PETSc.narrow(raw; own=true)
    try
        return PETSc.distribute(serial_dm; overlap=0)
    finally
        PETSc.destroy!(serial_dm)
    end
end

function _dmplex_validate_load_matrix(F, full_ndofs::Int; source::String)
    F isa AbstractMatrix || throw(
        ArgumentError(
            "PETScDMPlexProblem: $source must be an AbstractMatrix, got $(typeof(F))."
        ),
    )
    size(F, 1) == full_ndofs || throw(
        DimensionMismatch(
            "PETScDMPlexProblem: $source has $(size(F, 1)) rows; expected $full_ndofs."
        ),
    )
    size(F, 2) >= 1 || throw(
        ArgumentError("PETScDMPlexProblem: $source must have at least one load column.")
    )
    values = F isa SparseMatrixCSC ? nonzeros(F) : F
    all(x -> x isa Real && isfinite(x), values) || throw(
        ArgumentError("PETScDMPlexProblem: $source must contain only finite real values."),
    )
    return F
end

function _dmplex_load_matrix(problem, full_ndofs::Int, override)
    if override !== nothing
        problem isa TopOpt.TopOptProblems.MultiLoad && throw(
            ArgumentError(
                "PETScDMPlexProblem: supply load cases either through MultiLoad.F or the load_matrix keyword, not both.",
            ),
        )
        return _dmplex_validate_load_matrix(
            override, full_ndofs; source="load_matrix keyword"
        )
    end
    problem isa TopOpt.TopOptProblems.MultiLoad || return nothing
    return _dmplex_validate_load_matrix(problem.F, full_ndofs; source="MultiLoad.F")
end

function _dmplex_prescribed_values(problem, ch, ::Type{T}, full_ndofs::Int) where {T}
    length(ch.inhomogeneities) == length(ch.prescribed_dofs) || throw(
        DimensionMismatch(
            "PETScDMPlexProblem: constraint handler has $(length(ch.inhomogeneities)) inhomogeneities for $(length(ch.prescribed_dofs)) prescribed DOFs.",
        ),
    )
    values = zeros(T, full_ndofs)
    for (dof, value) in zip(ch.prescribed_dofs, ch.inhomogeneities)
        1 <= dof <= full_ndofs || throw(BoundsError(values, dof))
        val = convert(T, value)
        isfinite(val) || throw(
            ArgumentError(
                "PETScDMPlexProblem: prescribed value at DOF $dof must be finite, got $value.",
            ),
        )
        values[dof] = val
    end
    if any(!iszero, values) &&
        !(problem isa TopOpt.TopOptProblems.HeatTransferTopOptProblem)
        throw(
            ArgumentError(
                "PETScDMPlexProblem currently supports nonzero Dirichlet values only for heat-transfer problems; structural inhomogeneous Dirichlet BCs are not implemented.",
            ),
        )
    end
    return values
end

function _dmplex_load_case_count(prob::PETScDMPlexProblem)
    return prob.load_matrix === nothing ? 1 : size(prob.load_matrix, 2)
end

_dmplex_has_inhomogeneous(prob::PETScDMPlexProblem) = any(!iszero, prob.prescribed_values)

"""
    PETScDMPlexProblem(problem; comm=MPI.COMM_WORLD, petsclib=nothing,
                         load_matrix=nothing)

Build a distributed PETSc `DMPlex` from an existing continuum TopOpt problem
(`PointLoadCantilever`, `HeatConductionProblem`, or any other problem with a
single Ferrite DofHandler on a linear Q1 grid). Cells are created from the
Ferrite grid connectivity on rank 0 and distributed with PETSc's DMPlex
partitioning. Homogeneous Dirichlet BCs are supported for elasticity and heat;
nonzero Dirichlet values are supported for heat-transfer problems, while
structural inhomogeneous Dirichlet BCs fail fast. Pass `load_matrix` to provide
global serial right-hand-side columns explicitly; this is an alternative to
`MultiLoad.F` for structural problems and enables multi-load heat problems.

Each rank owns a subset of cells and stores one local design density per owned
cell. Use [`petsc_dmplex_forward`](@ref) for a distributed solve and
[`PETSc.destroy!`](@ref) to release the PETSc mesh and section.
"""
function PETScDMPlexProblem(
    problem::TopOpt.TopOptProblems.AbstractTopOptProblem;
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
    load_matrix=nothing,
    body_force=nothing,
    tractions=nothing,
)
    problem isa Union{
        TopOpt.TopOptProblems.StiffnessTopOptProblem,
        TopOpt.TopOptProblems.HeatTransferTopOptProblem,
    } || throw(
        ArgumentError(
            "PETScDMPlexProblem requires a continuum stiffness or heat-transfer TopOpt problem, got $(typeof(problem)).",
        ),
    )
    T = TopOpt.TopOptProblems.floattype(problem)
    dim = TopOpt.TopOptProblems.getdim(problem)
    dim in (2, 3) ||
        throw(ArgumentError("PETScDMPlexProblem supports 2D and 3D grids, got dim=$dim."))
    ch = problem.ch
    all(isnothing, ch.affine_inhomogeneities) ||
        throw(ArgumentError("PETScDMPlexProblem does not support affine constraints yet."))
    grid = ch.dh.grid
    ncells = Ferrite.getncells(grid)
    nnodes = Ferrite.getnnodes(grid)
    first_cell = Ferrite.getcells(grid, 1)
    num_corners = length(first_cell.nodes)
    num_corners == 2 ^ dim || throw(
        ArgumentError(
            "PETScDMPlexProblem currently supports linear Q1 cells with $(2 ^ dim) corners in $(dim)D, got $num_corners corners.",
        ),
    )
    cells = Int[]
    sizehint!(cells, ncells * num_corners)
    for c in 1:ncells
        cell = Ferrite.getcells(grid, c)
        length(cell.nodes) == num_corners || throw(
            ArgumentError(
                "PETScDMPlexProblem requires a single cell type; cell $c has $(length(cell.nodes)) corners, expected $num_corners.",
            ),
        )
        for node in cell.nodes
            push!(cells, Int(node) - 1)
        end
    end
    coords = Float64[]
    sizehint!(coords, nnodes * dim)
    for node in 1:nnodes
        x = Ferrite.getnodes(grid, node).x
        for d in 1:dim
            push!(coords, Float64(x[d]))
        end
    end

    pc = petsclib === nothing ? _petsc_lib(T) : petsclib
    PETSc.scalartype(pc) === T || throw(
        ArgumentError(
            "PETScDMPlexProblem: PETSc scalar type $(PETSc.scalartype(pc)) does not match the problem scalar type $T.",
        ),
    )
    _ensure_petsc_initialized!(pc)
    PetscInt = PETSc.inttype(pc)
    full_ndofs = TopOpt.TopOptProblems.ndofs(ch.dh)
    prescribed_values = _dmplex_prescribed_values(problem, ch, T, full_ndofs)
    load_data = _dmplex_load_matrix(problem, full_ndofs, load_matrix)
    dm = _dmplex_build_dm(pc, comm, cells, coords, dim, nnodes, num_corners)
    section = nothing
    try
        ndof_node = size(problem.metadata.node_dofs, 1)
        chart = _DMPLEX_LIB.DMPlexGetChart(pc, dm)
        vstart, vend = _DMPLEX_LIB.DMPlexGetDepthStratum(pc, dm, 0)
        cstart, cend = _DMPLEX_LIB.DMPlexGetHeightStratum(pc, dm, 0)
        section = _DMPLEX_LIB.PetscSectionCreate(pc, comm)
        _DMPLEX_LIB.PetscSectionSetChart(pc, section, chart[1], chart[2])
        for v in vstart:(vend - 1)
            _DMPLEX_LIB.PetscSectionSetDof(pc, section, v, PetscInt(ndof_node))
        end
        _DMPLEX_LIB.PetscSectionSetUp(pc, section)
        _DMPLEX_LIB.DMSetLocalSection(pc, dm, section)
        PETSc.setup!(dm)
        local_section = _DMPLEX_LIB.DMGetLocalSection(pc, dm)

        cnum_is = _DMPLEX_LIB.DMPlexGetCellNumbering(pc, dm)
        cnum_raw = _DMPLEX_LIB.ISGetIndices(pc, cnum_is)
        cnum = collect(Int, cnum_raw)
        _DMPLEX_LIB.ISRestoreIndices(pc, cnum_is, cnum_raw)
        vnum_is = _DMPLEX_LIB.DMPlexGetVertexNumbering(pc, dm)
        vnum_raw = _DMPLEX_LIB.ISGetIndices(pc, vnum_is)
        vnum = collect(Int, vnum_raw)
        _DMPLEX_LIB.ISRestoreIndices(pc, vnum_is, vnum_raw)
        ltog = _DMPLEX_LIB.DMGetLocalToGlobalMapping(pc, dm)
        gidx_raw = _DMPLEX_LIB.ISLocalToGlobalMappingGetIndices(pc, ltog)
        gidx = collect(Int, gidx_raw)
        _DMPLEX_LIB.ISLocalToGlobalMappingRestoreIndices(pc, ltog, gidx_raw)

        local_cell_points = collect(cstart:(cend - 1))
        length(cnum) == length(local_cell_points) || throw(
            DimensionMismatch(
                "DMPlex cell numbering has $(length(cnum)) entries for $(length(local_cell_points)) local cells.",
            ),
        )
        local_cell_ids = Int[]
        for (k, cell0) in enumerate(cnum)
            cell0 >= 0 || throw(
                ArgumentError(
                    "DMPlex returned ghost cell $cell0 in local cell list; overlap-free cell ownership is required.",
                ),
            )
            cellid = cell0 + 1
            1 <= cellid <= ncells || throw(
                ArgumentError(
                    "DMPlex cell number $cell0 is outside the Ferrite cell range 1:$ncells.",
                ),
            )
            push!(local_cell_ids, cellid)
        end

        local_vertex_points = collect(vstart:(vend - 1))
        length(vnum) == length(local_vertex_points) || throw(
            DimensionMismatch(
                "DMPlex vertex numbering has $(length(vnum)) entries for $(length(local_vertex_points)) local vertices.",
            ),
        )
        local_vertex_nodes = Int[]
        local_vertex_owned = falses(length(vnum))
        for (i, vid) in enumerate(vnum)
            node1 = vid >= 0 ? vid + 1 : -vid
            1 <= node1 <= nnodes || throw(
                ArgumentError(
                    "DMPlex vertex number $vid decodes to node $node1 outside 1:$nnodes.",
                ),
            )
            push!(local_vertex_nodes, node1)
            local_vertex_owned[i] = vid >= 0
        end
        serial_to_global = fill(-1, full_ndofs)
        serial_to_local = fill(-1, full_ndofs)
        serial_owned = falses(full_ndofs)
        for (i, vpoint) in enumerate(local_vertex_points)
            node1 = local_vertex_nodes[i]
            owned = local_vertex_owned[i]
            off = _DMPLEX_LIB.PetscSectionGetOffset(pc, local_section, vpoint)
            for comp in 1:ndof_node
                sdof = Int(problem.metadata.node_dofs[comp, node1])
                sdof > 0 || throw(
                    ArgumentError(
                        "Problem metadata has no serial DOF for node $node1 component $comp.",
                    ),
                )
                lidx = off + comp - 1
                serial_to_local[sdof] = lidx
                serial_to_global[sdof] = gidx[lidx + 1]
                serial_owned[sdof] = owned
            end
        end
        owned_total = MPI.Allreduce(count(serial_owned), +, comm)
        owned_total == full_ndofs || throw(
            ArgumentError(
                "DMPlex distributed ownership covers $owned_total DOFs, expected $full_ndofs.",
            ),
        )
        fixed_mask = falses(full_ndofs)
        for dof in ch.prescribed_dofs
            1 <= dof <= full_ndofs || throw(BoundsError(fixed_mask, dof))
            fixed_mask[dof] = true
        end
        owned_fixed_rows = Int[]
        for (i, node1) in enumerate(local_vertex_nodes)
            local_vertex_owned[i] || continue
            for comp in 1:ndof_node
                sdof = Int(problem.metadata.node_dofs[comp, node1])
                fixed_mask[sdof] || continue
                row = serial_to_global[sdof]
                row >= 0 ||
                    throw(ArgumentError("Missing PETSc global row for fixed DOF $sdof."))
                push!(owned_fixed_rows, row)
            end
        end
        elementinfo = TopOpt.TopOptProblems.ElementFEAInfo(problem)
        size(elementinfo.metadata.cell_dofs, 2) == ncells || throw(
            DimensionMismatch(
                "Problem metadata has $(size(elementinfo.metadata.cell_dofs, 2)) cells, expected $ncells.",
            ),
        )
        penalize_load = problem isa TopOpt.TopOptProblems.StiffnessTopOptProblem
        density = fill(convert(T, 0.5), length(local_cell_ids))
        cell_body_loads, cell_traction_loads = _dmplex_build_cell_loads(
            problem,
            elementinfo,
            local_cell_ids,
            body_force,
            tractions;
            structural=penalize_load,
        )
        PETSc.set_matrix_preallocate_skip!(dm, true)
        return PETScDMPlexProblem{T,dim}(
            problem,
            comm,
            pc,
            dm,
            section,
            elementinfo,
            local_cell_ids,
            local_vertex_nodes,
            local_vertex_owned,
            serial_to_global,
            serial_to_local,
            serial_owned,
            fixed_mask,
            prescribed_values,
            owned_fixed_rows,
            penalize_load,
            load_data,
            body_force,
            tractions,
            cell_body_loads,
            cell_traction_loads,
            ncells,
            density,
            true,
        )
    catch
        dm === nothing || PETSc.destroy!(dm)
        section === nothing || _DMPLEX_LIB.PetscSectionDestroy(pc, section)
        rethrow()
    end
end

function PETSc.destroy!(prob::PETScDMPlexProblem)
    prob.active || return nothing
    PETSc.destroy!(prob.dm)
    _DMPLEX_LIB.PetscSectionDestroy(prob.petsclib, prob.section)
    prob.active = false
    return nothing
end

function _dmplex_assemble_matrix!(
    prob::PETScDMPlexProblem{T,D},
    A;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    stiffness_factors=nothing,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    PETSc.fill!(A, zero(T))
    ei = prob.elementinfo
    cell_dofs = ei.metadata.cell_dofs
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        rows = Int[]
        sizehint!(rows, length(sdofs))
        for sdof in sdofs
            row = prob.serial_to_global[sdof]
            row >= 0 || throw(
                ArgumentError(
                    "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex local section.",
                ),
            )
            push!(rows, row)
        end
        rho = convert(T, density[k])
        px = if stiffness_factors === nothing
            xm + (one(T) - xm) * rho^p
        else
            convert(T, stiffness_factors[k])
        end
        Ke = TopOpt.TopOptProblems.rawmatrix(ei.Kes[cellid])
        Ke_data = Ke isa Symmetric ? Ke.data : Ke
        Kem = Matrix{T}(px .* Ke_data)
        mask = [prob.fixed_mask[d] for d in sdofs]
        if any(mask)
            for i in eachindex(mask), j in eachindex(mask)
                if mask[i] || mask[j]
                    Kem[i, j] = zero(T)
                end
            end
        end
        PETSc.set_values!(A, rows, rows, Kem; mode=_DMPLEX_LIB.ADD_VALUES)
    end
    for row in prob.owned_fixed_rows
        PETSc.set_values!(A, [row], [row], fill(one(T), 1, 1); mode=_DMPLEX_LIB.ADD_VALUES)
    end
    PETSc.assemble!(A)
    return A
end

function _dmplex_push_matrix_entry!(
    rows, vals, prob::PETScDMPlexProblem{T,D}, sdof::Int, value
) where {T,D}
    1 <= sdof <= length(prob.serial_owned) || throw(BoundsError(prob.serial_owned, sdof))
    prob.serial_owned[sdof] || return nothing
    prob.fixed_mask[sdof] && return nothing
    val = convert(T, value)
    iszero(val) && return nothing
    row = prob.serial_to_global[sdof]
    row >= 0 || throw(ArgumentError("Missing PETSc row for load DOF $sdof."))
    push!(rows, PETSc.inttype(prob.petsclib)(row))
    push!(vals, val)
    return nothing
end

function _dmplex_collect_load_matrix_rhs!(
    rows, vals, prob::PETScDMPlexProblem{T,D}, F, case_index::Int
) where {T,D}
    if F isa SparseMatrixCSC
        for idx in nzrange(F, case_index)
            _dmplex_push_matrix_entry!(rows, vals, prob, F.rowval[idx], F.nzval[idx])
        end
    else
        for dof in axes(F, 1)
            _dmplex_push_matrix_entry!(rows, vals, prob, Int(dof), F[dof, case_index])
        end
    end
    return nothing
end

function _dmplex_add_inhomogeneous_rhs!(
    rows,
    vals,
    prob::PETScDMPlexProblem{T,D};
    density,
    penalty::Real,
    xmin::Real,
    stiffness_factors=nothing,
) where {T,D}
    _dmplex_has_inhomogeneous(prob) || return nothing
    p = convert(T, penalty)
    xm = convert(T, xmin)
    ei = prob.elementinfo
    cell_dofs = ei.metadata.cell_dofs
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        any_fixed = false
        for sdof in sdofs
            if prob.fixed_mask[sdof] && !iszero(prob.prescribed_values[sdof])
                any_fixed = true
                break
            end
        end
        any_fixed || continue
        rho = convert(T, density[k])
        px = if stiffness_factors === nothing
            xm + (one(T) - xm) * rho^p
        else
            convert(T, stiffness_factors[k])
        end
        Ke = TopOpt.TopOptProblems.rawmatrix(ei.Kes[cellid])
        Ke_data = Ke isa Symmetric ? Ke.data : Ke
        for j in eachindex(sdofs)
            dj = sdofs[j]
            (prob.fixed_mask[dj] && !iszero(prob.prescribed_values[dj])) || continue
            v = prob.prescribed_values[dj]
            for i in eachindex(sdofs)
                di = sdofs[i]
                prob.fixed_mask[di] && continue
                val = -px * Ke_data[i, j] * v
                iszero(val) && continue
                row = prob.serial_to_global[di]
                row >= 0 || throw(ArgumentError("Missing PETSc row for lift DOF $di."))
                push!(rows, PETSc.inttype(prob.petsclib)(row))
                push!(vals, val)
            end
        end
    end
    for sdof in eachindex(prob.fixed_mask)
        prob.serial_owned[sdof] || continue
        prob.fixed_mask[sdof] || continue
        v = prob.prescribed_values[sdof]
        iszero(v) && continue
        row = prob.serial_to_global[sdof]
        row >= 0 || throw(ArgumentError("Missing PETSc row for fixed DOF $sdof."))
        push!(rows, PETSc.inttype(prob.petsclib)(row))
        push!(vals, v)
    end
    return nothing
end

function _dmplex_fill_rhs!(
    f,
    prob::PETScDMPlexProblem{T,D};
    case_index::Int=1,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    stiffness_factors=nothing,
    include_inhomogeneous::Bool=true,
) where {T,D}
    ncases = _dmplex_load_case_count(prob)
    1 <= case_index <= ncases ||
        throw(ArgumentError("load case index $case_index is outside 1:$ncases."))
    fill!(f, zero(T))
    pc = prob.petsclib
    PetscInt = PETSc.inttype(pc)
    rows = PetscInt[]
    vals = T[]
    if prob.load_matrix !== nothing
        _dmplex_collect_load_matrix_rhs!(rows, vals, prob, prob.load_matrix, case_index)
    else
        p = convert(T, penalty)
        xm = convert(T, xmin)
        ei = prob.elementinfo
        fixedload = ei.fixedload
        for sdof in eachindex(fixedload)
            prob.serial_owned[sdof] || continue
            prob.fixed_mask[sdof] && continue
            value = convert(T, fixedload[sdof])
            iszero(value) && continue
            row = prob.serial_to_global[sdof]
            row >= 0 || throw(ArgumentError("Missing PETSc row for load DOF $sdof."))
            push!(rows, PetscInt(row))
            push!(vals, value)
        end
        cell_dofs = ei.metadata.cell_dofs
        for (k, cellid) in enumerate(prob.local_cell_ids)
            fe = ei.fes[cellid]
            any(x -> !iszero(x), fe) || continue
            rho = convert(T, density[k])
            px = if stiffness_factors === nothing
                xm + (one(T) - xm) * rho^p
            else
                convert(T, stiffness_factors[k])
            end
            scale = prob.penalize_load ? px : one(T)
            sdofs = cell_dofs[:, cellid]
            for a in eachindex(fe)
                value0 = convert(T, fe[a])
                iszero(value0) && continue
                sdof = sdofs[a]
                prob.fixed_mask[sdof] && continue
                row = prob.serial_to_global[sdof]
                row >= 0 ||
                    throw(ArgumentError("Missing PETSc row for cell load DOF $sdof."))
                push!(rows, PetscInt(row))
                push!(vals, scale * value0)
            end
        end
    end
    include_inhomogeneous && _dmplex_add_inhomogeneous_rhs!(
        rows, vals, prob; density, penalty, xmin, stiffness_factors
    )
    if !isempty(rows)
        _DMPLEX_LIB.VecSetValues(
            pc, f, PetscInt(length(rows)), rows, vals, _DMPLEX_LIB.ADD_VALUES
        )
    end
    PETSc.assemble!(f)
    _dmplex_add_explicit_loads!(f, prob; density, penalty, xmin, stiffness_factors)
    return f
end

function _dmplex_add_explicit_loads!(
    f,
    prob::PETScDMPlexProblem{T,D};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    stiffness_factors=nothing,
    sign::T=one(T),
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    has_explicit = any(
        k ->
            any(!iszero, prob.cell_body_loads[k]) ||
            any(!iszero, prob.cell_traction_loads[k]),
        eachindex(prob.local_cell_ids),
    )
    has_explicit || return f
    lvec = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do barr
            fill!(barr, zero(T))
            for (k, cellid) in enumerate(prob.local_cell_ids)
                body = prob.cell_body_loads[k]
                traction = prob.cell_traction_loads[k]
                rho = convert(T, density[k])
                px = if stiffness_factors === nothing
                    xm + (one(T) - xm) * rho^p
                else
                    convert(T, stiffness_factors[k])
                end
                body_scale = prob.penalize_load ? px : one(T)
                sdofs = cell_dofs[:, cellid]
                for a in eachindex(sdofs)
                    value = body_scale * body[a] + traction[a]
                    iszero(value) && continue
                    sdof = sdofs[a]
                    prob.fixed_mask[sdof] && continue
                    lidx = prob.serial_to_local[sdof]
                    lidx >= 0 || throw(
                        ArgumentError(
                            "Serial DOF $sdof is not mapped to the DMPlex local section.",
                        ),
                    )
                    barr[lidx + 1] += sign * value
                end
            end
        end
        PETSc.local_to_global!(f, prob.dm, lvec; mode=PETSc.ADD_VALUES)
        PETSc.assemble!(f)
        return f
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmplex_build_rhs(
    prob::PETScDMPlexProblem{T,D};
    case_index::Int=1,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    stiffness_factors=nothing,
    include_inhomogeneous::Bool=true,
) where {T,D}
    f = PETSc.global_vec(prob.dm)
    try
        _dmplex_fill_rhs!(
            f,
            prob;
            case_index,
            density,
            penalty,
            xmin,
            stiffness_factors,
            include_inhomogeneous,
        )
        return f
    catch
        PETSc.destroy!(f)
        rethrow()
    end
end

function _dmplex_compliance_sensitivity!(
    prob::PETScDMPlexProblem{T,D},
    u_local;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    stiffness_factors=nothing,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    ei = prob.elementinfo
    cell_dofs = ei.metadata.cell_dofs
    local_obj = zero(T)
    grad = zeros(T, length(prob.local_cell_ids))
    PETSc.with_local_array!(u_local; read=true) do uarr
        for (k, cellid) in enumerate(prob.local_cell_ids)
            sdofs = cell_dofs[:, cellid]
            ue = Vector{T}(undef, length(sdofs))
            for (a, sdof) in enumerate(sdofs)
                lidx = prob.serial_to_local[sdof]
                lidx >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex local section.",
                    ),
                )
                ue[a] = uarr[lidx + 1]
            end
            Ke = TopOpt.TopOptProblems.rawmatrix(ei.Kes[cellid])
            Ke_data = Ke isa Symmetric ? Ke.data : Ke
            energy = dot(ue, Ke_data * ue)
            rho = convert(T, density[k])
            px = if stiffness_factors === nothing
                xm + (one(T) - xm) * rho^p
            else
                convert(T, stiffness_factors[k])
            end
            dpx = if stiffness_factors === nothing
                p * (one(T) - xm) * rho^(p - one(T))
            else
                one(T)
            end
            local_obj += px * energy
            load_energy = zero(T)
            if prob.penalize_load
                fe = ei.fes[cellid]
                for a in eachindex(fe)
                    load_energy += convert(T, fe[a]) * ue[a]
                end
                body = prob.cell_body_loads[k]
                for a in eachindex(body)
                    load_energy += body[a] * ue[a]
                end
            end
            grad[k] = dpx * (T(2) * load_energy - energy)
        end
    end
    return local_obj, grad
end

function _dmplex_owned_node_ids(prob::PETScDMPlexProblem)
    ids = Int[]
    for (i, node) in enumerate(prob.local_vertex_nodes)
        prob.local_vertex_owned[i] && push!(ids, node)
    end
    return ids
end

function _dmplex_local_solution(prob::PETScDMPlexProblem{T,D}, u_local) where {T,D}
    metadata = prob.elementinfo.metadata
    ndof_node = size(metadata.node_dofs, 1)
    owned = _dmplex_owned_node_ids(prob)
    values = Vector{T}(undef, ndof_node * length(owned))
    pos = 0
    PETSc.with_local_array!(u_local; read=true) do uarr
        for node in owned, comp in 1:ndof_node
            sdof = Int(metadata.node_dofs[comp, node])
            lidx = prob.serial_to_local[sdof]
            lidx >= 0 || throw(
                ArgumentError(
                    "Serial DOF $sdof of node $node is not mapped to the DMPlex local section.",
                ),
            )
            pos += 1
            values[pos] = uarr[lidx + 1]
        end
    end
    return values
end

function _dmplex_heat_objective(
    prob::PETScDMPlexProblem{T,D}, u_local, case_index::Int
) where {T,D}
    local_obj = zero(T)
    PETSc.with_local_array!(u_local; read=true) do uarr
        if prob.load_matrix !== nothing
            F = prob.load_matrix
            if F isa SparseMatrixCSC
                for idx in nzrange(F, case_index)
                    sdof = F.rowval[idx]
                    prob.serial_owned[sdof] || continue
                    val = convert(T, F.nzval[idx])
                    iszero(val) && continue
                    lidx = prob.serial_to_local[sdof]
                    lidx >= 0 || throw(
                        ArgumentError(
                            "Serial DOF $sdof is not mapped to the DMPlex local section.",
                        ),
                    )
                    local_obj += val * uarr[lidx + 1]
                end
            else
                for dof in axes(F, 1)
                    dof_int = Int(dof)
                    prob.serial_owned[dof_int] || continue
                    val = convert(T, F[dof_int, case_index])
                    iszero(val) && continue
                    lidx = prob.serial_to_local[dof_int]
                    lidx >= 0 || throw(
                        ArgumentError(
                            "Serial DOF $dof_int is not mapped to the DMPlex local section.",
                        ),
                    )
                    local_obj += val * uarr[lidx + 1]
                end
            end
        else
            fixedload = prob.elementinfo.fixedload
            for sdof in eachindex(fixedload)
                prob.serial_owned[sdof] || continue
                val = convert(T, fixedload[sdof])
                iszero(val) && continue
                lidx = prob.serial_to_local[sdof]
                lidx >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $sdof is not mapped to the DMPlex local section."
                    ),
                )
                local_obj += val * uarr[lidx + 1]
            end
        end
        cell_dofs = prob.elementinfo.metadata.cell_dofs
        for (k, cellid) in enumerate(prob.local_cell_ids)
            body = prob.cell_body_loads[k]
            traction = prob.cell_traction_loads[k]
            sdofs = cell_dofs[:, cellid]
            for a in eachindex(sdofs)
                value = body[a] + traction[a]
                iszero(value) && continue
                sdof = sdofs[a]
                prob.fixed_mask[sdof] && continue
                lidx = prob.serial_to_local[sdof]
                lidx >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $sdof is not mapped to the DMPlex local section."
                    ),
                )
                local_obj += value * uarr[lidx + 1]
            end
        end
    end
    return local_obj
end

function _dmplex_fill_adjoint_rhs!(
    f, prob::PETScDMPlexProblem{T,D}, case_index::Int
) where {T,D}
    fill!(f, zero(T))
    pc = prob.petsclib
    PetscInt = PETSc.inttype(pc)
    rows = PetscInt[]
    vals = T[]
    if prob.load_matrix !== nothing
        F = prob.load_matrix
        if F isa SparseMatrixCSC
            for idx in nzrange(F, case_index)
                _dmplex_push_matrix_entry!(rows, vals, prob, F.rowval[idx], -F.nzval[idx])
            end
        else
            for dof in axes(F, 1)
                _dmplex_push_matrix_entry!(rows, vals, prob, Int(dof), -F[dof, case_index])
            end
        end
    else
        fixedload = prob.elementinfo.fixedload
        for sdof in eachindex(fixedload)
            prob.serial_owned[sdof] || continue
            prob.fixed_mask[sdof] && continue
            value = -convert(T, fixedload[sdof])
            iszero(value) && continue
            row = prob.serial_to_global[sdof]
            row >= 0 || throw(ArgumentError("Missing PETSc row for adjoint DOF $sdof."))
            push!(rows, PetscInt(row))
            push!(vals, value)
        end
    end
    if !isempty(rows)
        _DMPLEX_LIB.VecSetValues(
            pc, f, PetscInt(length(rows)), rows, vals, _DMPLEX_LIB.ADD_VALUES
        )
    end
    PETSc.assemble!(f)
    _dmplex_add_explicit_loads!(f, prob; sign=-one(T))
    return f
end

function _dmplex_heat_inhomogeneous_gradient!(
    prob::PETScDMPlexProblem{T,D},
    u_local,
    λ_local;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    ei = prob.elementinfo
    cell_dofs = ei.metadata.cell_dofs
    grad = zeros(T, length(prob.local_cell_ids))
    PETSc.with_local_array!(u_local; read=true) do uarr
        PETSc.with_local_array!(λ_local; read=true) do larr
            for (k, cellid) in enumerate(prob.local_cell_ids)
                sdofs = cell_dofs[:, cellid]
                ue = Vector{T}(undef, length(sdofs))
                λe = Vector{T}(undef, length(sdofs))
                for (a, sdof) in enumerate(sdofs)
                    lidx = prob.serial_to_local[sdof]
                    lidx >= 0 || throw(
                        ArgumentError(
                            "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex local section.",
                        ),
                    )
                    ue[a] = uarr[lidx + 1]
                    λe[a] = larr[lidx + 1]
                end
                Ke = TopOpt.TopOptProblems.rawmatrix(ei.Kes[cellid])
                Ke_data = Ke isa Symmetric ? Ke.data : Ke
                energy = dot(λe, Ke_data * ue)
                rho = convert(T, density[k])
                dpx = p * (one(T) - xm) * rho^(p - one(T))
                grad[k] = dpx * energy
            end
        end
    end
    return grad
end

function _dmplex_case_sensitivity!(
    prob::PETScDMPlexProblem{T,D},
    b,
    u,
    u_local,
    ksp,
    adjoint_rhs,
    adjoint_solution,
    adjoint_local;
    case_index::Int=1,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    inhomogeneous::Bool=false,
    stiffness_factors=nothing,
) where {T,D}
    PETSc.solve!(u, ksp, b)
    PETSc.global_to_local!(u_local, prob.dm, u)
    if !inhomogeneous
        return _dmplex_compliance_sensitivity!(
            prob, u_local; density, penalty, xmin, stiffness_factors
        )
    end
    obj = _dmplex_heat_objective(prob, u_local, case_index)
    _dmplex_fill_adjoint_rhs!(adjoint_rhs, prob, case_index)
    PETSc.solve!(adjoint_solution, ksp, adjoint_rhs)
    PETSc.global_to_local!(adjoint_local, prob.dm, adjoint_solution)
    grad = _dmplex_heat_inhomogeneous_gradient!(
        prob, u_local, adjoint_local; density, penalty, xmin
    )
    return obj, grad
end

"""
    petsc_dmplex_forward(prob; density=prob.density, penalty=3.0, xmin=1e-3)

Run one distributed PETSc DMPlex forward solve on a `PETScDMPlexProblem` and
return weighted `compliance`, `compliance_by_case`, local owned-cell `gradient`,
`volume_fraction`, and `load_weights`. The `density` argument contains one value
per locally owned cell. For a `MultiLoad` problem, load cases are the columns of
`problem.F`; otherwise there is one load case built from the TopOpt loads.
"""
function _dmplex_forward(
    prob::PETScDMPlexProblem{T,D};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    load_weights=nothing,
    stiffness_factors=nothing,
    petsc_prefix::AbstractString="",
) where {T,D}
    prob.active || throw(
        ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it before solving."),
    )
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    if stiffness_factors !== nothing
        length(stiffness_factors) == length(prob.density) || throw(
            DimensionMismatch(
                "stiffness_factors must have $(length(prob.density)) local entries on this rank, got $(length(stiffness_factors)).",
            ),
        )
        all(x -> isfinite(x) && x >= zero(T), stiffness_factors) ||
            throw(ArgumentError("stiffness_factors must be finite and nonnegative."))
    end
    ncases = _dmplex_load_case_count(prob)
    weights = _petsc_load_weights(T, ncases, load_weights)
    inhomogeneous = _dmplex_has_inhomogeneous(prob)
    A = PETSc.PetscMat(prob.dm)
    b_cases = PETSc.PetscVec[]
    u = PETSc.global_vec(prob.dm)
    u_local = nothing
    ksp = nothing
    adjoint_rhs = nothing
    adjoint_solution = nothing
    adjoint_local = nothing
    try
        _dmplex_assemble_matrix!(prob, A; density, penalty, xmin, stiffness_factors)
        ksp = PETSc.KSP(A; prefix=String(petsc_prefix), ksp_opts...)
        for c in 1:ncases
            push!(
                b_cases,
                _dmplex_build_rhs(
                    prob; case_index=c, density, penalty, xmin, stiffness_factors
                ),
            )
        end
        u_local = PETSc.local_vec(prob.dm)
        if inhomogeneous
            adjoint_rhs = PETSc.global_vec(prob.dm)
            adjoint_solution = PETSc.global_vec(prob.dm)
            adjoint_local = PETSc.local_vec(prob.dm)
        end
        local_obj = zero(T)
        local_cases = zeros(T, ncases)
        grad = zeros(T, length(prob.density))
        solutions = Vector{Vector{T}}()
        for (c, b) in enumerate(b_cases)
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
                density,
                penalty,
                xmin,
                inhomogeneous,
                stiffness_factors,
            )
            local_cases[c] = case_obj
            local_obj += weights[c] * case_obj
            grad .+= weights[c] .* case_grad
            push!(solutions, _dmplex_local_solution(prob, u_local))
        end
        g_obj = MPI.Allreduce(local_obj, +, prob.comm)
        g_cases = [MPI.Allreduce(value, +, prob.comm) for value in local_cases]
        g_vol = MPI.Allreduce(sum(density), +, prob.comm) / convert(T, prob.total_cells)
        return (;
            compliance=g_obj,
            compliance_by_case=g_cases,
            gradient=grad,
            volume_fraction=g_vol,
            load_weights=weights,
            solution=solutions[1],
            solutions=solutions,
        )
    finally
        adjoint_local === nothing || PETSc.destroy!(adjoint_local)
        adjoint_solution === nothing || PETSc.destroy!(adjoint_solution)
        adjoint_rhs === nothing || PETSc.destroy!(adjoint_rhs)
        u_local === nothing || PETSc.destroy!(u_local)
        ksp === nothing || PETSc.destroy!(ksp)
        for b in b_cases
            PETSc.destroy!(b)
        end
        PETSc.destroy!(u)
        PETSc.destroy!(A)
    end
end

function petsc_dmplex_forward(prob::PETScDMPlexProblem; kwargs...)
    return _dmplex_forward(prob; kwargs...)
end
