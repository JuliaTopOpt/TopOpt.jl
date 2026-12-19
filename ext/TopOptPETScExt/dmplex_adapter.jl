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
    owned_fixed_rows::Vector{Int}
    penalize_load::Bool
    load_matrix::Any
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

function _dmplex_load_matrix(problem, full_ndofs::Int)
    problem isa TopOpt.TopOptProblems.MultiLoad || return nothing
    F = problem.F
    F isa AbstractMatrix || throw(
        ArgumentError(
            "PETScDMPlexProblem: MultiLoad.F must be an AbstractMatrix, got $(typeof(F)).",
        ),
    )
    size(F, 1) == full_ndofs || throw(
        DimensionMismatch(
            "PETScDMPlexProblem: MultiLoad.F has $(size(F, 1)) rows; expected $full_ndofs.",
        ),
    )
    size(F, 2) >= 1 || throw(
        ArgumentError(
            "PETScDMPlexProblem: MultiLoad.F must have at least one load column."
        ),
    )
    values = F isa SparseMatrixCSC ? nonzeros(F) : F
    all(x -> x isa Real && isfinite(x), values) || throw(
        ArgumentError(
            "PETScDMPlexProblem: MultiLoad.F must contain only finite real values."
        ),
    )
    return F
end

function _dmplex_load_case_count(prob::PETScDMPlexProblem)
    return prob.load_matrix === nothing ? 1 : size(prob.load_matrix, 2)
end

"""
    PETScDMPlexProblem(problem; comm=MPI.COMM_WORLD, petsclib=nothing)

Build a distributed PETSc `DMPlex` from an existing continuum TopOpt problem
(`PointLoadCantilever`, `HeatConductionProblem`, or any other problem with a
single Ferrite DofHandler on a linear Q1 grid). Cells are created from the
Ferrite grid connectivity on rank 0 and distributed with PETSc's DMPlex
partitioning. The adapter currently supports homogeneous Dirichlet BCs; a
problem with nonzero prescribed values fails fast.

Each rank owns a subset of cells and stores one local design density per owned
cell. Use [`petsc_dmplex_forward`](@ref) for a distributed solve and
[`PETSc.destroy!`](@ref) to release the PETSc mesh and section.
"""
function PETScDMPlexProblem(
    problem::TopOpt.TopOptProblems.AbstractTopOptProblem;
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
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
    all(iszero, ch.inhomogeneities) || throw(
        ArgumentError(
            "PETScDMPlexProblem currently supports homogeneous Dirichlet BCs only; nonzero prescribed values were supplied.",
        ),
    )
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
    load_matrix = _dmplex_load_matrix(problem, full_ndofs)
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
            owned_fixed_rows,
            penalize_load,
            load_matrix,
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
        px = xm + (one(T) - xm) * rho^p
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

function _dmplex_add_load_matrix_rhs!(
    f, prob::PETScDMPlexProblem{T,D}, F, case_index::Int
) where {T,D}
    pc = prob.petsclib
    PetscInt = PETSc.inttype(pc)
    rows = PetscInt[]
    vals = T[]
    function add_entry(dof::Int, value)
        1 <= dof <= length(prob.serial_owned) || throw(BoundsError(prob.serial_owned, dof))
        prob.serial_owned[dof] || return nothing
        prob.fixed_mask[dof] && return nothing
        val = convert(T, value)
        iszero(val) && return nothing
        row = prob.serial_to_global[dof]
        row >= 0 || throw(ArgumentError("Missing PETSc row for load DOF $dof."))
        push!(rows, PetscInt(row))
        push!(vals, val)
        return nothing
    end
    if F isa SparseMatrixCSC
        for idx in nzrange(F, case_index)
            add_entry(F.rowval[idx], F.nzval[idx])
        end
    else
        for dof in axes(F, 1)
            add_entry(Int(dof), F[dof, case_index])
        end
    end
    if !isempty(rows)
        _DMPLEX_LIB.VecSetValues(
            pc, f, PetscInt(length(rows)), rows, vals, _DMPLEX_LIB.ADD_VALUES
        )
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
) where {T,D}
    ncases = _dmplex_load_case_count(prob)
    1 <= case_index <= ncases ||
        throw(ArgumentError("load case index $case_index is outside 1:$ncases."))
    fill!(f, zero(T))
    if prob.load_matrix !== nothing
        _dmplex_add_load_matrix_rhs!(f, prob, prob.load_matrix, case_index)
        PETSc.assemble!(f)
        return f
    end
    p = convert(T, penalty)
    xm = convert(T, xmin)
    pc = prob.petsclib
    PetscInt = PETSc.inttype(pc)
    rows = PetscInt[]
    vals = T[]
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
        px = xm + (one(T) - xm) * rho^p
        scale = prob.penalize_load ? px : one(T)
        sdofs = cell_dofs[:, cellid]
        for a in eachindex(fe)
            value0 = convert(T, fe[a])
            iszero(value0) && continue
            sdof = sdofs[a]
            prob.fixed_mask[sdof] && continue
            row = prob.serial_to_global[sdof]
            row >= 0 || throw(ArgumentError("Missing PETSc row for cell load DOF $sdof."))
            push!(rows, PetscInt(row))
            push!(vals, scale * value0)
        end
    end
    if !isempty(rows)
        _DMPLEX_LIB.VecSetValues(
            pc, f, PetscInt(length(rows)), rows, vals, _DMPLEX_LIB.ADD_VALUES
        )
    end
    PETSc.assemble!(f)
    return f
end

function _dmplex_build_rhs(
    prob::PETScDMPlexProblem{T,D};
    case_index::Int=1,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
) where {T,D}
    f = PETSc.global_vec(prob.dm)
    try
        _dmplex_fill_rhs!(f, prob; case_index, density, penalty, xmin)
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
            px = xm + (one(T) - xm) * rho^p
            dpx = p * (one(T) - xm) * rho^(p - one(T))
            local_obj += px * energy
            load_energy = zero(T)
            if prob.penalize_load
                fe = ei.fes[cellid]
                for a in eachindex(fe)
                    load_energy += convert(T, fe[a]) * ue[a]
                end
            end
            grad[k] = dpx * (T(2) * load_energy - energy)
        end
    end
    return local_obj, grad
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
) where {T,D}
    prob.active || throw(
        ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it before solving."),
    )
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    ncases = _dmplex_load_case_count(prob)
    weights = _petsc_load_weights(T, ncases, load_weights)
    A = PETSc.PetscMat(prob.dm)
    b_cases = PETSc.PetscVec[]
    u = PETSc.global_vec(prob.dm)
    u_local = nothing
    ksp = nothing
    try
        _dmplex_assemble_matrix!(prob, A; density, penalty, xmin)
        ksp = PETSc.KSP(A; ksp_opts...)
        for c in 1:ncases
            push!(b_cases, _dmplex_build_rhs(prob; case_index=c, density, penalty, xmin))
        end
        u_local = PETSc.local_vec(prob.dm)
        local_obj = zero(T)
        local_cases = zeros(T, ncases)
        grad = zeros(T, length(prob.density))
        for (c, b) in enumerate(b_cases)
            PETSc.solve!(u, ksp, b)
            PETSc.global_to_local!(u_local, prob.dm, u)
            case_obj, case_grad = _dmplex_compliance_sensitivity!(
                prob, u_local; density, penalty, xmin
            )
            local_cases[c] = case_obj
            local_obj += weights[c] * case_obj
            grad .+= weights[c] .* case_grad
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
        )
    finally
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
