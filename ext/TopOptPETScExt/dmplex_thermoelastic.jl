mutable struct _PETScDMPlexThermoLayout{T}
    pc::Any
    dm::Any
    section::Any
    ndof_mech::Int
    ndof_mixed::Int
    nnodes::Int
    serial_to_local_mech::Vector{Int}
    serial_to_global_mech::Vector{Int}
    mech_sdof_node::Vector{Int}
    node_to_local_temp::Vector{Int}
    node_to_global_temp::Vector{Int}
    fixed_u_rows::Vector{Int}
    fixed_T_entries::Vector{Tuple{Int,Int,Int}}
    owned_nodes::Vector{Int}
    active::Bool
end

mutable struct PETScDMPlexThermoElasticProblem{T,D}
    base::PETScDMPlexProblem{T,D}
    k::T
    alpha::T
    Tref::T
    E::T
    nu::T
    fixed_T_nodes::BitVector
    fixed_T_values::Vector{T}
    heat_loads::Vector{T}
    density::Vector{T}
    layout::_PETScDMPlexThermoLayout{T}
    active::Bool
end

function _dmplex_parse_fixed_T(fixed_T, nnodes::Int, ::Type{T}) where {T}
    mask = falses(nnodes)
    values = zeros(T, nnodes)
    fixed_T === nothing && return mask, values
    if fixed_T isa Function
        for node in 1:nnodes
            v = fixed_T(node, 1)
            v isa Bool || throw(
                ArgumentError(
                    "fixed_T predicate must return Bool for node $node, got $(typeof(v)).",
                ),
            )
            mask[node] = v
        end
        return mask, values
    end
    if fixed_T isa AbstractDict
        for (key, value) in fixed_T
            node = if key isa Integer
                Int(key)
            elseif key isa Tuple && length(key) == 2 && key[1] isa Integer
                Int(key[2]) == 1 || throw(
                    ArgumentError(
                        "DMPlex temperature has one component; got comp=$(key[2])."
                    ),
                )
                Int(key[1])
            else
                throw(
                    ArgumentError(
                        "fixed_T dictionary keys must be node ids or (node, comp) pairs, got $(repr(key)).",
                    ),
                )
            end
            1 <= node <= nnodes ||
                throw(ArgumentError("fixed_T node $node is outside 1:$nnodes."))
            val = convert(T, value)
            isfinite(val) ||
                throw(ArgumentError("fixed_T value at node $node must be finite."))
            mask[node] = true
            values[node] = val
        end
        return mask, values
    end
    if fixed_T isa AbstractVector || fixed_T isa AbstractSet
        for entry in fixed_T
            entry isa Integer || throw(
                ArgumentError(
                    "fixed_T collection entries must be integer node ids, got $(typeof(entry)).",
                ),
            )
            node = Int(entry)
            1 <= node <= nnodes ||
                throw(ArgumentError("fixed_T node $node is outside 1:$nnodes."))
            mask[node] = true
        end
        return mask, values
    end
    return throw(
        ArgumentError(
            "fixed_T must be nothing, a predicate (node, comp)->Bool, a dictionary, or a collection of node ids; got $(typeof(fixed_T)).",
        ),
    )
end

function _dmplex_parse_heat_loads(heat_loads, nnodes::Int, fixed_mask, ::Type{T}) where {T}
    values = zeros(T, nnodes)
    heat_loads === nothing && return values
    if heat_loads isa AbstractVector
        if length(heat_loads) == nnodes
            for node in 1:nnodes
                val = convert(T, heat_loads[node])
                isfinite(val) ||
                    throw(ArgumentError("heat load at node $node must be finite."))
                values[node] = val
            end
            return values
        end
        for entry in heat_loads
            entry isa Tuple && length(entry) == 2 || throw(
                ArgumentError(
                    "heat_loads entries must be (node, value) pairs or a length-$nnodes vector of nodal loads.",
                ),
            )
            node = Int(entry[1])
            1 <= node <= nnodes ||
                throw(ArgumentError("heat load node $node is outside 1:$nnodes."))
            val = convert(T, entry[2])
            isfinite(val) || throw(ArgumentError("heat load at node $node must be finite."))
            values[node] = val
        end
        return values
    end
    if heat_loads isa AbstractDict
        for (key, value) in heat_loads
            node = key isa Integer ? Int(key) : Int(key[1])
            1 <= node <= nnodes ||
                throw(ArgumentError("heat load node $node is outside 1:$nnodes."))
            val = convert(T, value)
            isfinite(val) || throw(ArgumentError("heat load at node $node must be finite."))
            values[node] = val
        end
        return values
    end
    return throw(
        ArgumentError(
            "heat_loads must be nothing, a dictionary, a vector of (node, value) pairs, or a length-$nnodes nodal vector.",
        ),
    )
end

function _dmplex_build_thermo_layout(
    base::PETScDMPlexProblem{T,D}, fixed_T_nodes::BitVector
) where {T,D}
    metadata = base.elementinfo.metadata
    ndof_mech = size(metadata.node_dofs, 1)
    ndof_mech == D || throw(
        ArgumentError(
            "DMPlex thermoelasticity requires D mechanical components per node, got $ndof_mech for D=$D.",
        ),
    )
    nnodes = size(metadata.node_dofs, 2)
    length(fixed_T_nodes) == nnodes || throw(
        DimensionMismatch(
            "fixed_T mask has length $(length(fixed_T_nodes)); expected $nnodes nodes."
        ),
    )
    ndof_mixed = D + 1
    pc = base.petsclib
    comm = base.comm
    dm = PETSc.clone(base.dm)
    section = nothing
    try
        chart = _DMPLEX_LIB.DMPlexGetChart(pc, dm)
        vstart, vend = _DMPLEX_LIB.DMPlexGetDepthStratum(pc, dm, 0)
        section = _DMPLEX_LIB.PetscSectionCreate(pc, comm)
        _DMPLEX_LIB.PetscSectionSetChart(pc, section, chart[1], chart[2])
        PetscInt = PETSc.inttype(pc)
        for v in vstart:(vend - 1)
            _DMPLEX_LIB.PetscSectionSetDof(pc, section, v, PetscInt(ndof_mixed))
        end
        _DMPLEX_LIB.PetscSectionSetUp(pc, section)
        _DMPLEX_LIB.DMSetLocalSection(pc, dm, section)
        PETSc.setup!(dm)
        local_section = _DMPLEX_LIB.DMGetLocalSection(pc, dm)
        ltog = _DMPLEX_LIB.DMGetLocalToGlobalMapping(pc, dm)
        gidx_raw = _DMPLEX_LIB.ISLocalToGlobalMappingGetIndices(pc, ltog)
        gidx = collect(Int, gidx_raw)
        _DMPLEX_LIB.ISLocalToGlobalMappingRestoreIndices(pc, ltog, gidx_raw)
        vnum_is = _DMPLEX_LIB.DMPlexGetVertexNumbering(pc, dm)
        vnum_raw = _DMPLEX_LIB.ISGetIndices(pc, vnum_is)
        vnum = collect(Int, vnum_raw)
        _DMPLEX_LIB.ISRestoreIndices(pc, vnum_is, vnum_raw)
        local_vertex_points = collect(vstart:(vend - 1))
        length(local_vertex_points) == length(base.local_vertex_nodes) || throw(
            DimensionMismatch(
                "DMPlex thermo clone has $(length(local_vertex_points)) vertices; base has $(length(base.local_vertex_nodes)).",
            ),
        )
        full_ndofs = length(base.serial_to_global)
        slm = fill(-1, full_ndofs)
        sgm = fill(-1, full_ndofs)
        sdof_node = zeros(Int, full_ndofs)
        for node in 1:nnodes, comp in 1:ndof_mech
            sdof = Int(metadata.node_dofs[comp, node])
            sdof_node[sdof] = node
        end
        nlt = fill(-1, nnodes)
        ngt = fill(-1, nnodes)
        for (i, vpoint) in enumerate(local_vertex_points)
            vid = vnum[i]
            node1 = vid >= 0 ? vid + 1 : -vid
            node1 == base.local_vertex_nodes[i] || throw(
                ArgumentError(
                    "DMPlex thermo clone vertex numbering mismatch at local vertex $i."
                ),
            )
            off = Int(_DMPLEX_LIB.PetscSectionGetOffset(pc, local_section, vpoint))
            for comp in 1:ndof_mech
                sdof = Int(metadata.node_dofs[comp, node1])
                lidx = off + comp - 1
                slm[sdof] = lidx
                sgm[sdof] = gidx[lidx + 1]
            end
            lidx_t = off + ndof_mech
            nlt[node1] = lidx_t
            ngt[node1] = gidx[lidx_t + 1]
        end
        fixed_u_rows = Int[]
        fixed_T_entries = Tuple{Int,Int,Int}[]
        owned_nodes = Int[]
        for (i, node) in enumerate(base.local_vertex_nodes)
            base.local_vertex_owned[i] || continue
            push!(owned_nodes, node)
            for comp in 1:ndof_mech
                sdof = Int(metadata.node_dofs[comp, node])
                base.fixed_mask[sdof] || continue
                push!(fixed_u_rows, sgm[sdof])
            end
            if fixed_T_nodes[node]
                push!(fixed_T_entries, (ngt[node], nlt[node], node))
            end
        end
        PETSc.set_matrix_preallocate_skip!(dm, true)
        return _PETScDMPlexThermoLayout{T}(
            pc,
            dm,
            section,
            ndof_mech,
            ndof_mixed,
            nnodes,
            slm,
            sgm,
            sdof_node,
            nlt,
            ngt,
            fixed_u_rows,
            fixed_T_entries,
            owned_nodes,
            true,
        )
    catch
        dm === nothing || PETSc.destroy!(dm)
        section === nothing || _DMPLEX_LIB.PetscSectionDestroy(pc, section)
        rethrow()
    end
end

function _destroy_thermo_layout!(layout::_PETScDMPlexThermoLayout)
    layout.active || return nothing
    PETSc.destroy!(layout.dm)
    _DMPLEX_LIB.PetscSectionDestroy(layout.pc, layout.section)
    layout.active = false
    return nothing
end

"""
    PETScDMPlexThermoElasticProblem(problem; k, alpha=1e-5, Tref=0.0,
        fixed_T=nothing, heat_loads=nothing, comm=MPI.COMM_WORLD,
        petsclib=nothing, load_matrix=nothing, body_force=nothing,
        tractions=nothing)

Build a monolithic DMPlex thermoelastic problem from a structural continuum
TopOpt problem. The mechanical equation is `K_u u - B(T - Tref) = f` and the
thermal equation is `K_T T = q`, both using the same SIMP stiffness factor.
`fixed_T` accepts a predicate `(node, comp) -> Bool`, a collection of 1-based
Ferrite node ids held at zero, or a dictionary mapping node ids or
`(node, comp)` keys to prescribed temperatures. `heat_loads` accepts a length
`nnodes` nodal vector, a dictionary `node => value`, or a vector of
`(node, value)` pairs.
"""
function PETScDMPlexThermoElasticProblem(
    problem::TopOpt.TopOptProblems.AbstractTopOptProblem;
    k::Real,
    alpha::Real=1.0e-5,
    Tref::Real=0.0,
    fixed_T=nothing,
    heat_loads=nothing,
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
    load_matrix=nothing,
    body_force=nothing,
    tractions=nothing,
)
    T = TopOpt.TopOptProblems.floattype(problem)
    k_t = convert(T, k)
    alpha_t = convert(T, alpha)
    Tref_t = convert(T, Tref)
    isfinite(k_t) && k_t > zero(T) ||
        throw(ArgumentError("thermal conductivity k must be finite and positive."))
    isfinite(alpha_t) || throw(ArgumentError("thermal expansion alpha must be finite."))
    isfinite(Tref_t) || throw(ArgumentError("reference temperature Tref must be finite."))
    base = PETScDMPlexProblem(problem; comm, petsclib, load_matrix, body_force, tractions)
    try
        base.penalize_load || throw(
            ArgumentError(
                "PETScDMPlexThermoElasticProblem requires a structural TopOpt problem."
            ),
        )
        nnodes = size(base.elementinfo.metadata.node_dofs, 2)
        fixed_mask, fixed_values = _dmplex_parse_fixed_T(fixed_T, nnodes, T)
        loads = _dmplex_parse_heat_loads(heat_loads, nnodes, fixed_mask, T)
        for node in 1:nnodes
            if fixed_mask[node] && !iszero(loads[node])
                throw(
                    ArgumentError(
                        "heat load at fixed-temperature node $node is not allowed."
                    ),
                )
            end
        end
        layout = _dmplex_build_thermo_layout(base, fixed_mask)
        E = convert(T, TopOpt.TopOptProblems.getE(problem))
        nu = convert(T, TopOpt.TopOptProblems.getν(problem))
        E > zero(T) || throw(ArgumentError("problem Young's modulus must be positive."))
        isfinite(nu) && abs(nu) < T(0.5) ||
            throw(ArgumentError("problem Poisson ratio must satisfy |nu| < 0.5."))
        D = TopOpt.TopOptProblems.getdim(problem)
        return PETScDMPlexThermoElasticProblem{T,D}(
            base,
            k_t,
            alpha_t,
            Tref_t,
            E,
            nu,
            fixed_mask,
            fixed_values,
            loads,
            copy(base.density),
            layout,
            true,
        )
    catch
        PETSc.destroy!(base)
        rethrow()
    end
end

function PETSc.destroy!(prob::PETScDMPlexThermoElasticProblem)
    prob.active || return nothing
    prob.layout.active && _destroy_thermo_layout!(prob.layout)
    PETSc.destroy!(prob.base)
    prob.active = false
    return nothing
end

function _dmplex_thermo_cell_data(prob::PETScDMPlexThermoElasticProblem{T,D}) where {T,D}
    base = prob.base
    layout = prob.layout
    metadata = base.elementinfo.metadata
    cell_dofs = metadata.cell_dofs
    grid = base.problem.ch.dh.grid
    cv = deepcopy(base.elementinfo.cellvalues)
    λ = prob.E * prob.nu / ((one(T) + prob.nu) * (one(T) - T(2) * prob.nu))
    μ = prob.E / (T(2) * (one(T) + prob.nu))
    β = prob.alpha * (T(3) * λ + T(2) * μ)
    nlocal_cells = length(base.local_cell_ids)
    cell_A0 = Vector{Matrix{T}}(undef, nlocal_cells)
    cell_bref = Vector{Vector{T}}(undef, nlocal_cells)
    cell_fpen = Vector{Vector{T}}(undef, nlocal_cells)
    for (k, cellid) in enumerate(base.local_cell_ids)
        cell = Ferrite.getcells(grid, cellid)
        coords = zeros(Ferrite.Vec{D,T}, length(cell.nodes))
        Ferrite.getcoordinates!(coords, grid, cellid)
        Ferrite.reinit!(cv, coords)
        nb = Ferrite.getnbasefunctions(cv)
        nloc = nb * (D + 1)
        sdofs = cell_dofs[:, cellid]
        size(sdofs, 1) == nb * D || throw(
            DimensionMismatch(
                "cell $cellid has $(size(sdofs, 1)) mechanical DOFs; expected $(nb * D).",
            ),
        )
        Ke_raw = TopOpt.TopOptProblems.rawmatrix(base.elementinfo.Kes[cellid])
        Ke = Matrix{T}(Ke_raw isa Symmetric ? Ke_raw.data : Ke_raw)
        size(Ke) == (nb * D, nb * D) || throw(
            DimensionMismatch(
                "cell $cellid stiffness has size $(size(Ke)); expected ($(nb * D), $(nb * D)).",
            ),
        )
        Kt = zeros(T, nb, nb)
        B = zeros(T, nb * D, nb)
        bref = zeros(T, nb * D)
        for qp in 1:Ferrite.getnquadpoints(cv)
            dV = convert(T, Ferrite.getdetJdV(cv, qp))
            N = [convert(T, Ferrite.shape_value(cv, qp, a)) for a in 1:nb]
            grads = [zeros(T, D) for _ in 1:nb]
            for a in 1:nb
                g = Ferrite.shape_gradient(cv, qp, a)
                for dir in 1:D
                    grads[a][dir] = convert(T, g[dir])
                end
            end
            for a in 1:nb, b in 1:nb
                Kt[a, b] += prob.k * dot(grads[a], grads[b]) * dV
            end
            for a in 1:nb, comp in 1:D
                tr_eps = grads[a][comp]
                i = (a - 1) * D + comp
                bref[i] += β * tr_eps * dV
                for b in 1:nb
                    B[i, b] += β * tr_eps * N[b] * dV
                end
            end
        end
        A0 = zeros(T, nloc, nloc)
        for a in 1:nb, b in 1:nb
            for α in 1:D, γ in 1:D
                ia = (a - 1) * (D + 1) + α
                ib = (b - 1) * (D + 1) + γ
                A0[ia, ib] += Ke[(a - 1) * D + α, (b - 1) * D + γ]
            end
            ta = (a - 1) * (D + 1) + D + 1
            tb = (b - 1) * (D + 1) + D + 1
            A0[ta, tb] += Kt[a, b]
            for α in 1:D
                ia = (a - 1) * (D + 1) + α
                A0[ia, tb] -= B[(a - 1) * D + α, b]
            end
        end
        # Zero fixed-equation rows while keeping columns so prescribed
        # temperatures couple into free mechanical/thermal rows.
        for a in 1:nb
            node = layout.mech_sdof_node[sdofs[(a - 1) * D + 1]]
            for comp in 1:D
                sdof = sdofs[(a - 1) * D + comp]
                base.fixed_mask[sdof] || continue
                row = (a - 1) * (D + 1) + comp
                A0[row, :] .= zero(T)
            end
            if prob.fixed_T_nodes[node]
                trow = (a - 1) * (D + 1) + D + 1
                A0[trow, :] .= zero(T)
            end
        end
        bref_mixed = zeros(T, nloc)
        for a in 1:nb
            node = layout.mech_sdof_node[sdofs[(a - 1) * D + 1]]
            for comp in 1:D
                sdof = sdofs[(a - 1) * D + comp]
                base.fixed_mask[sdof] && continue
                row = (a - 1) * (D + 1) + comp
                bref_mixed[row] = -prob.Tref * bref[(a - 1) * D + comp]
            end
        end
        fpen = zeros(T, nloc)
        body = base.cell_body_loads[k]
        fes = base.load_matrix === nothing ? base.elementinfo.fes[cellid] : nothing
        for a in 1:nb
            for comp in 1:D
                i = (a - 1) * D + comp
                sdof = sdofs[i]
                base.fixed_mask[sdof] && continue
                value = zero(T)
                fes !== nothing && i <= length(fes) && (value += convert(T, fes[i]))
                i <= length(body) && (value += convert(T, body[i]))
                fpen[(a - 1) * (D + 1) + comp] = value
            end
        end
        cell_A0[k] = A0
        cell_bref[k] = bref_mixed
        cell_fpen[k] = fpen
    end
    return cell_A0, cell_bref, cell_fpen
end

function _dmplex_thermo_cell_rows(
    prob::PETScDMPlexThermoElasticProblem{T,D}, cellid::Int
) where {T,D}
    base = prob.base
    layout = prob.layout
    metadata = base.elementinfo.metadata
    sdofs = metadata.cell_dofs[:, cellid]
    nb = length(sdofs) ÷ D
    rows = Vector{Int}(undef, nb * (D + 1))
    for a in 1:nb
        node = layout.mech_sdof_node[sdofs[(a - 1) * D + 1]]
        for comp in 1:D
            sdof = sdofs[(a - 1) * D + comp]
            row = layout.serial_to_global_mech[sdof]
            row >= 0 || throw(
                ArgumentError(
                    "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex thermo section.",
                ),
            )
            rows[(a - 1) * (D + 1) + comp] = row
        end
        trow = layout.node_to_global_temp[node]
        trow >= 0 || throw(
            ArgumentError(
                "Temperature DOF of node $node in cell $cellid is not mapped to the DMPlex thermo section.",
            ),
        )
        rows[(a - 1) * (D + 1) + D + 1] = trow
    end
    return rows
end

function _dmplex_thermo_assemble!(
    A,
    prob::PETScDMPlexThermoElasticProblem{T,D},
    cell_A0;
    density,
    penalty::Real,
    xmin::Real,
) where {T,D}
    base = prob.base
    layout = prob.layout
    p = convert(T, penalty)
    xm = convert(T, xmin)
    PETSc.fill!(A, zero(T))
    for (k, cellid) in enumerate(base.local_cell_ids)
        rows = _dmplex_thermo_cell_rows(prob, cellid)
        rho = convert(T, density[k])
        px = xm + (one(T) - xm) * rho^p
        PETSc.set_values!(A, rows, rows, px .* cell_A0[k]; mode=_DMPLEX_LIB.ADD_VALUES)
    end
    for row in layout.fixed_u_rows
        PETSc.set_values!(A, [row], [row], fill(one(T), 1, 1); mode=_DMPLEX_LIB.ADD_VALUES)
    end
    for (row, _, _) in layout.fixed_T_entries
        PETSc.set_values!(A, [row], [row], fill(one(T), 1, 1); mode=_DMPLEX_LIB.ADD_VALUES)
    end
    PETSc.assemble!(A)
    return A
end

function _dmplex_thermo_mechanical_rhs!(
    rhs,
    prob::PETScDMPlexThermoElasticProblem{T,D},
    layout::_PETScDMPlexThermoLayout{T};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
) where {T,D}
    base = prob.base
    fmech = _dmplex_build_rhs(base; case_index=load_case, density, penalty, xmin)
    flocal = PETSc.local_vec(base.dm)
    pc = base.petsclib
    PetscInt = PETSc.inttype(pc)
    try
        PETSc.global_to_local!(flocal, base.dm, fmech)
        rows = PetscInt[]
        vals = T[]
        PETSc.with_local_array!(flocal; read=true, write=false) do arr
            for sdof in eachindex(base.serial_owned)
                base.serial_owned[sdof] || continue
                value = convert(T, arr[base.serial_to_local[sdof] + 1])
                iszero(value) && continue
                row = layout.serial_to_global_mech[sdof]
                row >= 0 ||
                    throw(ArgumentError("Missing mixed mechanical row for load DOF $sdof."))
                push!(rows, PetscInt(row))
                push!(vals, value)
            end
        end
        if !isempty(rows)
            _DMPLEX_LIB.VecSetValues(
                pc, rhs, PetscInt(length(rows)), rows, vals, _DMPLEX_LIB.ADD_VALUES
            )
        end
        PETSc.assemble!(rhs)
    finally
        PETSc.destroy!(flocal)
        PETSc.destroy!(fmech)
    end
    return rhs
end

function _dmplex_thermo_build_rhs(
    prob::PETScDMPlexThermoElasticProblem{T,D},
    cell_bref;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
) where {T,D}
    base = prob.base
    layout = prob.layout
    pc = base.petsclib
    PetscInt = PETSc.inttype(pc)
    rhs = PETSc.global_vec(layout.dm)
    lvec = PETSc.local_vec(layout.dm)
    try
        PETSc.fill!(rhs, zero(T))
        _dmplex_thermo_mechanical_rhs!(rhs, prob, layout; density, penalty, xmin, load_case)
        # Reference-temperature mechanical load.
        PETSc.with_local_array!(lvec; read=false, write=true) do arr
            return fill!(arr, zero(T))
        end
        p = convert(T, penalty)
        xm = convert(T, xmin)
        for (k, cellid) in enumerate(base.local_cell_ids)
            rho = convert(T, density[k])
            px = xm + (one(T) - xm) * rho^p
            sdofs = base.elementinfo.metadata.cell_dofs[:, cellid]
            nb = length(sdofs) ÷ D
            PETSc.with_local_array!(lvec; read=false, write=true) do arr
                for a in 1:nb
                    node = layout.mech_sdof_node[sdofs[(a - 1) * D + 1]]
                    for comp in 1:D
                        sdof = sdofs[(a - 1) * D + comp]
                        lidx = layout.serial_to_local_mech[sdof]
                        lidx >= 0 || throw(
                            ArgumentError(
                                "Missing local mixed index for mechanical DOF $sdof."
                            ),
                        )
                        idx = (a - 1) * (D + 1) + comp
                        arr[lidx + 1] += px * cell_bref[k][idx]
                    end
                end
                return nothing
            end
        end
        PETSc.local_to_global!(rhs, layout.dm, lvec; mode=_DMPLEX_LIB.ADD_VALUES)
        PETSc.assemble!(rhs)
        # Thermal point loads on free temperature nodes.
        rows = PetscInt[]
        vals = T[]
        for node in layout.owned_nodes
            prob.fixed_T_nodes[node] && continue
            value = prob.heat_loads[node]
            iszero(value) && continue
            row = layout.node_to_global_temp[node]
            row >= 0 || throw(ArgumentError("Missing mixed thermal row for node $node."))
            push!(rows, PetscInt(row))
            push!(vals, value)
        end
        if !isempty(rows)
            _DMPLEX_LIB.VecSetValues(
                pc, rhs, PetscInt(length(rows)), rows, vals, _DMPLEX_LIB.ADD_VALUES
            )
        end
        PETSc.assemble!(rhs)
        # Fixed-row equations: mechanical zero/displacement, thermal prescribed.
        rows_f = PetscInt[]
        vals_f = T[]
        for row in layout.fixed_u_rows
            push!(rows_f, PetscInt(row))
            push!(vals_f, zero(T))
        end
        for (row, _, node) in layout.fixed_T_entries
            push!(rows_f, PetscInt(row))
            push!(vals_f, prob.fixed_T_values[node])
        end
        if !isempty(rows_f)
            _DMPLEX_LIB.VecSetValues(
                pc, rhs, PetscInt(length(rows_f)), rows_f, vals_f, _DMPLEX_LIB.INSERT_VALUES
            )
            PETSc.assemble!(rhs)
        end
        return rhs
    catch
        PETSc.destroy!(rhs)
        rethrow()
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmplex_thermo_local_solution(
    prob::PETScDMPlexThermoElasticProblem{T,D}, layout::_PETScDMPlexThermoLayout{T}, x
) where {T,D}
    base = prob.base
    metadata = base.elementinfo.metadata
    owned = layout.owned_nodes
    mixed = Vector{T}(undef, (D + 1) * length(owned))
    displacement = Vector{T}(undef, D * length(owned))
    temperature = Vector{T}(undef, length(owned))
    lvec = PETSc.local_vec(layout.dm)
    try
        PETSc.global_to_local!(lvec, layout.dm, x)
        PETSc.with_local_array!(lvec; read=true, write=false) do arr
            for (idx, node) in enumerate(owned)
                base_mixed = (idx - 1) * (D + 1)
                base_disp = (idx - 1) * D
                for comp in 1:D
                    sdof = Int(metadata.node_dofs[comp, node])
                    lidx = layout.serial_to_local_mech[sdof]
                    lidx >= 0 ||
                        throw(ArgumentError("Missing mixed local index for DOF $sdof."))
                    uval = convert(T, arr[lidx + 1])
                    mixed[base_mixed + comp] = uval
                    displacement[base_disp + comp] = uval
                end
                tval = convert(T, arr[layout.node_to_local_temp[node] + 1])
                mixed[base_mixed + D + 1] = tval
                temperature[idx] = tval
            end
        end
        return (; solution=mixed, displacement, temperature)
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmplex_thermo_local_to_global(
    prob::PETScDMPlexThermoElasticProblem{T,D},
    layout::_PETScDMPlexThermoLayout{T},
    local_mixed::AbstractVector,
) where {T,D}
    base = prob.base
    metadata = base.elementinfo.metadata
    owned = layout.owned_nodes
    expected = (D + 1) * length(owned)
    length(local_mixed) == expected || throw(
        DimensionMismatch(
            "local mixed vector has length $(length(local_mixed)); expected $expected."
        ),
    )
    lvec = PETSc.local_vec(layout.dm)
    vec = PETSc.global_vec(layout.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do arr
            fill!(arr, zero(T))
            for (idx, node) in enumerate(owned)
                base_mixed = (idx - 1) * (D + 1)
                for comp in 1:D
                    sdof = Int(metadata.node_dofs[comp, node])
                    lidx = layout.serial_to_local_mech[sdof]
                    lidx >= 0 &&
                        (arr[lidx + 1] = convert(T, local_mixed[base_mixed + comp]))
                end
                lidx_t = layout.node_to_local_temp[node]
                lidx_t >= 0 &&
                    (arr[lidx_t + 1] = convert(T, local_mixed[base_mixed + D + 1]))
            end
        end
        PETSc.local_to_global!(vec, layout.dm, lvec; mode=PETSc.INSERT_VALUES)
        PETSc.assemble!(vec)
        return vec
    catch
        PETSc.destroy!(vec)
        rethrow()
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmplex_thermo_field_split!(
    prob::PETScDMPlexThermoElasticProblem{T,D}, ksp, layout::_PETScDMPlexThermoLayout{T}
) where {T,D}
    base = prob.base
    metadata = base.elementinfo.metadata
    T_dofs = Int[]
    u_dofs = Int[]
    for node in layout.owned_nodes
        trow = layout.node_to_global_temp[node]
        trow >= 0 && push!(T_dofs, trow + 1)
        for comp in 1:D
            sdof = Int(metadata.node_dofs[comp, node])
            row = layout.serial_to_global_mech[sdof]
            row >= 0 && push!(u_dofs, row + 1)
        end
    end
    sub_ksp_type = MPI.Comm_size(base.comm) == 1 ? :preonly : :gmres
    sub_pc_type = MPI.Comm_size(base.comm) == 1 ? :lu : :jacobi
    return _petsc_setup_thermo_fieldsplit!(
        ksp, [T_dofs, u_dofs]; names=["T", "u"], sub_ksp_type, sub_pc_type
    )
end

"""
    petsc_dmplex_thermoelastic_forward(prob; density=prob.density,
        penalty=3.0, xmin=1e-3, load_case=1, field_split=false,
        ksp_opts=nothing)

Solve monolithic DMPlex thermoelasticity and return local owned-node mixed
`solution` (`[u; T]` per node), `displacement`, `temperature`, `iterations`,
and `converged_reason`.
"""
function petsc_dmplex_thermoelastic_forward(
    prob::PETScDMPlexThermoElasticProblem{T,D};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
    field_split::Bool=false,
    ksp_opts=nothing,
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexThermoElasticProblem has been destroyed."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density has length $(length(density)); expected $(length(prob.density))."
        ),
    )
    ncases = _dmplex_load_case_count(prob.base)
    1 <= load_case <= ncases ||
        throw(ArgumentError("load_case $load_case is outside 1:$ncases."))
    base = prob.base
    layout = prob.layout
    cell_A0, cell_bref, _ = _dmplex_thermo_cell_data(prob)
    A = PETSc.PetscMat(layout.dm)
    rhs = nothing
    x = nothing
    ksp = nothing
    split_config = nothing
    try
        _dmplex_thermo_assemble!(A, prob, cell_A0; density, penalty, xmin)
        rhs = _dmplex_thermo_build_rhs(prob, cell_bref; density, penalty, xmin, load_case)
        opts = if ksp_opts === nothing
            if field_split
                (; ksp_type="gmres", pc_type="fieldsplit", ksp_rtol=1.0e-10)
            else
                (; ksp_type="preonly", pc_type="lu", ksp_rtol=1.0e-10)
            end
        else
            ksp_opts
        end
        ksp = PETSc.KSP(A; opts...)
        if field_split
            split_config = _dmplex_thermo_field_split!(prob, ksp, layout)
        end
        x = PETSc.global_vec(layout.dm)
        PETSc.solve!(x, ksp, rhs)
        fields = _dmplex_thermo_local_solution(prob, layout, x)
        return (;
            solution=fields.solution,
            displacement=fields.displacement,
            temperature=fields.temperature,
            iterations=Int(PETSc.LibPETSc.KSPGetIterationNumber(base.petsclib, ksp)),
            converged_reason=PETSc.converged_reason(ksp),
        )
    finally
        split_config === nothing || PETSc.destroy!(split_config)
        ksp === nothing || PETSc.destroy!(ksp)
        x === nothing || PETSc.destroy!(x)
        rhs === nothing || PETSc.destroy!(rhs)
        PETSc.destroy!(A)
    end
end

function _dmplex_thermo_objective_vector(
    prob::PETScDMPlexThermoElasticProblem{T,D},
    layout::_PETScDMPlexThermoLayout{T},
    objective::Symbol,
    objective_vector;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
) where {T,D}
    base = prob.base
    if objective === :custom
        expected = (D + 1) * length(layout.owned_nodes)
        length(objective_vector) == expected || throw(
            DimensionMismatch(
                "objective_vector has length $(length(objective_vector)); expected $expected local mixed entries.",
            ),
        )
        all(isfinite, objective_vector) ||
            throw(ArgumentError("objective_vector must contain finite values."))
        return _dmplex_thermo_local_to_global(prob, layout, Vector{T}(objective_vector))
    end
    cvec = PETSc.global_vec(layout.dm)
    try
        PETSc.fill!(cvec, zero(T))
        if objective in (:mechanical, :total, :coupled)
            _dmplex_thermo_mechanical_rhs!(
                cvec, prob, layout; density, penalty, xmin, load_case
            )
        end
        if objective in (:thermal, :total)
            rows = Int[]
            vals = T[]
            for node in layout.owned_nodes
                prob.fixed_T_nodes[node] && continue
                value = prob.heat_loads[node]
                iszero(value) && continue
                row = layout.node_to_global_temp[node]
                row >= 0 && (push!(rows, row); push!(vals, value))
            end
            if !isempty(rows)
                pc = base.petsclib
                PetscInt = PETSc.inttype(pc)
                _DMPLEX_LIB.VecSetValues(
                    pc,
                    cvec,
                    PetscInt(length(rows)),
                    PetscInt.(rows),
                    vals,
                    _DMPLEX_LIB.ADD_VALUES,
                )
            end
            PETSc.assemble!(cvec)
        end
        return cvec
    catch
        PETSc.destroy!(cvec)
        rethrow()
    end
end

"""
    petsc_dmplex_thermoelastic_sensitivity(prob; density=prob.density,
        penalty=3.0, xmin=1e-3, load_case=1, objective=:total,
        objective_vector=nothing, field_split=false, ksp_opts=nothing)

Compute the monolithic DMPlex thermoelastic forward solution and local-cell
density gradient for `objective=:mechanical`, `:thermal`, `:total`,
`:coupled`, or `:custom` (with `objective_vector` in the local mixed `[u; T]`
layout). Returns `solution`, `displacement`, `temperature`, `objective`,
`gradient`, `iterations`, and `converged_reason`.
"""
function petsc_dmplex_thermoelastic_sensitivity(
    prob::PETScDMPlexThermoElasticProblem{T,D};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
    objective::Symbol=:total,
    objective_vector=nothing,
    field_split::Bool=false,
    ksp_opts=nothing,
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexThermoElasticProblem has been destroyed."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density has length $(length(density)); expected $(length(prob.density))."
        ),
    )
    objective in (:mechanical, :thermal, :total, :custom, :coupled) || throw(
        ArgumentError(
            "thermoelastic objective must be :mechanical, :thermal, :total, :custom, or :coupled, got $(repr(objective)).",
        ),
    )
    objective == :custom &&
        objective_vector === nothing &&
        throw(ArgumentError("objective=:custom requires objective_vector."))
    objective_vector !== nothing &&
        objective != :custom &&
        throw(ArgumentError("objective_vector is only valid with objective=:custom."))
    ncases = _dmplex_load_case_count(prob.base)
    1 <= load_case <= ncases ||
        throw(ArgumentError("load_case $load_case is outside 1:$ncases."))
    base = prob.base
    layout = prob.layout
    pc = base.petsclib
    metadata = base.elementinfo.metadata
    cell_A0, cell_bref, cell_fpen = _dmplex_thermo_cell_data(prob)
    A = PETSc.PetscMat(layout.dm)
    rhs = nothing
    cvec = nothing
    u = nothing
    lambda = nothing
    u_local = nothing
    lambda_local = nothing
    ksp = nothing
    split_config = nothing
    try
        _dmplex_thermo_assemble!(A, prob, cell_A0; density, penalty, xmin)
        rhs = _dmplex_thermo_build_rhs(prob, cell_bref; density, penalty, xmin, load_case)
        cvec = _dmplex_thermo_objective_vector(
            prob, layout, objective, objective_vector; density, penalty, xmin, load_case
        )
        opts = if ksp_opts === nothing
            if field_split
                (; ksp_type="gmres", pc_type="fieldsplit", ksp_rtol=1.0e-10)
            else
                (; ksp_type="preonly", pc_type="lu", ksp_rtol=1.0e-10)
            end
        else
            ksp_opts
        end
        ksp = PETSc.KSP(A; opts...)
        if field_split
            split_config = _dmplex_thermo_field_split!(prob, ksp, layout)
        end
        u = PETSc.global_vec(layout.dm)
        lambda = PETSc.global_vec(layout.dm)
        PETSc.solve!(u, ksp, rhs)
        PETSc.LibPETSc.KSPSolveTranspose(pc, ksp, cvec, lambda)
        u_local = PETSc.local_vec(layout.dm)
        lambda_local = PETSc.local_vec(layout.dm)
        PETSc.global_to_local!(u_local, layout.dm, u)
        PETSc.global_to_local!(lambda_local, layout.dm, lambda)
        fields = _dmplex_thermo_local_solution(prob, layout, u)
        objective_value = Float64(PETSc.dot(cvec, u))
        p = convert(T, penalty)
        xm = convert(T, xmin)
        include_mech_obj = objective in (:mechanical, :total, :coupled)
        grad = zeros(T, length(density))
        for (k, cellid) in enumerate(base.local_cell_ids)
            sdofs = metadata.cell_dofs[:, cellid]
            nb = length(sdofs) ÷ D
            nloc = nb * (D + 1)
            xe = Vector{T}(undef, nloc)
            λe = Vector{T}(undef, nloc)
            PETSc.with_local_array!(u_local; read=true, write=false) do uarr
                PETSc.with_local_array!(lambda_local; read=true, write=false) do larr
                    for a in 1:nb
                        node = layout.mech_sdof_node[sdofs[(a - 1) * D + 1]]
                        for comp in 1:D
                            sdof = sdofs[(a - 1) * D + comp]
                            lidx = layout.serial_to_local_mech[sdof]
                            lidx >= 0 || throw(
                                ArgumentError("Missing local mixed index for DOF $sdof."),
                            )
                            idx = (a - 1) * (D + 1) + comp
                            xe[idx] = convert(T, uarr[lidx + 1])
                            λe[idx] = convert(T, larr[lidx + 1])
                        end
                        lidx_t = layout.node_to_local_temp[node]
                        lidx_t >= 0 || throw(
                            ArgumentError(
                                "Missing local mixed temperature index for node $node."
                            ),
                        )
                        tidx = (a - 1) * (D + 1) + D + 1
                        xe[tidx] = convert(T, uarr[lidx_t + 1])
                        λe[tidx] = convert(T, larr[lidx_t + 1])
                    end
                    return nothing
                end
            end
            bx = cell_A0[k] * xe
            fpen = cell_fpen[k]
            df_dpx = cell_bref[k] .+ fpen
            gval = dot(λe, df_dpx) - dot(λe, bx)
            if include_mech_obj
                gval += dot(xe, fpen)
            end
            rho = max(convert(T, density[k]), xm)
            dpx = p * (one(T) - xm) * rho^(p - one(T))
            grad[k] = dpx * gval
        end
        return (;
            solution=fields.solution,
            displacement=fields.displacement,
            temperature=fields.temperature,
            objective=objective_value,
            gradient=grad,
            iterations=Int(PETSc.LibPETSc.KSPGetIterationNumber(pc, ksp)),
            converged_reason=PETSc.converged_reason(ksp),
        )
    finally
        split_config === nothing || PETSc.destroy!(split_config)
        ksp === nothing || PETSc.destroy!(ksp)
        lambda_local === nothing || PETSc.destroy!(lambda_local)
        u_local === nothing || PETSc.destroy!(u_local)
        lambda === nothing || PETSc.destroy!(lambda)
        u === nothing || PETSc.destroy!(u)
        cvec === nothing || PETSc.destroy!(cvec)
        rhs === nothing || PETSc.destroy!(rhs)
        PETSc.destroy!(A)
    end
end
