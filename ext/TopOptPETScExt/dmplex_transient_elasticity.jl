mutable struct _PETScDMPlexStateLayout{T}
    pc::Any
    dm::Any
    section::Any
    ndof_node::Int
    ndof_state::Int
    serial_to_local_u::Vector{Int}
    serial_to_local_v::Vector{Int}
    serial_to_global_u::Vector{Int}
    serial_to_global_v::Vector{Int}
    fixed_rows::Vector{Int}
    active::Bool
end

function _dmplex_build_state_layout(
    prob::PETScDMPlexProblem{T,D}, ndof_state::Int
) where {T,D}
    metadata = prob.elementinfo.metadata
    ndof_node = size(metadata.node_dofs, 1)
    ndof_state == 2 * ndof_node || throw(
        ArgumentError(
            "state layout expects $(2 * ndof_node) DOFs per vertex for ndof_node=$ndof_node, got $ndof_state.",
        ),
    )
    pc = prob.petsclib
    comm = prob.comm
    dm = PETSc.clone(prob.dm)
    section = nothing
    try
        chart = _DMPLEX_LIB.DMPlexGetChart(pc, dm)
        vstart, vend = _DMPLEX_LIB.DMPlexGetDepthStratum(pc, dm, 0)
        section = _DMPLEX_LIB.PetscSectionCreate(pc, comm)
        _DMPLEX_LIB.PetscSectionSetChart(pc, section, chart[1], chart[2])
        PetscInt = PETSc.inttype(pc)
        for v in vstart:(vend - 1)
            _DMPLEX_LIB.PetscSectionSetDof(pc, section, v, PetscInt(ndof_state))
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
        length(vnum) == length(local_vertex_points) || throw(
            DimensionMismatch(
                "DMPlex state layout has $(length(vnum)) numbered vertices for $(length(local_vertex_points)) local vertex points.",
            ),
        )
        length(local_vertex_points) == length(prob.local_vertex_nodes) || throw(
            DimensionMismatch(
                "DMPlex clone has $(length(local_vertex_points)) local vertices; problem has $(length(prob.local_vertex_nodes)).",
            ),
        )
        full_ndofs = length(prob.serial_to_global)
        slu = fill(-1, full_ndofs)
        slv = fill(-1, full_ndofs)
        sgu = fill(-1, full_ndofs)
        sgv = fill(-1, full_ndofs)
        for (i, vpoint) in enumerate(local_vertex_points)
            vid = vnum[i]
            node1 = vid >= 0 ? vid + 1 : -vid
            node1 == prob.local_vertex_nodes[i] || throw(
                ArgumentError(
                    "DMPlex state clone vertex numbering mismatch at local vertex $i: $(node1) vs $(prob.local_vertex_nodes[i]).",
                ),
            )
            off = Int(_DMPLEX_LIB.PetscSectionGetOffset(pc, local_section, vpoint))
            for comp in 1:ndof_node
                sdof = Int(metadata.node_dofs[comp, node1])
                lidx_u = off + comp - 1
                lidx_v = off + ndof_node + comp - 1
                slu[sdof] = lidx_u
                slv[sdof] = lidx_v
                sgu[sdof] = gidx[lidx_u + 1]
                sgv[sdof] = gidx[lidx_v + 1]
            end
        end
        fixed_rows = Int[]
        for (i, node) in enumerate(prob.local_vertex_nodes)
            prob.local_vertex_owned[i] || continue
            for comp in 1:ndof_node
                sdof = Int(metadata.node_dofs[comp, node])
                prob.fixed_mask[sdof] || continue
                sgu[sdof] >= 0 ||
                    throw(ArgumentError("Missing state row for fixed DOF $sdof."))
                push!(fixed_rows, sgu[sdof])
                push!(fixed_rows, sgv[sdof])
            end
        end
        PETSc.set_matrix_preallocate_skip!(dm, true)
        return _PETScDMPlexStateLayout{T}(
            pc, dm, section, ndof_node, ndof_state, slu, slv, sgu, sgv, fixed_rows, true
        )
    catch
        dm === nothing || PETSc.destroy!(dm)
        section === nothing || _DMPLEX_LIB.PetscSectionDestroy(pc, section)
        rethrow()
    end
end

function _destroy_state_layout!(layout::_PETScDMPlexStateLayout)
    layout.active || return nothing
    PETSc.destroy!(layout.dm)
    _DMPLEX_LIB.PetscSectionDestroy(layout.pc, layout.section)
    layout.active = false
    return nothing
end

function _dmplex_structural_unit_cell_matrices(
    prob::PETScDMPlexProblem{T,D}; density_mass::T, damping_mass::T, damping_stiffness::T
) where {T,D}
    Me0s = _dmplex_scalar_mass_matrices(prob)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    nd = D
    nlocal = length(prob.local_cell_ids)
    cell_M = Vector{Matrix{T}}(undef, nlocal)
    cell_A = Vector{Matrix{T}}(undef, nlocal)
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        n_e = length(sdofs)
        nloc = 2 * n_e
        Ke_raw = TopOpt.TopOptProblems.rawmatrix(prob.elementinfo.Kes[cellid])
        Ke_data = Ke_raw isa Symmetric ? Ke_raw.data : Ke_raw
        Ke = Matrix{T}(Ke_data)
        size(Ke) == (n_e, n_e) || throw(
            DimensionMismatch(
                "Element stiffness has size $(size(Ke)); expected ($n_e, $n_e)."
            ),
        )
        Me0 = Me0s[k]
        nb = size(Me0, 1)
        nb * nd == n_e || throw(
            DimensionMismatch(
                "Scalar mass matrix has $(nb) basis entries; expected $n_e / $nd."
            ),
        )
        Me = zeros(T, n_e, n_e)
        for a in 1:nb, b in 1:nb, ca in 1:nd
            ia = (a - 1) * nd + ca
            ib = (b - 1) * nd + ca
            Me[ia, ib] = Me0[a, b]
        end
        mask = [prob.fixed_mask[d] for d in sdofs]
        if any(mask)
            for i in eachindex(mask), j in eachindex(mask)
                if mask[i] || mask[j]
                    Ke[i, j] = zero(T)
                    Me[i, j] = zero(T)
                end
            end
        end
        Mvec = density_mass .* Me
        Cvec = damping_mass .* Mvec .+ damping_stiffness .* Ke
        Mstate = zeros(T, nloc, nloc)
        Astate = zeros(T, nloc, nloc)
        for i in 1:n_e, j in 1:n_e
            Mstate[i, j] = Mvec[i, j]
            Mstate[n_e + i, n_e + j] = Mvec[i, j]
            Astate[i, n_e + j] = -Mvec[i, j]
            Astate[n_e + i, j] = Ke[i, j]
            Astate[n_e + i, n_e + j] = Cvec[i, j]
        end
        cell_M[k] = Mstate
        cell_A[k] = Astate
    end
    return cell_M, cell_A
end

function _dmplex_assemble_structural_state!(
    mat,
    prob::PETScDMPlexProblem{T,D},
    layout::_PETScDMPlexStateLayout{T},
    cell_M::Vector{Matrix{T}},
    cell_A::Vector{Matrix{T}};
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    shift::Union{Nothing,T}=nothing,
    mass_only::Bool=false,
    fixed_diagonal::Bool=true,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    PETSc.fill!(mat, zero(T))
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        rho = convert(T, density[k])
        px = xm + (one(T) - xm) * rho^p
        n_e = length(sdofs)
        rows = Vector{Int}(undef, 2 * n_e)
        for (i, sdof) in enumerate(sdofs)
            row_u = layout.serial_to_global_u[sdof]
            row_v = layout.serial_to_global_v[sdof]
            row_u >= 0 || throw(
                ArgumentError(
                    "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex state section.",
                ),
            )
            row_v >= 0 || throw(
                ArgumentError(
                    "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex state section.",
                ),
            )
            rows[i] = row_u
            rows[n_e + i] = row_v
        end
        block = if mass_only
            cell_M[k]
        elseif shift === nothing
            cell_A[k]
        else
            cell_A[k] .+ shift .* cell_M[k]
        end
        PETSc.set_values!(mat, rows, rows, px .* block; mode=_DMPLEX_LIB.ADD_VALUES)
    end
    if fixed_diagonal
        for row in layout.fixed_rows
            PETSc.set_values!(
                mat, [row], [row], fill(one(T), 1, 1); mode=_DMPLEX_LIB.ADD_VALUES
            )
        end
    end
    PETSc.assemble!(mat)
    return mat
end

function _dmplex_initialize_structural_state(
    prob::PETScDMPlexProblem{T,D},
    layout::_PETScDMPlexStateLayout{T};
    initial_displacement::Real=0.0,
    initial_velocity::Real=0.0,
) where {T,D}
    metadata = prob.elementinfo.metadata
    ndof_node = layout.ndof_node
    u0 = convert(T, initial_displacement)
    v0 = convert(T, initial_velocity)
    y = PETSc.global_vec(layout.dm)
    lvec = PETSc.local_vec(layout.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do arr
            fill!(arr, zero(T))
            for (i, node) in enumerate(prob.local_vertex_nodes)
                for comp in 1:ndof_node
                    sdof = Int(metadata.node_dofs[comp, node])
                    fixed = prob.fixed_mask[sdof]
                    lidx_u = layout.serial_to_local_u[sdof]
                    lidx_v = layout.serial_to_local_v[sdof]
                    lidx_u >= 0 && (arr[lidx_u + 1] = fixed ? zero(T) : u0)
                    lidx_v >= 0 && (arr[lidx_v + 1] = fixed ? zero(T) : v0)
                end
            end
        end
        PETSc.local_to_global!(y, layout.dm, lvec; mode=PETSc.INSERT_VALUES)
        PETSc.assemble!(y)
        return y
    catch
        PETSc.destroy!(y)
        rethrow()
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmplex_build_structural_state_rhs(
    prob::PETScDMPlexProblem{T,D},
    layout::_PETScDMPlexStateLayout{T};
    case_index::Int=1,
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
) where {T,D}
    b = _dmplex_build_rhs(prob; case_index, density, penalty, xmin)
    blocal = PETSc.local_vec(prob.dm)
    f = PETSc.global_vec(layout.dm)
    try
        PETSc.global_to_local!(blocal, prob.dm, b)
        pc = prob.petsclib
        PetscInt = PETSc.inttype(pc)
        rows = PetscInt[]
        vals = T[]
        PETSc.with_local_array!(blocal; read=true, write=false) do arr
            for sdof in eachindex(prob.serial_owned)
                prob.serial_owned[sdof] || continue
                prob.fixed_mask[sdof] && continue
                lidx = prob.serial_to_local[sdof]
                lidx >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $sdof is not mapped to the DMPlex local section."
                    ),
                )
                value = convert(T, arr[lidx + 1])
                iszero(value) && continue
                row = layout.serial_to_global_v[sdof]
                row >= 0 || throw(ArgumentError("Missing state row for load DOF $sdof."))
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
        return f
    catch
        PETSc.destroy!(f)
        rethrow()
    finally
        PETSc.destroy!(blocal)
        PETSc.destroy!(b)
    end
end

function _dmplex_state_owned_solution(
    prob::PETScDMPlexProblem{T,D}, layout::_PETScDMPlexStateLayout{T}, vec
) where {T,D}
    metadata = prob.elementinfo.metadata
    nd = layout.ndof_node
    owned = _dmplex_owned_node_ids(prob)
    state = Vector{T}(undef, 2 * nd * length(owned))
    displacement = Vector{T}(undef, nd * length(owned))
    velocity = Vector{T}(undef, nd * length(owned))
    lvec = PETSc.local_vec(layout.dm)
    try
        PETSc.global_to_local!(lvec, layout.dm, vec)
        PETSc.with_local_array!(lvec; read=true, write=false) do arr
            for (node_index, node) in enumerate(owned)
                base = (node_index - 1) * 2 * nd
                dbase = (node_index - 1) * nd
                for comp in 1:nd
                    sdof = Int(metadata.node_dofs[comp, node])
                    lidx_u = layout.serial_to_local_u[sdof]
                    lidx_v = layout.serial_to_local_v[sdof]
                    lidx_u >= 0 || throw(
                        ArgumentError(
                            "Serial DOF $sdof of node $node is not mapped to the DMPlex state section.",
                        ),
                    )
                    lidx_v >= 0 || throw(
                        ArgumentError(
                            "Serial DOF $sdof of node $node is not mapped to the DMPlex state section.",
                        ),
                    )
                    uval = convert(T, arr[lidx_u + 1])
                    vval = convert(T, arr[lidx_v + 1])
                    state[base + comp] = uval
                    state[base + nd + comp] = vval
                    displacement[dbase + comp] = uval
                    velocity[dbase + comp] = vval
                end
            end
        end
        return (; state, displacement, velocity)
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmplex_state_local_to_global(
    prob::PETScDMPlexProblem{T,D},
    layout::_PETScDMPlexStateLayout{T},
    local_state::AbstractVector,
) where {T,D}
    metadata = prob.elementinfo.metadata
    nd = layout.ndof_node
    owned = _dmplex_owned_node_ids(prob)
    expected = 2 * nd * length(owned)
    length(local_state) == expected || throw(
        DimensionMismatch(
            "local state vector has length $(length(local_state)); expected $expected."
        ),
    )
    vec = PETSc.global_vec(layout.dm)
    lvec = PETSc.local_vec(layout.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do arr
            fill!(arr, zero(T))
            for (node_index, node) in enumerate(owned)
                base = (node_index - 1) * 2 * nd
                for comp in 1:nd
                    sdof = Int(metadata.node_dofs[comp, node])
                    lidx_u = layout.serial_to_local_u[sdof]
                    lidx_v = layout.serial_to_local_v[sdof]
                    lidx_u >= 0 && (arr[lidx_u + 1] = convert(T, local_state[base + comp]))
                    lidx_v >= 0 &&
                        (arr[lidx_v + 1] = convert(T, local_state[base + nd + comp]))
                end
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

"""
    petsc_dmplex_transient_elasticity(prob; final_time, dt,
        density=prob.density, penalty=1.0, xmin=1e-3,
        density_mass=1.0, damping_mass=0.0, damping_stiffness=0.0,
        initial_displacement=0.0, initial_velocity=0.0, load_case=1,
        ts_type=:beuler, adapt_type=:none, rtol=nothing, atol=nothing,
        max_steps=nothing, monitor=nothing)

Linear elastodynamics on a structural `PETScDMPlexProblem` using PETSc `TS` in
first-order state-space form. A DMPlex state DM is created with displacement
and velocity components per vertex; the residual is
`M_state y_dot + A_state y = f_state` with consistent Q1 mass blocks,
elasticity stiffness, and optional Rayleigh damping
`C = damping_mass * M + damping_stiffness * K`. Homogeneous fixed displacement
components fix both displacement and velocity. Returns local owned `state`
(`[u; v]` per node), `displacement`, and `velocity` vectors plus TS diagnostics.
"""
function petsc_dmplex_transient_elasticity(
    prob::PETScDMPlexProblem{T,D};
    final_time::Real,
    dt::Real,
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    density_mass::Real=1.0,
    damping_mass::Real=0.0,
    damping_stiffness::Real=0.0,
    initial_displacement::Real=0.0,
    initial_velocity::Real=0.0,
    load_case::Int=1,
    ts_type::Symbol=:beuler,
    adapt_type::Symbol=:none,
    rtol::Union{Nothing,Real}=nothing,
    atol::Union{Nothing,Real}=nothing,
    max_steps::Union{Nothing,Integer}=nothing,
    monitor=nothing,
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    prob.penalize_load || throw(
        ArgumentError(
            "petsc_dmplex_transient_elasticity requires a structural PETScDMPlexProblem.",
        ),
    )
    ts_type in (:beuler, :cn) ||
        throw(ArgumentError("ts_type must be :beuler or :cn, got $(repr(ts_type))."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    ncases = _dmplex_load_case_count(prob)
    1 <= load_case <= ncases ||
        throw(ArgumentError("load_case $load_case is outside 1:$ncases."))
    tf = convert(T, final_time)
    dtt = convert(T, dt)
    (isfinite(tf) && tf > zero(T)) ||
        throw(ArgumentError("final_time must be positive and finite, got $final_time."))
    (isfinite(dtt) && dtt > zero(T)) ||
        throw(ArgumentError("dt must be positive and finite, got $dt."))
    all(
        v -> isfinite(v) && v >= zero(v), (density_mass, damping_mass, damping_stiffness)
    ) || throw(
        ArgumentError(
            "density_mass and damping coefficients must be finite and nonnegative."
        ),
    )
    isfinite(initial_displacement) ||
        throw(ArgumentError("initial_displacement must be finite."))
    isfinite(initial_velocity) || throw(ArgumentError("initial_velocity must be finite."))
    nsteps = round(Int, tf / dtt)
    nsteps >= 1 || throw(ArgumentError("final_time/dt must be at least one step."))
    if adapt_type === :none
        abs(T(nsteps) * dtt - tf) <= T(1.0e-10) * max(one(T), abs(tf)) || throw(
            ArgumentError(
                "final_time must be an integer multiple of dt; got final_time=$final_time and dt=$dt.",
            ),
        )
    end
    step_cap = if max_steps === nothing
        adapt_type === :none ? nsteps : max(1000, 10 * nsteps)
    else
        Int(max_steps)
    end
    step_cap >= 1 || throw(ArgumentError("max_steps must be positive."))
    layout = _dmplex_build_state_layout(prob, 2 * D)
    dmass = convert(T, density_mass)
    am = convert(T, damping_mass)
    bk = convert(T, damping_stiffness)
    cell_M, cell_A = _dmplex_structural_unit_cell_matrices(
        prob; density_mass=dmass, damping_mass=am, damping_stiffness=bk
    )
    M_state = PETSc.PetscMat(layout.dm)
    A_state = PETSc.PetscMat(layout.dm)
    J = PETSc.PetscMat(layout.dm)
    load_state = nothing
    y = nothing
    ts = nothing
    work = nothing
    try
        _dmplex_assemble_structural_state!(
            M_state,
            prob,
            layout,
            cell_M,
            cell_A;
            density,
            penalty,
            xmin,
            mass_only=true,
            fixed_diagonal=false,
        )
        _dmplex_assemble_structural_state!(
            A_state, prob, layout, cell_M, cell_A; density, penalty, xmin
        )
        load_state = _dmplex_build_structural_state_rhs(
            prob, layout; case_index=load_case, density, penalty, xmin
        )
        y = _dmplex_initialize_structural_state(
            prob, layout; initial_displacement, initial_velocity
        )
        work = similar(y)
        ts = PETSc.TS(prob.petsclib, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_adapt_type!(ts, adapt_type)
        if rtol !== nothing || atol !== nothing
            PETSc.set_tolerances!(ts; atol, rtol)
        end
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, step_cap)
        if adapt_type === :none
            PETSc.set_exact_final_time!(ts, PETSc.LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
        end
        if monitor !== nothing
            PETSc.set_monitor!(ts) do _ts_obj, step, t, yvec
                vals = PETSc.with_local_array!(yvec; read=true, write=false) do arr
                    return Vector{T}(arr)
                end
                monitor(Int(step), Float64(t), vals)
                return nothing
            end
        end
        PETSc.set_ifunction!(ts) do F, _ts, _t, yv, ydot
            mul!(work, M_state, ydot)
            mul!(F, A_state, yv)
            axpy!(one(T), work, F)
            axpy!(-one(T), load_state, F)
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do Amat, _P, _ts, _t, _yv, _ydot, shift
            _dmplex_assemble_structural_state!(
                Amat,
                prob,
                layout,
                cell_M,
                cell_A;
                density,
                penalty,
                xmin,
                shift=convert(T, shift),
            )
            return 0
        end
        PETSc.solve!(y, ts)
        fields = _dmplex_state_owned_solution(prob, layout, y)
        return (;
            solution=fields.state,
            state=fields.state,
            displacement=fields.displacement,
            velocity=fields.velocity,
            final_time=Float64(PETSc.solve_time(ts)),
            dt=Float64(dtt),
            steps=Int(PETSc.step_number(ts)),
            rejected_steps=Int(PETSc.step_rejections(ts)),
            snes_iterations=Int(PETSc.snes_iterations(ts)),
            ksp_iterations=Int(PETSc.ksp_iterations(ts)),
            converged_reason=PETSc.converged_reason(ts),
        )
    finally
        ts === nothing || PETSc.destroy!(ts)
        work === nothing || PETSc.destroy!(work)
        y === nothing || PETSc.destroy!(y)
        load_state === nothing || PETSc.destroy!(load_state)
        PETSc.destroy!(J)
        PETSc.destroy!(A_state)
        PETSc.destroy!(M_state)
        _destroy_state_layout!(layout)
    end
end

mutable struct _PETScDMPlexStructuralTSAdjointState{T}
    pc::Any
    prob::Any
    layout::Any
    comm::Any
    y_local::Any
    ydot_local::Any
    lambda_local::Any
    out_local::Any
    y_scratch::Any
    cell_M::Vector{Matrix{T}}
    cell_A::Vector{Matrix{T}}
    cell_fpen::Vector{Vector{T}}
    dpx_drho::Vector{T}
    error::Any
end

function _petsc_dmplex_structural_tsadj_terms!(
    state::_PETScDMPlexStructuralTSAdjointState{T}, k::Int, out::Vector{T}
) where {T}
    prob = state.prob
    layout = state.layout
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    cellid = prob.local_cell_ids[k]
    sdofs = cell_dofs[:, cellid]
    n_e = length(sdofs)
    ye = Vector{T}(undef, 2 * n_e)
    yde = Vector{T}(undef, 2 * n_e)
    PETSc.with_local_array!(state.y_local; read=true, write=false) do yarr
        PETSc.with_local_array!(state.ydot_local; read=true, write=false) do darr
            for (i, sdof) in enumerate(sdofs)
                lidx_u = layout.serial_to_local_u[sdof]
                lidx_v = layout.serial_to_local_v[sdof]
                lidx_u >= 0 && lidx_v >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex state section.",
                    ),
                )
                ye[i] = yarr[lidx_u + 1]
                ye[n_e + i] = yarr[lidx_v + 1]
                yde[i] = darr[lidx_u + 1]
                yde[n_e + i] = darr[lidx_v + 1]
            end
        end
    end
    Mv = state.cell_M[k] * yde
    Av = state.cell_A[k] * ye
    for i in eachindex(out)
        out[i] = Mv[i] + Av[i]
    end
    fpen = state.cell_fpen[k]
    for i in 1:n_e
        out[n_e + i] -= fpen[i]
    end
    return out
end

function _petsc_dmplex_structural_tsadj_mult!(
    state::_PETScDMPlexStructuralTSAdjointState{T}, y, xparam
) where {T}
    prob = state.prob
    layout = state.layout
    nlocal_cells = length(prob.local_cell_ids)
    xp = Vector{T}(undef, nlocal_cells)
    PETSc.with_local_array!(xparam; read=true, write=false) do arr
        return copyto!(xp, arr)
    end
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    PETSc.with_local_array!(state.out_local; read=false, write=true) do barr
        return fill!(barr, zero(T))
    end
    fvec = zeros(T, 2 * size(cell_dofs, 1))
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        n_e = length(sdofs)
        resize!(fvec, 2 * n_e)
        iszero(xp[k]) && continue
        _petsc_dmplex_structural_tsadj_terms!(state, k, fvec)
        factor = xp[k] * state.dpx_drho[k]
        iszero(factor) && continue
        PETSc.with_local_array!(state.out_local; read=false, write=true) do barr
            for (i, sdof) in enumerate(sdofs)
                lidx_u = layout.serial_to_local_u[sdof]
                lidx_v = layout.serial_to_local_v[sdof]
                barr[lidx_u + 1] += factor * fvec[i]
                barr[lidx_v + 1] += factor * fvec[n_e + i]
            end
        end
    end
    PETSc.fill!(state.y_scratch, zero(T))
    PETSc.local_to_global!(
        state.y_scratch, layout.dm, state.out_local; mode=PETSc.ADD_VALUES
    )
    PETSc.assemble!(state.y_scratch)
    copyto!(y, state.y_scratch)
    return nothing
end

function _petsc_dmplex_structural_tsadj_mult_transpose!(
    state::_PETScDMPlexStructuralTSAdjointState{T}, yparam, xstate
) where {T}
    prob = state.prob
    layout = state.layout
    nlocal_cells = length(prob.local_cell_ids)
    PETSc.global_to_local!(state.lambda_local, layout.dm, xstate)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    result = zeros(T, nlocal_cells)
    fvec = zeros(T, 2 * size(cell_dofs, 1))
    le = zeros(T, 2 * size(cell_dofs, 1))
    PETSc.with_local_array!(state.lambda_local; read=true, write=false) do larr
        for (k, cellid) in enumerate(prob.local_cell_ids)
            sdofs = cell_dofs[:, cellid]
            n_e = length(sdofs)
            resize!(fvec, 2 * n_e)
            resize!(le, 2 * n_e)
            _petsc_dmplex_structural_tsadj_terms!(state, k, fvec)
            for (i, sdof) in enumerate(sdofs)
                lidx_u = layout.serial_to_local_u[sdof]
                lidx_v = layout.serial_to_local_v[sdof]
                le[i] = larr[lidx_u + 1]
                le[n_e + i] = larr[lidx_v + 1]
            end
            result[k] =
                dot(view(le, 1:(2 * n_e)), view(fvec, 1:(2 * n_e))) * state.dpx_drho[k]
        end
    end
    PETSc.with_local_array!(yparam; read=false, write=true) do arr
        return copyto!(arr, result)
    end
    return nothing
end

function _petsc_dmplex_structural_ijacobianp_callback(
    ::Ptr{Cvoid},
    ::Cdouble,
    y_ptr::Ptr{Cvoid},
    ydot_ptr::Ptr{Cvoid},
    ::Cdouble,
    ::Ptr{Cvoid},
    ctx_ptr::Ptr{Cvoid},
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScDMPlexStructuralTSAdjointState
    try
        yvec = PETSc.LibPETSc.PetscVec(state.pc, y_ptr; own=false)
        ydotvec = PETSc.LibPETSc.PetscVec(state.pc, ydot_ptr; own=false)
        PETSc.global_to_local!(state.y_local, state.layout.dm, yvec)
        PETSc.global_to_local!(state.ydot_local, state.layout.dm, ydotvec)
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

"""
    petsc_dmplex_transient_elasticity_adjoint_ts(prob; final_time, dt,
        terminal_gradient, ts_type=:beuler, density=prob.density,
        penalty=1.0, xmin=1e-3, density_mass=1.0, damping_mass=0.0,
        damping_stiffness=0.0, initial_displacement=0.0,
        initial_velocity=0.0, load_case=1, adapt_type=:none,
        rtol=nothing, atol=nothing, max_steps=nothing)

Compute a terminal linear-functional transient elasticity sensitivity on a
structural `PETScDMPlexProblem` using PETSc's native `TSAdjoint`. The local
state layout is `[u; v]` per owned node. `terminal_gradient` is either a local
state vector or a function of the final local state vector. Returns `solution`,
`objective`, `gradient` (local owned-cell sensitivities), `initial_gradient`,
`displacement`, `velocity`, `steps`, and `times`.
"""
function petsc_dmplex_transient_elasticity_adjoint_ts(
    prob::PETScDMPlexProblem{T,D};
    final_time::Real,
    dt::Real,
    terminal_gradient,
    ts_type::Symbol=:beuler,
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    density_mass::Real=1.0,
    damping_mass::Real=0.0,
    damping_stiffness::Real=0.0,
    initial_displacement::Real=0.0,
    initial_velocity::Real=0.0,
    load_case::Int=1,
    adapt_type::Symbol=:none,
    rtol::Union{Nothing,Real}=nothing,
    atol::Union{Nothing,Real}=nothing,
    max_steps::Union{Nothing,Integer}=nothing,
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    prob.penalize_load || throw(
        ArgumentError(
            "petsc_dmplex_transient_elasticity_adjoint_ts requires a structural PETScDMPlexProblem.",
        ),
    )
    ts_type in (:beuler, :cn) ||
        throw(ArgumentError("ts_type must be :beuler or :cn, got $(repr(ts_type))."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    ncases = _dmplex_load_case_count(prob)
    1 <= load_case <= ncases ||
        throw(ArgumentError("load_case $load_case is outside 1:$ncases."))
    tf = convert(T, final_time)
    dtt = convert(T, dt)
    (isfinite(tf) && tf > zero(T)) ||
        throw(ArgumentError("final_time must be positive and finite, got $final_time."))
    (isfinite(dtt) && dtt > zero(T)) ||
        throw(ArgumentError("dt must be positive and finite, got $dt."))
    all(
        v -> isfinite(v) && v >= zero(v), (density_mass, damping_mass, damping_stiffness)
    ) || throw(
        ArgumentError(
            "density_mass and damping coefficients must be finite and nonnegative."
        ),
    )
    isfinite(initial_displacement) ||
        throw(ArgumentError("initial_displacement must be finite."))
    isfinite(initial_velocity) || throw(ArgumentError("initial_velocity must be finite."))
    nsteps = round(Int, tf / dtt)
    nsteps >= 1 || throw(ArgumentError("final_time/dt must be at least one step."))
    if adapt_type === :none
        abs(T(nsteps) * dtt - tf) <= T(1.0e-10) * max(one(T), abs(tf)) || throw(
            ArgumentError(
                "final_time must be an integer multiple of dt; got final_time=$final_time and dt=$dt.",
            ),
        )
    end
    step_cap = if max_steps === nothing
        adapt_type === :none ? nsteps : max(1000, 10 * nsteps)
    else
        Int(max_steps)
    end
    step_cap >= 1 || throw(ArgumentError("max_steps must be positive."))
    p = convert(T, penalty)
    xm = convert(T, xmin)
    dpx_drho = Vector{T}(undef, length(prob.density))
    for k in eachindex(dpx_drho)
        rho = max(convert(T, density[k]), xm)
        dpx_drho[k] = p * (one(T) - xm) * rho^(p - one(T))
    end
    layout = _dmplex_build_state_layout(prob, 2 * D)
    dmass = convert(T, density_mass)
    am = convert(T, damping_mass)
    bk = convert(T, damping_stiffness)
    cell_M, cell_A = _dmplex_structural_unit_cell_matrices(
        prob; density_mass=dmass, damping_mass=am, damping_stiffness=bk
    )
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    cell_fpen = Vector{Vector{T}}(undef, length(prob.local_cell_ids))
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        n_e = length(sdofs)
        fpen = zeros(T, n_e)
        if prob.penalize_load
            body = prob.cell_body_loads[k]
            fes = prob.load_matrix === nothing ? prob.elementinfo.fes[cellid] : nothing
            for i in 1:n_e
                prob.fixed_mask[sdofs[i]] && continue
                value = zero(T)
                fes !== nothing && i <= length(fes) && (value += convert(T, fes[i]))
                i <= length(body) && (value += convert(T, body[i]))
                fpen[i] = value
            end
        end
        cell_fpen[k] = fpen
    end
    M_state = PETSc.PetscMat(layout.dm)
    A_state = PETSc.PetscMat(layout.dm)
    J = PETSc.PetscMat(layout.dm)
    load_state = nothing
    y = nothing
    y_local = nothing
    ydot_local = nothing
    lambda = nothing
    mu = nothing
    lambda_local = nothing
    out_local = nothing
    y_scratch = nothing
    work = nothing
    ts = nothing
    pmat = nothing
    state = nothing
    try
        _dmplex_assemble_structural_state!(
            M_state,
            prob,
            layout,
            cell_M,
            cell_A;
            density,
            penalty,
            xmin,
            mass_only=true,
            fixed_diagonal=false,
        )
        _dmplex_assemble_structural_state!(
            A_state, prob, layout, cell_M, cell_A; density, penalty, xmin
        )
        load_state = _dmplex_build_structural_state_rhs(
            prob, layout; case_index=load_case, density, penalty, xmin
        )
        y = _dmplex_initialize_structural_state(
            prob, layout; initial_displacement, initial_velocity
        )
        work = similar(y)
        ts = PETSc.TS(prob.petsclib, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_adapt_type!(ts, adapt_type)
        if rtol !== nothing || atol !== nothing
            PETSc.set_tolerances!(ts; atol, rtol)
        end
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, step_cap)
        if adapt_type === :none
            PETSc.set_exact_final_time!(ts, PETSc.LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
        end
        PETSc.set_ifunction!(ts) do F, _ts, _t, yv, ydot
            mul!(work, M_state, ydot)
            mul!(F, A_state, yv)
            axpy!(one(T), work, F)
            axpy!(-one(T), load_state, F)
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do Amat, _P, _ts, _t, _yv, _ydot, shift
            _dmplex_assemble_structural_state!(
                Amat,
                prob,
                layout,
                cell_M,
                cell_A;
                density,
                penalty,
                xmin,
                shift=convert(T, shift),
            )
            return 0
        end
        PETSc.LibPETSc.TSSetSaveTrajectory(prob.petsclib, ts)
        PETSc.solve!(y, ts)
        fields = _dmplex_state_owned_solution(prob, layout, y)
        solution = fields.state
        objective_qlocal = if terminal_gradient isa Function
            raw = terminal_gradient(copy(solution))
            raw isa AbstractVector || throw(
                ArgumentError(
                    "terminal_gradient function must return an AbstractVector, got $(typeof(raw)).",
                ),
            )
            Vector{T}(raw)
        elseif terminal_gradient isa AbstractVector
            Vector{T}(terminal_gradient)
        else
            throw(
                ArgumentError(
                    "terminal_gradient must be a local state vector or a function of the state, got $(typeof(terminal_gradient)).",
                ),
            )
        end
        length(objective_qlocal) == length(solution) || throw(
            DimensionMismatch(
                "terminal_gradient has length $(length(objective_qlocal)); expected $(length(solution)) local state entries.",
            ),
        )
        objective = MPI.Allreduce(dot(objective_qlocal, solution), +, prob.comm)
        lambda = _dmplex_state_local_to_global(prob, layout, objective_qlocal)
        y_local = PETSc.local_vec(layout.dm)
        ydot_local = PETSc.local_vec(layout.dm)
        PETSc.global_to_local!(y_local, layout.dm, y)
        nlocal_cells = length(prob.local_cell_ids)
        mu = PETSc.PetscVec(
            prob.petsclib, prob.comm, prob.total_cells; local_size=nlocal_cells
        )
        PETSc.with_local_array!(mu; read=false, write=true) do arr
            return fill!(arr, zero(T))
        end
        lambda_local = PETSc.local_vec(layout.dm)
        out_local = PETSc.local_vec(layout.dm)
        y_scratch = PETSc.global_vec(layout.dm)
        state = _PETScDMPlexStructuralTSAdjointState{T}(
            prob.petsclib,
            prob,
            layout,
            prob.comm,
            y_local,
            ydot_local,
            lambda_local,
            out_local,
            y_scratch,
            cell_M,
            cell_A,
            cell_fpen,
            dpx_drho,
            nothing,
        )
        pmat = PETSc.MatShell(
            (yvec, x) -> _petsc_dmplex_structural_tsadj_mult!(state, yvec, x),
            prob.petsclib,
            prob.comm,
            Int(PETSc.LibPETSc.VecGetLocalSize(prob.petsclib, y)),
            nlocal_cells;
            global_rows=Int(PETSc.LibPETSc.VecGetSize(prob.petsclib, y)),
            global_cols=prob.total_cells,
            mult_transpose=(y, x) ->
                _petsc_dmplex_structural_tsadj_mult_transpose!(state, y, x),
        )
        cb = @cfunction(
            _petsc_dmplex_structural_ijacobianp_callback,
            Cint,
            (Ptr{Cvoid}, Cdouble, Ptr{Cvoid}, Ptr{Cvoid}, Cdouble, Ptr{Cvoid}, Ptr{Cvoid}),
        )
        ctx_ptr = pointer_from_objref(state)
        GC.@preserve state begin
            PETSc.LibPETSc.TSSetIJacobianP(prob.petsclib, ts, pmat, cb, ctx_ptr)
            PETSc.LibPETSc.TSSetCostGradients(prob.petsclib, ts, 1, [lambda], [mu])
            PETSc.LibPETSc.TSAdjointSolve(prob.petsclib, ts)
        end
        state.error === nothing || throw(state.error)
        gradient = Vector{T}(undef, nlocal_cells)
        PETSc.with_local_array!(mu; read=true, write=false) do arr
            return copyto!(gradient, arr)
        end
        initial_fields = _dmplex_state_owned_solution(prob, layout, lambda)
        return (;
            solution,
            state=solution,
            displacement=fields.displacement,
            velocity=fields.velocity,
            objective=Float64(objective),
            gradient,
            initial_gradient=initial_fields.state,
            steps=nsteps,
            times=collect(0.0:Float64(dtt):Float64(tf)),
        )
    finally
        state !== nothing && (state.error = nothing)
        pmat === nothing || PETSc.destroy!(pmat)
        y_scratch === nothing || PETSc.destroy!(y_scratch)
        out_local === nothing || PETSc.destroy!(out_local)
        lambda_local === nothing || PETSc.destroy!(lambda_local)
        mu === nothing || PETSc.destroy!(mu)
        lambda === nothing || PETSc.destroy!(lambda)
        ydot_local === nothing || PETSc.destroy!(ydot_local)
        y_local === nothing || PETSc.destroy!(y_local)
        ts === nothing || PETSc.destroy!(ts)
        work === nothing || PETSc.destroy!(work)
        load_state === nothing || PETSc.destroy!(load_state)
        PETSc.destroy!(J)
        PETSc.destroy!(A_state)
        PETSc.destroy!(M_state)
        _destroy_state_layout!(layout)
    end
end
