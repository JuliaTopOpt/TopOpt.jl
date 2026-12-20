function _dmplex_scalar_mass_matrices(prob::PETScDMPlexProblem{T,D}) where {T,D}
    grid = prob.problem.ch.dh.grid
    cv = deepcopy(prob.elementinfo.cellvalues)
    out = Vector{Matrix{T}}(undef, length(prob.local_cell_ids))
    for (k, cellid) in enumerate(prob.local_cell_ids)
        cell = Ferrite.getcells(grid, cellid)
        coords = zeros(Ferrite.Vec{D,T}, length(cell.nodes))
        Ferrite.getcoordinates!(coords, grid, cellid)
        Ferrite.reinit!(cv, coords)
        nb = Ferrite.getnbasefunctions(cv)
        Me = zeros(T, nb, nb)
        for qp in 1:Ferrite.getnquadpoints(cv)
            dV = convert(T, Ferrite.getdetJdV(cv, qp))
            N = [convert(T, Ferrite.shape_value(cv, qp, a)) for a in 1:nb]
            for a in 1:nb, b in 1:nb
                Me[a, b] += N[a] * N[b] * dV
            end
        end
        out[k] = Me
    end
    return out
end

function _dmplex_mass_matrix_masks(prob::PETScDMPlexProblem, Me0s)
    ndof = length(Me0s[1]) > 0 ? size(prob.elementinfo.metadata.cell_dofs, 1) : 0
    ndof == 0 && return copy(Me0s)
    ndof_node = size(prob.elementinfo.metadata.node_dofs, 1)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    masked = Vector{Matrix{eltype(prob.density)}}(undef, length(Me0s))
    for (k, cellid) in enumerate(prob.local_cell_ids)
        M0 = Me0s[k]
        M = zeros(eltype(prob.density), size(M0, 1) * ndof_node, size(M0, 2) * ndof_node)
        sdofs = cell_dofs[:, cellid]
        for a in eachindex(sdofs), b in eachindex(sdofs)
            prob.fixed_mask[sdofs[a]] && continue
            prob.fixed_mask[sdofs[b]] && continue
            for ca in 1:ndof_node, cb in 1:ndof_node
                ca == cb || continue
                ia = (a - 1) * ndof_node + ca
                ib = (b - 1) * ndof_node + cb
                M[ia, ib] = M0[a, b]
            end
        end
        masked[k] = M
    end
    return masked
end

function _dmplex_assemble_mass!(
    prob::PETScDMPlexProblem{T,D},
    M,
    Me_masked,
    cell_dofs;
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    capacity::Real=1.0,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cap = convert(T, capacity)
    PETSc.fill!(M, zero(T))
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        rows = Int[prob.serial_to_global[d] for d in sdofs]
        rho = convert(T, density[k])
        px = xm + (one(T) - xm) * rho^p
        PETSc.set_values!(M, rows, rows, (px * cap) .* Me_masked[k]; mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(M)
    return M
end

function _dmplex_assemble_transient_jacobian!(
    prob::PETScDMPlexProblem{T,D},
    A,
    Me_masked,
    cell_dofs,
    shift::T;
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    capacity::Real=1.0,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cap = convert(T, capacity)
    PETSc.fill!(A, zero(T))
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        rows = Int[prob.serial_to_global[d] for d in sdofs]
        rho = convert(T, density[k])
        px = xm + (one(T) - xm) * rho^p
        Ke_raw = prob.elementinfo.Kes[cellid]
        Ke0 = TopOpt.TopOptProblems.rawmatrix(Ke_raw)
        Ke0_data = Ke0 isa Symmetric ? Ke0.data : Ke0
        Ke = Matrix{T}(px .* (Ke0_data + shift * cap .* Me_masked[k]))
        mask = [prob.fixed_mask[d] for d in sdofs]
        if any(mask)
            for i in eachindex(mask), j in eachindex(mask)
                if mask[i] || mask[j]
                    Ke[i, j] = zero(T)
                end
            end
        end
        PETSc.set_values!(A, rows, rows, Ke; mode=PETSc.ADD_VALUES)
    end
    for row in prob.owned_fixed_rows
        PETSc.set_values!(A, [row], [row], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(A)
    return A
end

function _dmplex_prescribed_heat_value(
    prob::PETScDMPlexProblem, prescribed_function, node::Int, comp::Int, t::T
) where {T}
    if prescribed_function === nothing
        sdof = Int(prob.elementinfo.metadata.node_dofs[comp, node])
        return convert(T, prob.prescribed_values[sdof])
    end
    value = prescribed_function(node, comp, t)
    value isa Real || throw(
        ArgumentError(
            "prescribed_function must return a Real for node $node component $comp, got $(typeof(value)).",
        ),
    )
    out = convert(T, value)
    isfinite(out) ||
        throw(ArgumentError("prescribed_function returned a non-finite value at time $t."))
    return out
end

function _dmplex_prescribed_heat_derivative(
    prob::PETScDMPlexProblem,
    prescribed_function,
    prescribed_derivative,
    node::Int,
    comp::Int,
    t::T,
    δ::T,
) where {T}
    prescribed_function === nothing && return zero(T)
    if prescribed_derivative !== nothing
        value = prescribed_derivative(node, comp, t)
        value isa Real || throw(
            ArgumentError(
                "prescribed_derivative must return a Real for node $node component $comp, got $(typeof(value)).",
            ),
        )
        out = convert(T, value)
        isfinite(out) || throw(
            ArgumentError("prescribed_derivative returned a non-finite value at time $t."),
        )
        return out
    end
    return (
        _dmplex_prescribed_heat_value(prob, prescribed_function, node, comp, t + δ) -
        _dmplex_prescribed_heat_value(prob, prescribed_function, node, comp, t - δ)
    ) / (T(2) * δ)
end

function _dmplex_heat_bc_config(
    prob::PETScDMPlexProblem{T,D}, capacity::T, prescribed_function, prescribed_derivative
) where {T,D}
    metadata = prob.elementinfo.metadata
    ndof_node = size(metadata.node_dofs, 1)
    full_ndofs = length(prob.serial_to_global)
    sdof_node = zeros(Int, full_ndofs)
    sdof_comp = zeros(Int, full_ndofs)
    for node in 1:size(metadata.node_dofs, 2), comp in 1:ndof_node
        sdof = Int(metadata.node_dofs[comp, node])
        sdof_node[sdof] = node
        sdof_comp[sdof] = comp
    end
    Me0 = _dmplex_scalar_mass_matrices(prob)
    cell_K = Vector{Matrix{T}}(undef, length(prob.local_cell_ids))
    cell_dofs = metadata.cell_dofs
    for (k, cellid) in enumerate(prob.local_cell_ids)
        Ke = TopOpt.TopOptProblems.rawmatrix(prob.elementinfo.Kes[cellid])
        cell_K[k] = Matrix{T}(Ke isa Symmetric ? Ke.data : Ke)
        size(cell_K[k]) == (length(cell_dofs[:, cellid]), length(cell_dofs[:, cellid])) ||
            throw(
                DimensionMismatch(
                    "Cell stiffness size $(size(cell_K[k])) does not match cell dofs."
                ),
            )
    end
    fixed_entries = Tuple{Int,Int,Int,Int}[]
    for (i, node) in enumerate(prob.local_vertex_nodes)
        prob.local_vertex_owned[i] || continue
        for comp in 1:ndof_node
            sdof = Int(metadata.node_dofs[comp, node])
            prob.fixed_mask[sdof] || continue
            row = prob.serial_to_global[sdof]
            lidx = prob.serial_to_local[sdof]
            row >= 0 && lidx >= 0 ||
                throw(ArgumentError("Missing PETSc mapping for fixed heat DOF $sdof."))
            push!(fixed_entries, (row, lidx, node, comp))
        end
    end
    return (;
        Me0,
        cell_K,
        sdof_node,
        sdof_comp,
        fixed_entries,
        capacity,
        prescribed_function,
        prescribed_derivative,
    )
end

function _dmplex_apply_time_dependent_heat_bc!(
    F,
    prob::PETScDMPlexProblem{T,D},
    x_local,
    lift_local,
    t::T,
    density,
    penalty::Real,
    xmin::Real,
    cfg,
    δ::T,
) where {T,D}
    pc = prob.petsclib
    PetscInt = PETSc.inttype(pc)
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    PETSc.with_local_array!(lift_local; read=false, write=true) do barr
        return fill!(barr, zero(T))
    end
    for (k, cellid) in enumerate(prob.local_cell_ids)
        sdofs = cell_dofs[:, cellid]
        n = length(sdofs)
        Ke = cfg.cell_K[k]
        Me0 = cfg.Me0[k]
        rho = convert(T, density[k])
        px = xm + (one(T) - xm) * rho^p
        for j in 1:n
            dj = sdofs[j]
            prob.fixed_mask[dj] || continue
            node_j = cfg.sdof_node[dj]
            comp_j = cfg.sdof_comp[dj]
            g = _dmplex_prescribed_heat_value(
                prob, cfg.prescribed_function, node_j, comp_j, t
            )
            gd = _dmplex_prescribed_heat_derivative(
                prob,
                cfg.prescribed_function,
                cfg.prescribed_derivative,
                node_j,
                comp_j,
                t,
                δ,
            )
            (iszero(g) && iszero(gd)) && continue
            for i in 1:n
                di = sdofs[i]
                prob.fixed_mask[di] && continue
                value = px * (Ke[i, j] * g + cfg.capacity * Me0[i, j] * gd)
                iszero(value) && continue
                lidx = prob.serial_to_local[di]
                lidx >= 0 ||
                    throw(ArgumentError("Missing PETSc local index for heat lift DOF $di."))
                PETSc.with_local_array!(lift_local; read=false, write=true) do barr
                    barr[lidx + 1] += value
                    return nothing
                end
            end
        end
    end
    PETSc.local_to_global!(F, prob.dm, lift_local; mode=PETSc.ADD_VALUES)
    PETSc.assemble!(F)
    rows_fixed = PetscInt[]
    vals_fixed = T[]
    PETSc.with_local_array!(x_local; read=true, write=false) do xarr
        for (row, lidx, node, comp) in cfg.fixed_entries
            g = _dmplex_prescribed_heat_value(prob, cfg.prescribed_function, node, comp, t)
            push!(rows_fixed, PetscInt(row))
            push!(vals_fixed, convert(T, xarr[lidx + 1]) - g)
        end
    end
    if !isempty(rows_fixed)
        _DMPLEX_LIB.VecSetValues(
            pc,
            F,
            PetscInt(length(rows_fixed)),
            rows_fixed,
            vals_fixed,
            _DMPLEX_LIB.INSERT_VALUES,
        )
        PETSc.assemble!(F)
    end
    return F
end

function _dmplex_initialize_transient_field!(
    prob::PETScDMPlexProblem{T,D},
    initial_temperature::T;
    prescribed_function=nothing,
    t0::T=zero(T),
) where {T,D}
    u = PETSc.global_vec(prob.dm)
    lvec = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do arr
            return fill!(arr, initial_temperature)
        end
        metadata = prob.elementinfo.metadata
        ndof_node = size(metadata.node_dofs, 1)
        PETSc.with_local_array!(lvec; read=false, write=true) do arr
            for (i, node) in enumerate(prob.local_vertex_nodes)
                for comp in 1:ndof_node
                    sdof = Int(metadata.node_dofs[comp, node])
                    prob.fixed_mask[sdof] || continue
                    lidx = prob.serial_to_local[sdof]
                    lidx >= 0 || continue
                    arr[lidx + 1] = _dmplex_prescribed_heat_value(
                        prob, prescribed_function, node, comp, t0
                    )
                end
            end
            return nothing
        end
        PETSc.local_to_global!(u, prob.dm, lvec; mode=PETSc.INSERT_VALUES)
        PETSc.assemble!(u)
        return u
    catch
        PETSc.destroy!(u)
        rethrow()
    finally
        PETSc.destroy!(lvec)
    end
end

"""
    petsc_dmplex_transient_heat(prob; final_time, dt, capacity=1.0,
        initial_temperature=0.0, load_case=1, density=prob.density,
        penalty=1.0, xmin=1e-3, ts_type=:beuler,
        ksp_opts=(ksp_type="preonly", pc_type="lu"),
        start_time=0.0, initial_solution=nothing, monitor=nothing,
        adapt_type=:none, rtol=nothing, atol=nothing, dt_min=nothing,
        dt_max=nothing, max_steps=nothing, prescribed_function=nothing,
        prescribed_derivative=nothing, event_function=nothing,
        event_nevents=1, event_direction=0, event_terminate=false,
        event_postevent=nothing, event_tolerance=nothing)

Solve transient heat conduction on a `PETScDMPlexProblem` with PETSc TS using
backward Euler or Crank-Nicolson. Static Dirichlet values are represented by the
assembled fixed-row equations. `prescribed_function(node, comp, t)` supplies
time-dependent Dirichlet values in Ferrite node-id/component layout, with
optional `prescribed_derivative(node, comp, t)`; free rows receive the
consistent stiffness and capacity lift terms. TS adaptivity, monitors, and TS
events are supported. Returns local owned-vertex `solution` plus `final_time`,
`dt`, `steps`, `rejected_steps`, `snes_iterations`, `ksp_iterations`, and
`converged_reason`.
"""
function petsc_dmplex_transient_heat(
    prob::PETScDMPlexProblem{T,D};
    final_time::Real,
    dt::Real,
    capacity::Real=1.0,
    initial_temperature::Real=0.0,
    load_case::Int=1,
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    ts_type::Symbol=:beuler,
    ksp_opts=(; ksp_type="preonly", pc_type="lu"),
    start_time::Real=0.0,
    initial_solution=nothing,
    monitor=nothing,
    adapt_type::Symbol=:none,
    rtol::Union{Nothing,Real}=nothing,
    atol::Union{Nothing,Real}=nothing,
    dt_min::Union{Nothing,Real}=nothing,
    dt_max::Union{Nothing,Real}=nothing,
    max_steps::Union{Nothing,Integer}=nothing,
    prescribed_function=nothing,
    prescribed_derivative=nothing,
    event_function=nothing,
    event_nevents::Integer=1,
    event_direction=0,
    event_terminate::Bool=false,
    event_postevent=nothing,
    event_tolerance::Union{Nothing,Real}=nothing,
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    prob.penalize_load && throw(
        ArgumentError("petsc_dmplex_transient_heat requires a heat-transfer problem.")
    )
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    ncases = _dmplex_load_case_count(prob)
    1 <= load_case <= ncases ||
        throw(ArgumentError("load_case $load_case is outside 1:$ncases."))
    ts_type in (:beuler, :cn) ||
        throw(ArgumentError("ts_type must be :beuler or :cn, got $(repr(ts_type))."))
    tf = convert(T, final_time)
    t0 = convert(T, start_time)
    dtt = convert(T, dt)
    cap = convert(T, capacity)
    initial_t = convert(T, initial_temperature)
    isfinite(tf) && isfinite(t0) && tf > t0 ||
        throw(ArgumentError("final_time must be finite and greater than start_time."))
    isfinite(dtt) && dtt > zero(T) ||
        throw(ArgumentError("dt must be positive and finite."))
    isfinite(cap) && cap > zero(T) ||
        throw(ArgumentError("capacity must be positive and finite."))
    adapt_type in (:none, :basic, :cfl, :dsp, :bdf, :grow, :trim, :size) ||
        throw(ArgumentError("unsupported TS adapt_type $(repr(adapt_type))."))
    for tol in (rtol, atol)
        tol === nothing && continue
        (isfinite(tol) && tol >= 0) ||
            throw(ArgumentError("TS tolerances must be finite and nonnegative."))
    end
    dt_min === nothing ||
        (isfinite(dt_min) && dt_min >= 0) ||
        throw(ArgumentError("dt_min must be finite and nonnegative."))
    dt_max === nothing ||
        (isfinite(dt_max) && dt_max > 0) ||
        throw(ArgumentError("dt_max must be finite and positive."))
    monitor === nothing ||
        monitor isa Function ||
        throw(ArgumentError("monitor must be a function or nothing."))
    event_function === nothing ||
        event_function isa Function ||
        throw(ArgumentError("event_function must be a function or nothing."))
    event_postevent === nothing ||
        event_postevent isa Function ||
        throw(ArgumentError("event_postevent must be a function or nothing."))
    event_nevents >= 1 || throw(ArgumentError("event_nevents must be positive."))
    prescribed_function === nothing ||
        prescribed_function isa Function ||
        throw(ArgumentError("prescribed_function must be a function or nothing."))
    if prescribed_derivative !== nothing
        prescribed_function === nothing &&
            throw(ArgumentError("prescribed_derivative requires prescribed_function."))
        prescribed_derivative isa Function ||
            throw(ArgumentError("prescribed_derivative must be a function or nothing."))
    end
    time_dep = prescribed_function !== nothing
    nsteps = round(Int, (tf - t0) / dtt)
    nsteps >= 1 ||
        throw(ArgumentError("(final_time - start_time)/dt must be at least one step."))
    step_cap = if adapt_type === :none
        abs(T(nsteps) * dtt - (tf - t0)) <= T(1.0e-10) * max(one(T), abs(tf - t0)) ||
            throw(
                ArgumentError("final_time - start_time must be an integer multiple of dt."),
            )
        max_steps === nothing ? nsteps : Int(max_steps)
    else
        max_steps === nothing ? max(1000, 10 * nsteps) : Int(max_steps)
    end
    step_cap >= 1 || throw(ArgumentError("max_steps must be positive."))
    Me0 = _dmplex_scalar_mass_matrices(prob)
    Me_masked = _dmplex_mass_matrix_masks(prob, Me0)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    pc = prob.petsclib
    K = PETSc.PetscMat(prob.dm)
    M = PETSc.PetscMat(prob.dm)
    J = PETSc.PetscMat(prob.dm)
    load = nothing
    u = nothing
    u_local = nothing
    work = nothing
    ts = nothing
    bc_cfg = nothing
    x_bc_local = nothing
    lift_local = nothing
    bc_delta = sqrt(eps(T)) * max(one(T), abs(tf))
    try
        if time_dep
            bc_cfg = _dmplex_heat_bc_config(
                prob, cap, prescribed_function, prescribed_derivative
            )
            x_bc_local = PETSc.local_vec(prob.dm)
            lift_local = PETSc.local_vec(prob.dm)
        end
        load = _dmplex_build_rhs(
            prob;
            case_index=load_case,
            density,
            penalty,
            xmin,
            include_inhomogeneous=!time_dep,
        )
        if initial_solution === nothing
            u = _dmplex_initialize_transient_field!(
                prob, initial_t; prescribed_function, t0
            )
        else
            u, u_local = _dmplex_solution_to_ghosted_vec(prob, initial_solution)
        end
        _dmplex_assemble_matrix!(prob, K; density, penalty, xmin)
        _dmplex_assemble_mass!(
            prob, M, Me_masked, cell_dofs; density, penalty, xmin, capacity
        )
        work = similar(u)
        u_local === nothing && (u_local = PETSc.local_vec(prob.dm))
        ts = PETSc.TS(pc, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_adapt_type!(ts, adapt_type)
        if rtol !== nothing || atol !== nothing
            PETSc.set_tolerances!(ts; atol, rtol)
        end
        if dt_min !== nothing || dt_max !== nothing
            adapt = PETSc.LibPETSc.TSGetAdapt(pc, ts)
            hmin = dt_min === nothing ? zero(T) : convert(T, dt_min)
            hmax = dt_max === nothing ? convert(T, T(1.0e30)) : convert(T, dt_max)
            PETSc.LibPETSc.TSAdaptSetStepLimits(pc, adapt, hmin, hmax)
        end
        PETSc.set_time!(ts, t0)
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, step_cap)
        if adapt_type === :none
            PETSc.set_exact_final_time!(ts, PETSc.LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
        end
        if monitor !== nothing
            PETSc.set_monitor!(ts) do _ts_obj, step, t, uvec
                vals = PETSc.with_local_array!(uvec; read=true, write=false) do arr
                    return Vector{T}(arr)
                end
                monitor(Int(step), Float64(t), vals)
                return nothing
            end
        end
        PETSc.set_ifunction!(ts) do F, _ts, _t, x, xdot
            mul!(work, M, xdot)
            mul!(F, K, x)
            axpy!(one(T), work, F)
            axpy!(-one(T), load, F)
            if time_dep
                PETSc.global_to_local!(x_bc_local, prob.dm, x)
                _dmplex_apply_time_dependent_heat_bc!(
                    F,
                    prob,
                    x_bc_local,
                    lift_local,
                    convert(T, _t),
                    density,
                    penalty,
                    xmin,
                    bc_cfg,
                    bc_delta,
                )
            end
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do A, _P, _ts, _t, _x, _xdot, shift
            _dmplex_assemble_transient_jacobian!(
                prob,
                A,
                Me_masked,
                cell_dofs,
                convert(T, shift);
                density,
                penalty,
                xmin,
                capacity,
            )
            return 0
        end
        if event_function !== nothing
            petsc_ts_set_events!(
                ts,
                event_function;
                nevents=event_nevents,
                direction=event_direction,
                terminate=event_terminate,
                postevent=event_postevent,
                tolerance=event_tolerance,
            )
        end
        PETSc.solve!(u, ts)
        PETSc.global_to_local!(u_local, prob.dm, u)
        solution = _dmplex_local_solution(prob, u_local)
        return (;
            solution,
            final_time=Float64(PETSc.solve_time(ts)),
            dt=Float64(dtt),
            steps=Int(PETSc.step_number(ts)),
            rejected_steps=Int(PETSc.step_rejections(ts)),
            snes_iterations=Int(PETSc.snes_iterations(ts)),
            ksp_iterations=Int(PETSc.ksp_iterations(ts)),
            converged_reason=PETSc.converged_reason(ts),
        )
    finally
        ts === nothing || begin
            petsc_ts_clear_events!(ts)
            PETSc.destroy!(ts)
        end
        work === nothing || PETSc.destroy!(work)
        lift_local === nothing || PETSc.destroy!(lift_local)
        x_bc_local === nothing || PETSc.destroy!(x_bc_local)
        u_local === nothing || PETSc.destroy!(u_local)
        u === nothing || PETSc.destroy!(u)
        load === nothing || PETSc.destroy!(load)
        PETSc.destroy!(J)
        PETSc.destroy!(M)
        PETSc.destroy!(K)
    end
end

mutable struct _PETScDMPlexHeatTSAdjointState{T}
    pc::Any
    prob::Any
    comm::Any
    u_local::Any
    udot_local::Any
    lambda_local::Any
    out_local::Any
    y_scratch::Any
    dpx_drho::Vector{T}
    Ke_masked::Vector{Matrix{T}}
    Me_masked::Vector{Matrix{T}}
    bc_cfg::Any
    bc_delta::T
    current_t::T
    error::Any
end

function _petsc_dmplex_tsadj_terms!(
    state::_PETScDMPlexHeatTSAdjointState{T}, k::Int, out::Vector{T}
) where {T}
    prob = state.prob
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    cellid = prob.local_cell_ids[k]
    sdofs = cell_dofs[:, cellid]
    n = length(sdofs)
    ue = Vector{T}(undef, n)
    de = Vector{T}(undef, n)
    PETSc.with_local_array!(state.u_local; read=true, write=false) do uarr
        PETSc.with_local_array!(state.udot_local; read=true, write=false) do darr
            for a in eachindex(sdofs)
                lidx = prob.serial_to_local[sdofs[a]]
                lidx >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $(sdofs[a]) of cell $cellid is not mapped to the DMPlex local section.",
                    ),
                )
                ue[a] = uarr[lidx + 1]
                de[a] = darr[lidx + 1]
            end
        end
    end
    Kv = state.Ke_masked[k] * ue
    Mv = state.Me_masked[k] * de
    for i in eachindex(out)
        out[i] = Kv[i] + Mv[i]
    end
    # Dirichlet lift terms (stiffness and capacity) contribute to the density
    # derivative of the free-row residual; fixed rows do not depend on density.
    cfg = state.bc_cfg
    Ke0 = TopOpt.TopOptProblems.rawmatrix(prob.elementinfo.Kes[cellid])
    Ke_data = Ke0 isa Symmetric ? Ke0.data : Ke0
    for a in eachindex(sdofs)
        prob.fixed_mask[sdofs[a]] && continue
        for b in eachindex(sdofs)
            db = sdofs[b]
            prob.fixed_mask[db] || continue
            node_b = cfg.sdof_node[db]
            comp_b = cfg.sdof_comp[db]
            g = _dmplex_prescribed_heat_value(
                prob, cfg.prescribed_function, node_b, comp_b, state.current_t
            )
            gd = _dmplex_prescribed_heat_derivative(
                prob,
                cfg.prescribed_function,
                cfg.prescribed_derivative,
                node_b,
                comp_b,
                state.current_t,
                state.bc_delta,
            )
            (iszero(g) && iszero(gd)) && continue
            out[a] += Ke_data[a, b] * g + cfg.capacity * cfg.Me0[k][a, b] * gd
        end
    end
    return out
end

function _petsc_dmplex_tsadj_mult!(
    state::_PETScDMPlexHeatTSAdjointState{T}, y, xparam
) where {T}
    prob = state.prob
    nlocal_cells = length(prob.local_cell_ids)
    xp = Vector{T}(undef, nlocal_cells)
    PETSc.with_local_array!(xparam; read=true, write=false) do arr
        return copyto!(xp, arr)
    end
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    PETSc.with_local_array!(state.out_local; read=false, write=true) do barr
        return fill!(barr, zero(T))
    end
    for (k, cellid) in enumerate(prob.local_cell_ids)
        iszero(xp[k]) && continue
        factor = xp[k] * state.dpx_drho[k]
        iszero(factor) && continue
        sdofs = cell_dofs[:, cellid]
        fvec = zeros(T, length(sdofs))
        _petsc_dmplex_tsadj_terms!(state, k, fvec)
        PETSc.with_local_array!(state.out_local; read=false, write=true) do barr
            for a in eachindex(sdofs)
                lidx = prob.serial_to_local[sdofs[a]]
                lidx >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $(sdofs[a]) of cell $cellid is not mapped to the DMPlex local section.",
                    ),
                )
                barr[lidx + 1] += factor * fvec[a]
            end
        end
    end
    PETSc.fill!(state.y_scratch, zero(T))
    PETSc.local_to_global!(state.y_scratch, prob.dm, state.out_local; mode=PETSc.ADD_VALUES)
    PETSc.assemble!(state.y_scratch)
    copyto!(y, state.y_scratch)
    return nothing
end

function _petsc_dmplex_tsadj_mult_transpose!(
    state::_PETScDMPlexHeatTSAdjointState{T}, yparam, xstate
) where {T}
    prob = state.prob
    nlocal_cells = length(prob.local_cell_ids)
    PETSc.global_to_local!(state.lambda_local, prob.dm, xstate)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    result = zeros(T, nlocal_cells)
    PETSc.with_local_array!(state.lambda_local; read=true, write=false) do larr
        for (k, cellid) in enumerate(prob.local_cell_ids)
            sdofs = cell_dofs[:, cellid]
            fvec = zeros(T, length(sdofs))
            _petsc_dmplex_tsadj_terms!(state, k, fvec)
            le = zeros(T, length(sdofs))
            for a in eachindex(sdofs)
                lidx = prob.serial_to_local[sdofs[a]]
                lidx >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $(sdofs[a]) of cell $cellid is not mapped to the DMPlex local section.",
                    ),
                )
                le[a] = larr[lidx + 1]
            end
            result[k] = dot(le, fvec) * state.dpx_drho[k]
        end
    end
    PETSc.with_local_array!(yparam; read=false, write=true) do arr
        return copyto!(arr, result)
    end
    return nothing
end

function _petsc_dmplex_heat_ijacobianp_callback(
    ::Ptr{Cvoid},
    time::Cdouble,
    u_ptr::Ptr{Cvoid},
    udot_ptr::Ptr{Cvoid},
    ::Cdouble,
    ::Ptr{Cvoid},
    ctx_ptr::Ptr{Cvoid},
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScDMPlexHeatTSAdjointState
    try
        state.current_t = convert(typeof(state.current_t), time)
        uvec = PETSc.LibPETSc.PetscVec(state.pc, u_ptr; own=false)
        udotvec = PETSc.LibPETSc.PetscVec(state.pc, udot_ptr; own=false)
        PETSc.global_to_local!(state.u_local, state.prob.dm, uvec)
        PETSc.global_to_local!(state.udot_local, state.prob.dm, udotvec)
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

"""
    petsc_dmplex_transient_heat_adjoint_ts(prob; final_time, dt,
        terminal_gradient, ts_type=:beuler, capacity=1.0,
        initial_temperature=0.0, load_case=1, density=prob.density,
        penalty=1.0, xmin=1e-3, ksp_opts=...)

Compute a terminal linear-functional transient heat sensitivity on a
`PETScDMPlexProblem` using PETSc's native `TSAdjoint`. Static Dirichlet values
and time-dependent `prescribed_function(node, comp, t)` (with optional
`prescribed_derivative`) are supported. `terminal_gradient` is either a local
owned-node vector or a function of the final local solution. Returns
`solution`, `objective`, `gradient`, `initial_gradient`, `steps`, and `times`.
"""
function petsc_dmplex_transient_heat_adjoint_ts(
    prob::PETScDMPlexProblem{T,D};
    final_time::Real,
    dt::Real,
    terminal_gradient,
    ts_type::Symbol=:beuler,
    capacity::Real=1.0,
    initial_temperature::Real=0.0,
    load_case::Int=1,
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="preonly", pc_type="lu"),
    prescribed_function=nothing,
    prescribed_derivative=nothing,
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    prob.penalize_load && throw(
        ArgumentError(
            "petsc_dmplex_transient_heat_adjoint_ts requires a heat-transfer problem."
        ),
    )
    prescribed_function === nothing ||
        prescribed_function isa Function ||
        throw(ArgumentError("prescribed_function must be a function or nothing."))
    if prescribed_derivative !== nothing
        prescribed_function === nothing &&
            throw(ArgumentError("prescribed_derivative requires prescribed_function."))
        prescribed_derivative isa Function ||
            throw(ArgumentError("prescribed_derivative must be a function or nothing."))
    end
    time_dep = prescribed_function !== nothing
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
    cap = convert(T, capacity)
    initial_t = convert(T, initial_temperature)
    isfinite(tf) && tf > zero(T) ||
        throw(ArgumentError("final_time must be positive and finite."))
    isfinite(dtt) && dtt > zero(T) ||
        throw(ArgumentError("dt must be positive and finite."))
    isfinite(cap) && cap > zero(T) ||
        throw(ArgumentError("capacity must be positive and finite."))
    nsteps = round(Int, tf / dtt)
    nsteps >= 1 || throw(ArgumentError("final_time/dt must be at least one step."))
    abs(T(nsteps) * dtt - tf) <= T(1.0e-10) * max(one(T), abs(tf)) ||
        throw(ArgumentError("final_time must be an integer multiple of dt."))
    p = convert(T, penalty)
    xm = convert(T, xmin)
    dpx_drho = Vector{T}(undef, length(prob.density))
    for k in eachindex(dpx_drho)
        rho = max(convert(T, density[k]), xm)
        dpx_drho[k] = p * (one(T) - xm) * rho^(p - one(T))
    end
    Me0 = _dmplex_scalar_mass_matrices(prob)
    Me_masked = _dmplex_mass_matrix_masks(prob, Me0)
    bc_cfg = _dmplex_heat_bc_config(prob, cap, prescribed_function, prescribed_derivative)
    bc_delta = sqrt(eps(T)) * max(one(T), abs(tf))
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    Ke_masked = Vector{Matrix{T}}(undef, length(prob.local_cell_ids))
    for (k, cellid) in enumerate(prob.local_cell_ids)
        Ke0 = TopOpt.TopOptProblems.rawmatrix(prob.elementinfo.Kes[cellid])
        Ke_data = Ke0 isa Symmetric ? Ke0.data : Ke0
        Ke = Matrix{T}(Ke_data)
        sdofs = cell_dofs[:, cellid]
        size(Ke, 1) == length(sdofs) || throw(
            DimensionMismatch(
                "element stiffness size $(size(Ke)) does not match cell dofs."
            ),
        )
        if any(prob.fixed_mask[d] for d in sdofs)
            for a in eachindex(sdofs), b in eachindex(sdofs)
                if prob.fixed_mask[sdofs[a]] || prob.fixed_mask[sdofs[b]]
                    Ke[a, b] = zero(T)
                end
            end
        end
        Ke_masked[k] = Ke
    end
    pc = prob.petsclib
    K = PETSc.PetscMat(prob.dm)
    M = PETSc.PetscMat(prob.dm)
    J = PETSc.PetscMat(prob.dm)
    load = nothing
    u = nothing
    u_local = nothing
    udot_local = nothing
    lambda = nothing
    mu = nothing
    lambda_local = nothing
    out_local = nothing
    y_scratch = nothing
    work = nothing
    ts = nothing
    pmat = nothing
    state = nothing
    x_bc_local = time_dep ? PETSc.local_vec(prob.dm) : nothing
    lift_local = time_dep ? PETSc.local_vec(prob.dm) : nothing
    try
        load = _dmplex_build_rhs(
            prob;
            case_index=load_case,
            density,
            penalty,
            xmin,
            include_inhomogeneous=!time_dep,
        )
        u = _dmplex_initialize_transient_field!(
            prob, initial_t; prescribed_function, t0=zero(T)
        )
        _dmplex_assemble_matrix!(prob, K; density, penalty, xmin)
        _dmplex_assemble_mass!(
            prob, M, Me_masked, cell_dofs; density, penalty, xmin, capacity
        )
        work = similar(u)
        u_local = PETSc.local_vec(prob.dm)
        udot_local = PETSc.local_vec(prob.dm)
        ts = PETSc.TS(pc, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, nsteps)
        PETSc.set_exact_final_time!(ts, PETSc.LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
        PETSc.set_ifunction!(ts) do F, _ts, _t, x, xdot
            mul!(work, M, xdot)
            mul!(F, K, x)
            axpy!(one(T), work, F)
            axpy!(-one(T), load, F)
            if time_dep
                PETSc.global_to_local!(x_bc_local, prob.dm, x)
                _dmplex_apply_time_dependent_heat_bc!(
                    F,
                    prob,
                    x_bc_local,
                    lift_local,
                    convert(T, _t),
                    density,
                    penalty,
                    xmin,
                    bc_cfg,
                    bc_delta,
                )
            end
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do A, _P, _ts, _t, _x, _xdot, shift
            _dmplex_assemble_transient_jacobian!(
                prob,
                A,
                Me_masked,
                cell_dofs,
                convert(T, shift);
                density,
                penalty,
                xmin,
                capacity,
            )
            return 0
        end
        PETSc.LibPETSc.TSSetSaveTrajectory(pc, ts)
        PETSc.solve!(u, ts)
        PETSc.global_to_local!(u_local, prob.dm, u)
        solution = _dmplex_local_solution(prob, u_local)
        nlocal = length(solution)
        qlocal = if terminal_gradient isa Function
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
                    "terminal_gradient must be a local vector or a function of the solution, got $(typeof(terminal_gradient)).",
                ),
            )
        end
        length(qlocal) == nlocal || throw(
            DimensionMismatch(
                "terminal_gradient has length $(length(qlocal)); expected $nlocal local entries.",
            ),
        )
        objective = MPI.Allreduce(dot(qlocal, solution), +, prob.comm)
        lambda, qlocal_ghost = _dmplex_solution_to_ghosted_vec(prob, qlocal)
        PETSc.destroy!(qlocal_ghost)
        nlocal_cells = length(prob.local_cell_ids)
        mu = PETSc.PetscVec(pc, prob.comm, prob.total_cells; local_size=nlocal_cells)
        PETSc.with_local_array!(mu; read=false, write=true) do arr
            return fill!(arr, zero(T))
        end
        lambda_local = PETSc.local_vec(prob.dm)
        out_local = PETSc.local_vec(prob.dm)
        y_scratch = PETSc.global_vec(prob.dm)
        state = _PETScDMPlexHeatTSAdjointState{T}(
            pc,
            prob,
            prob.comm,
            u_local,
            udot_local,
            lambda_local,
            out_local,
            y_scratch,
            dpx_drho,
            Ke_masked,
            Me_masked,
            bc_cfg,
            bc_delta,
            zero(T),
            nothing,
        )
        pmat = PETSc.MatShell(
            (y, x) -> _petsc_dmplex_tsadj_mult!(state, y, x),
            pc,
            prob.comm,
            Int(PETSc.LibPETSc.VecGetLocalSize(pc, u)),
            nlocal_cells;
            global_rows=Int(PETSc.LibPETSc.VecGetSize(pc, u)),
            global_cols=prob.total_cells,
            mult_transpose=(y, x) -> _petsc_dmplex_tsadj_mult_transpose!(state, y, x),
        )
        cb = @cfunction(
            _petsc_dmplex_heat_ijacobianp_callback,
            Cint,
            (Ptr{Cvoid}, Cdouble, Ptr{Cvoid}, Ptr{Cvoid}, Cdouble, Ptr{Cvoid}, Ptr{Cvoid}),
        )
        ctx_ptr = pointer_from_objref(state)
        GC.@preserve state begin
            PETSc.LibPETSc.TSSetIJacobianP(pc, ts, pmat, cb, ctx_ptr)
            PETSc.LibPETSc.TSSetCostGradients(pc, ts, 1, [lambda], [mu])
            PETSc.LibPETSc.TSAdjointSolve(pc, ts)
        end
        state.error === nothing || throw(state.error)
        gradient = Vector{T}(undef, nlocal_cells)
        PETSc.with_local_array!(mu; read=true, write=false) do arr
            return copyto!(gradient, arr)
        end
        PETSc.global_to_local!(lambda_local, prob.dm, lambda)
        initial_gradient = _dmplex_local_solution(prob, lambda_local)
        return (;
            solution,
            objective=Float64(objective),
            gradient,
            initial_gradient,
            steps=nsteps,
            times=collect(0.0:Float64(dtt):Float64(tf)),
        )
    finally
        state !== nothing && (state.error = nothing)
        lift_local === nothing || PETSc.destroy!(lift_local)
        x_bc_local === nothing || PETSc.destroy!(x_bc_local)
        pmat === nothing || PETSc.destroy!(pmat)
        y_scratch === nothing || PETSc.destroy!(y_scratch)
        out_local === nothing || PETSc.destroy!(out_local)
        lambda_local === nothing || PETSc.destroy!(lambda_local)
        mu === nothing || PETSc.destroy!(mu)
        lambda === nothing || PETSc.destroy!(lambda)
        udot_local === nothing || PETSc.destroy!(udot_local)
        u_local === nothing || PETSc.destroy!(u_local)
        ts === nothing || PETSc.destroy!(ts)
        J === nothing || PETSc.destroy!(J)
        M === nothing || PETSc.destroy!(M)
        K === nothing || PETSc.destroy!(K)
        load === nothing || PETSc.destroy!(load)
        work === nothing || PETSc.destroy!(work)
        u === nothing || PETSc.destroy!(u)
    end
end
