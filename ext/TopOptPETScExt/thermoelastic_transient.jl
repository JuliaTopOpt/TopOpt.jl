function _dmda_thermo_state_layout(
    prob::PETScDMDAThermoElasticProblem{T,D}, da_state, state_ndof::Int
) where {T,D}
    corners = _corner_offsets(Val(D))
    cell_stencils = Vector{Vector{PETSc.MatStencil}}(undef, length(prob.owned_cells))
    cell_masks = Vector{BitVector}(undef, length(prob.owned_cells))
    for (e, cell) in enumerate(prob.owned_cells)
        stencils = PETSc.MatStencil[]
        mask = falses(length(corners) * state_ndof)
        for (a, off) in enumerate(corners)
            node = ntuple(d -> cell[d] + off[d], Val(D))
            for comp in 1:state_ndof
                idx = (a - 1) * state_ndof + comp
                push!(stencils, _dmda_state_stencil(node, comp))
                fixed = if comp <= D
                    prob.fixed_u_pred(node, comp)
                elseif comp <= 2D
                    prob.fixed_u_pred(node, comp - D)
                else
                    prob.fixed_T_pred(node, 1)
                end
                mask[idx] = fixed
            end
        end
        cell_stencils[e] = stencils
        cell_masks[e] = mask
    end
    fixed_stencils = PETSc.MatStencil[]
    for node in _dmda_owned_nodes_thermo(prob)
        for comp in 1:D
            prob.fixed_u_pred(node, comp) || continue
            push!(fixed_stencils, _dmda_state_stencil(node, comp))
            push!(fixed_stencils, _dmda_state_stencil(node, D + comp))
        end
        if prob.fixed_T_pred(node, 1)
            push!(fixed_stencils, _dmda_state_stencil(node, 2D + 1))
        end
    end
    return cell_stencils, cell_masks, fixed_stencils
end

function _dmda_thermo_state_cell_matrices(
    prob::PETScDMDAThermoElasticProblem{T,D};
    density,
    penalty::Real,
    xmin::Real,
    density_mass::Real,
    heat_capacity::Real,
    damping_mass::Real,
    damping_stiffness::Real,
) where {T,D}
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    ndof = D + 1
    state_ndof = 2D + 1
    Me_scalar = _q1_heat_mass(T, Val(D), prob.sizes)
    Bmat, bref = _q1_thermoelastic_B(T, Val(D), prob.sizes, prob.E, prob.nu, prob.alpha)
    p = convert(T, penalty)
    xm = convert(T, xmin)
    dmass = convert(T, density_mass)
    hcap = convert(T, heat_capacity)
    am = convert(T, damping_mass)
    bk = convert(T, damping_stiffness)
    cell_M = Vector{Matrix{T}}(undef, length(prob.owned_cells))
    cell_A = Vector{Matrix{T}}(undef, length(prob.owned_cells))
    for (e, cell) in enumerate(prob.owned_cells)
        rho = convert(T, density[e])
        px = xm + (one(T) - xm) * rho^p
        nloc = nb * state_ndof
        M0 = zeros(T, nloc, nloc)
        A0 = zeros(T, nloc, nloc)
        for a in 1:nb, b in 1:nb
            for α in 1:D
                ai = (a - 1) * state_ndof + α
                bi = (b - 1) * state_ndof + α
                ai_v = (a - 1) * state_ndof + D + α
                bi_v = (b - 1) * state_ndof + D + α
                Me = px * dmass * Me_scalar[a, b]
                M0[ai, bi] += Me
                M0[ai_v, bi_v] += Me
                A0[ai, bi_v] -= Me
                ke = px * prob.Ke_u0[(a - 1) * D + α, (b - 1) * D + α]
                A0[ai_v, bi] += ke
                A0[ai_v, bi_v] += px * (am * dmass * Me_scalar[a, b]) + bk * ke
            end
            # Thermoelastic coupling -B*T in the mechanical equilibrium row.
            T_b = (b - 1) * state_ndof + state_ndof
            for α in 1:D
                v_a = (a - 1) * state_ndof + D + α
                A0[v_a, T_b] -= px * Bmat[(a - 1) * D + α, b]
            end
            ta = (a - 1) * state_ndof + state_ndof
            tb = (b - 1) * state_ndof + state_ndof
            M0[ta, tb] += px * hcap * Me_scalar[a, b]
            A0[ta, tb] += px * prob.Ke_T0[a, b]
        end
        # Fixed rows are algebraic y_i = prescribed_value; keep columns in free
        # rows so nonzero fixed temperatures couple correctly.
        for (a, off) in enumerate(corners)
            node = ntuple(d -> cell[d] + off[d], Val(D))
            for comp in 1:state_ndof
                idx = (a - 1) * state_ndof + comp
                fixed = if comp <= D
                    prob.fixed_u_pred(node, comp)
                elseif comp <= 2D
                    prob.fixed_u_pred(node, comp - D)
                else
                    prob.fixed_T_pred(node, 1)
                end
                if fixed
                    M0[idx, :] .= zero(T)
                    A0[idx, :] .= zero(T)
                end
            end
        end
        cell_M[e] = M0
        cell_A[e] = A0
    end
    return cell_M, cell_A, bref
end

function _dmda_thermo_state_assemble!(
    mat, cell_mats, cell_stencils, fixed_stencils; add_fixed_diagonal::Bool=true
)
    T = eltype(cell_mats[1])
    PETSc.fill!(mat, zero(T))
    for (e, stencils) in enumerate(cell_stencils)
        PETSc.set_values!(mat, stencils, stencils, cell_mats[e]; mode=PETSc.ADD_VALUES)
    end
    if add_fixed_diagonal
        for st in fixed_stencils
            PETSc.set_values!(mat, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
        end
    end
    PETSc.assemble!(mat)
    return mat
end

function _dmda_thermo_state_jacobian!(
    prob::PETScDMDAThermoElasticProblem{T,D},
    mat,
    cell_A,
    cell_M,
    cell_stencils,
    fixed_stencils,
    shift::T;
    density,
    penalty::Real,
    xmin::Real,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    PETSc.fill!(mat, zero(T))
    for (e, stencils) in enumerate(cell_stencils)
        # cell_A/cell_M already include px at the current density; rebuild the
        # shift combination in place for this time step.
        A = cell_A[e] .+ shift .* cell_M[e]
        PETSc.set_values!(mat, stencils, stencils, A; mode=PETSc.ADD_VALUES)
    end
    for st in fixed_stencils
        PETSc.set_values!(mat, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(mat)
    return mat
end

function _dmda_thermo_state_load(
    prob::PETScDMDAThermoElasticProblem{T,D},
    da_state,
    state_ndof::Int;
    density,
    penalty::Real,
    xmin::Real,
    load_case::Int,
    bref,
) where {T,D}
    corners = _corner_offsets(Val(D))
    p = convert(T, penalty)
    xm = convert(T, xmin)
    load = PETSc.global_vec(da_state)
    lvec = PETSc.local_vec(da_state)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do barr
            fill!(barr, zero(T))
            lg = PETSc.reshape_local_array(barr, da_state, state_ndof)
            for (e, cell) in enumerate(prob.owned_cells)
                rho = convert(T, density[e])
                px = xm + (one(T) - xm) * rho^p
                for (a, off) in enumerate(corners)
                    node = ntuple(d -> cell[d] + off[d], Val(D))
                    for comp in 1:D
                        lg[D + comp, node...] -= px * prob.Tref * bref[(a - 1) * D + comp]
                    end
                end
            end
        end
        PETSc.local_to_global!(load, da_state, lvec; mode=PETSc.ADD_VALUES)
        PETSc.assemble!(load)
        own = PETSc.corners(prob.dm)
        lc = load_case
        PETSc.with_local_array!(load; read=false, write=true) do larr
            lg = PETSc.reshape_local_array(larr, da_state, state_ndof)
            if lc <= length(prob.load_cases)
                for (node, comp, value) in prob.load_cases[lc]
                    _dmda_owned_node(own, node) || continue
                    lg[D + comp, node...] += convert(T, value)
                end
            end
            if lc <= length(prob.heat_loads)
                for (node, comp, value) in prob.heat_loads[lc]
                    _dmda_owned_node(own, node) || continue
                    lg[state_ndof, node...] += convert(T, value)
                end
            end
            for node in _dmda_owned_nodes_thermo(prob)
                for comp in 1:D
                    prob.fixed_u_pred(node, comp) && (lg[comp, node...] = zero(T))
                    prob.fixed_u_pred(node, comp) && (lg[D + comp, node...] = zero(T))
                end
                prob.fixed_T_pred(node, 1) && (
                    lg[state_ndof, node...] = convert(
                        T, get(prob.fixed_T_values, (node, 1), zero(T))
                    )
                )
            end
        end
        return load
    catch
        PETSc.destroy!(load)
        rethrow()
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmda_thermo_state_solution(
    prob::PETScDMDAThermoElasticProblem{T,D}, da_state, state_ndof::Int, y
) where {T,D}
    ylocal = PETSc.local_vec(da_state)
    try
        PETSc.global_to_local!(ylocal, da_state, y)
        owned = _dmda_owned_nodes_thermo(prob)
        state = Vector{T}(undef, state_ndof * length(owned))
        displacement = Vector{T}(undef, D * length(owned))
        velocity = Vector{T}(undef, D * length(owned))
        temperature = Vector{T}(undef, length(owned))
        PETSc.with_local_array!(ylocal; read=true, write=false) do arr
            yg = PETSc.reshape_local_array(arr, da_state, state_ndof)
            spos = 0
            dpos = 0
            tpos = 0
            for node in owned
                for comp in 1:D
                    dpos += 1
                    displacement[dpos] = yg[comp, node...]
                    velocity[dpos] = yg[D + comp, node...]
                end
                tpos += 1
                temperature[tpos] = yg[state_ndof, node...]
                for comp in 1:state_ndof
                    spos += 1
                    state[spos] = yg[comp, node...]
                end
            end
        end
        return (; state, displacement, velocity, temperature)
    finally
        PETSc.destroy!(ylocal)
    end
end

function _dmda_thermo_state_initialize!(
    y,
    prob::PETScDMDAThermoElasticProblem{T,D},
    da_state,
    state_ndof::Int;
    initial_displacement::Real=0.0,
    initial_velocity::Real=0.0,
    initial_temperature::Real=0.0,
) where {T,D}
    PETSc.fill!(y, zero(T))
    PETSc.with_local_array!(y; read=false, write=true) do arr
        yg = PETSc.reshape_local_array(arr, da_state, state_ndof)
        for node in _dmda_owned_nodes_thermo(prob)
            for comp in 1:D
                fixed = prob.fixed_u_pred(node, comp)
                yg[comp, node...] = fixed ? zero(T) : convert(T, initial_displacement)
                yg[D + comp, node...] = fixed ? zero(T) : convert(T, initial_velocity)
            end
            if prob.fixed_T_pred(node, 1)
                yg[state_ndof, node...] = convert(
                    T, get(prob.fixed_T_values, (node, 1), zero(T))
                )
            else
                yg[state_ndof, node...] = convert(T, initial_temperature)
            end
        end
    end
    return y
end

"""
    petsc_dmda_transient_thermoelasticity(prob; final_time, dt,
        density=prob.density, penalty=3.0, xmin=1e-3,
        density_mass=1.0, heat_capacity=1.0,
        damping_mass=0.0, damping_stiffness=0.0,
        initial_displacement=0.0, initial_velocity=0.0,
        initial_temperature=0.0, load_case=1, ts_type=:beuler,
        ksp_opts=..., monitor=nothing)

Solve coupled linear transient thermoelasticity on a
`PETScDMDAThermoElasticProblem` with PETSc TS. State layout is
`[u; v; T]` per node. The mechanical equation includes inertia, optional
Rayleigh damping, and thermal expansion coupling; the thermal equation includes
heat capacity and conductivity. Fixed displacement components impose `u=v=0`;
fixed temperature rows use prescribed static values. Returns local owned
`state`, `displacement`, `velocity`, and `temperature`.
"""
function petsc_dmda_transient_thermoelasticity(
    prob::PETScDMDAThermoElasticProblem{T,D};
    final_time::Real,
    dt::Real,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    density_mass::Real=1.0,
    heat_capacity::Real=1.0,
    damping_mass::Real=0.0,
    damping_stiffness::Real=0.0,
    initial_displacement::Real=0.0,
    initial_velocity::Real=0.0,
    initial_temperature::Real=0.0,
    load_case::Int=1,
    ts_type::Symbol=:beuler,
    ksp_opts=nothing,
    monitor=nothing,
) where {T,D}
    prob.active || throw(ArgumentError("PETScDMDAThermoElasticProblem has been destroyed."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density has length $(length(density)); expected $(length(prob.density))."
        ),
    )
    ts_type in (:beuler, :cn) ||
        throw(ArgumentError("ts_type must be :beuler or :cn, got $(repr(ts_type))."))
    tf = convert(T, final_time)
    dtt = convert(T, dt)
    (isfinite(tf) && tf > zero(T)) ||
        throw(ArgumentError("final_time must be positive and finite."))
    (isfinite(dtt) && dtt > zero(T)) ||
        throw(ArgumentError("dt must be positive and finite."))
    all(
        v -> isfinite(v) && v >= zero(v),
        (density_mass, heat_capacity, damping_mass, damping_stiffness),
    ) || throw(
        ArgumentError(
            "density_mass, heat_capacity, and damping coefficients must be finite nonnegative.",
        ),
    )
    nsteps = round(Int, tf / dtt)
    nsteps >= 1 || throw(ArgumentError("final_time/dt must be at least one step."))
    abs(T(nsteps) * dtt - tf) <= T(1.0e-10) * max(one(T), abs(tf)) ||
        throw(ArgumentError("final_time must be an integer multiple of dt."))
    lc = clamp(load_case, 1, max(length(prob.load_cases), length(prob.heat_loads)))
    state_ndof = 2D + 1
    pc = prob.petsclib
    da_state = PETSc.DMDA(
        pc,
        prob.comm,
        ntuple(_ -> PETSc.DM_BOUNDARY_NONE, Val(D)),
        prob.nodes,
        state_ndof;
        stencil_width=1,
        stencil_type=:box,
    )
    cell_M, cell_A, bref = _dmda_thermo_state_cell_matrices(
        prob;
        density,
        penalty,
        xmin,
        density_mass,
        heat_capacity,
        damping_mass,
        damping_stiffness,
    )
    cell_stencils, _, fixed_stencils = _dmda_thermo_state_layout(prob, da_state, state_ndof)
    M_state = PETSc.PetscMat(da_state)
    A_state = PETSc.PetscMat(da_state)
    J = PETSc.PetscMat(da_state)
    load = nothing
    y = nothing
    ts = nothing
    work = nothing
    try
        _dmda_thermo_state_assemble!(
            M_state, cell_M, cell_stencils, fixed_stencils; add_fixed_diagonal=false
        )
        _dmda_thermo_state_assemble!(
            A_state, cell_A, cell_stencils, fixed_stencils; add_fixed_diagonal=true
        )
        load = _dmda_thermo_state_load(
            prob, da_state, state_ndof; density, penalty, xmin, load_case=lc, bref
        )
        y = PETSc.global_vec(da_state)
        _dmda_thermo_state_initialize!(
            y,
            prob,
            da_state,
            state_ndof;
            initial_displacement,
            initial_velocity,
            initial_temperature,
        )
        work = similar(y)
        ts = PETSc.TS(pc, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, nsteps)
        PETSc.set_exact_final_time!(ts, PETSc.LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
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
            axpy!(-one(T), load, F)
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do Amat, _P, _ts, _t, _yv, _ydot, shift
            _dmda_thermo_state_jacobian!(
                prob,
                Amat,
                cell_A,
                cell_M,
                cell_stencils,
                fixed_stencils,
                convert(T, shift);
                density,
                penalty,
                xmin,
            )
            return 0
        end
        PETSc.solve!(y, ts)
        fields = _dmda_thermo_state_solution(prob, da_state, state_ndof, y)
        return (;
            solution=fields.state,
            state=fields.state,
            displacement=fields.displacement,
            velocity=fields.velocity,
            temperature=fields.temperature,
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
        load === nothing || PETSc.destroy!(load)
        PETSc.destroy!(J)
        PETSc.destroy!(A_state)
        PETSc.destroy!(M_state)
        PETSc.destroy!(da_state)
    end
end

mutable struct _PETScThermoTransientAdjointState{T}
    pc::Any
    prob::Any
    da_state::Any
    state_ndof::Int
    y_local::Any
    ydot_local::Any
    lambda_local::Any
    out_local::Any
    y_scratch::Any
    cell_M::Vector{Matrix{T}}
    cell_A::Vector{Matrix{T}}
    dpx::Vector{T}
    bref::Vector{T}
    error::Any
end

function _petsc_thermo_tsadj_terms!(
    state::_PETScThermoTransientAdjointState{T}, e::Int, out::Vector{T}
) where {T}
    prob = state.prob
    D = length(prob.nels)
    corners = _corner_offsets(Val(D))
    state_ndof = state.state_ndof
    nloc = length(corners) * state_ndof
    cell = prob.owned_cells[e]
    ye = Vector{T}(undef, nloc)
    yde = Vector{T}(undef, nloc)
    PETSc.with_local_array!(state.y_local; read=true, write=false) do yarr
        yg = PETSc.reshape_local_array(yarr, state.da_state, state_ndof)
        PETSc.with_local_array!(state.ydot_local; read=true, write=false) do darr
            dg = PETSc.reshape_local_array(darr, state.da_state, state_ndof)
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell[d] + off[d], Val(D))
                for comp in 1:state_ndof
                    idx = (a - 1) * state_ndof + comp
                    ye[idx] = yg[comp, node...]
                    yde[idx] = dg[comp, node...]
                end
            end
        end
    end
    Mv = state.cell_M[e] * yde
    Av = state.cell_A[e] * ye
    for i in eachindex(out)
        out[i] = Mv[i] + Av[i]
    end
    # Density derivative of the Tref reference-temperature load: -load has
    # +px*Tref*bref on free mechanical-velocity rows.
    for (a, off) in enumerate(corners)
        node = ntuple(d -> cell[d] + off[d], Val(D))
        for comp in 1:D
            prob.fixed_u_pred(node, comp) && continue
            idx = (a - 1) * state_ndof + D + comp
            out[idx] += prob.Tref * state.bref[(a - 1) * D + comp]
        end
    end
    return out
end

function _petsc_thermo_tsadj_mult!(
    state::_PETScThermoTransientAdjointState{T}, y, xparam
) where {T}
    prob = state.prob
    D = length(prob.nels)
    corners = _corner_offsets(Val(D))
    nlocal_cells = length(prob.owned_cells)
    xp = Vector{T}(undef, nlocal_cells)
    PETSc.with_local_array!(xparam; read=true, write=false) do arr
        return copyto!(xp, arr)
    end
    PETSc.with_local_array!(state.out_local; read=false, write=true) do barr
        return fill!(barr, zero(T))
    end
    fvec = zeros(T, length(corners) * state.state_ndof)
    PETSc.with_local_array!(state.out_local; read=false, write=true) do barr
        outg = PETSc.reshape_local_array(barr, state.da_state, state.state_ndof)
        for (e, cell) in enumerate(prob.owned_cells)
            factor = xp[e] * state.dpx[e]
            iszero(factor) && continue
            _petsc_thermo_tsadj_terms!(state, e, fvec)
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell[d] + off[d], Val(D))
                for comp in 1:state.state_ndof
                    idx = (a - 1) * state.state_ndof + comp
                    outg[comp, node...] += factor * fvec[idx]
                end
            end
        end
    end
    PETSc.fill!(state.y_scratch, zero(T))
    PETSc.local_to_global!(
        state.y_scratch, state.da_state, state.out_local; mode=PETSc.ADD_VALUES
    )
    PETSc.assemble!(state.y_scratch)
    copyto!(y, state.y_scratch)
    return nothing
end

function _petsc_thermo_tsadj_mult_transpose!(
    state::_PETScThermoTransientAdjointState{T}, yparam, xstate
) where {T}
    prob = state.prob
    D = length(prob.nels)
    corners = _corner_offsets(Val(D))
    nlocal_cells = length(prob.owned_cells)
    PETSc.global_to_local!(state.lambda_local, state.da_state, xstate)
    result = zeros(T, nlocal_cells)
    fvec = zeros(T, length(corners) * state.state_ndof)
    le = zeros(T, length(corners) * state.state_ndof)
    PETSc.with_local_array!(state.lambda_local; read=true, write=false) do larr
        lg = PETSc.reshape_local_array(larr, state.da_state, state.state_ndof)
        for (e, cell) in enumerate(prob.owned_cells)
            _petsc_thermo_tsadj_terms!(state, e, fvec)
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell[d] + off[d], Val(D))
                for comp in 1:state.state_ndof
                    le[(a - 1) * state.state_ndof + comp] = lg[comp, node...]
                end
            end
            result[e] = dot(le, fvec) * state.dpx[e]
        end
    end
    PETSc.with_local_array!(yparam; read=false, write=true) do arr
        return copyto!(arr, result)
    end
    return nothing
end

function _petsc_thermo_ijacobianp_callback(
    ::Ptr{Cvoid},
    ::Cdouble,
    y_ptr::Ptr{Cvoid},
    ydot_ptr::Ptr{Cvoid},
    ::Cdouble,
    ::Ptr{Cvoid},
    ctx_ptr::Ptr{Cvoid},
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScThermoTransientAdjointState
    try
        yvec = PETSc.LibPETSc.PetscVec(state.pc, y_ptr; own=false)
        ydotvec = PETSc.LibPETSc.PetscVec(state.pc, ydot_ptr; own=false)
        PETSc.global_to_local!(state.y_local, state.da_state, yvec)
        PETSc.global_to_local!(state.ydot_local, state.da_state, ydotvec)
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

function _dmda_state_initialize_values!(
    vec, prob::PETScDMDAThermoElasticProblem{T,D}, da_state, state_ndof::Int, values
) where {T,D}
    owned = _dmda_owned_nodes_thermo(prob)
    expected = state_ndof * length(owned)
    length(values) == expected || throw(
        DimensionMismatch(
            "local state vector has length $(length(values)); expected $expected."
        ),
    )
    lvec = PETSc.local_vec(da_state)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do arr
            fill!(arr, zero(T))
            ag = PETSc.reshape_local_array(arr, da_state, state_ndof)
            pos = 0
            for node in owned, comp in 1:state_ndof
                pos += 1
                ag[comp, node...] = convert(T, values[pos])
            end
        end
        PETSc.local_to_global!(vec, da_state, lvec; mode=PETSc.INSERT_VALUES)
        PETSc.assemble!(vec)
    finally
        PETSc.destroy!(lvec)
    end
    return vec
end

"""
    petsc_dmda_transient_thermoelasticity_adjoint(prob; final_time, dt,
        terminal_gradient, density=prob.density, penalty=3.0, xmin=1e-3,
        density_mass=1.0, heat_capacity=1.0, damping_mass=0.0,
        damping_stiffness=0.0, initial_displacement=0.0,
        initial_velocity=0.0, initial_temperature=0.0, load_case=1,
        ts_type=:beuler, ksp_opts=nothing)

Compute the discrete PETSc `TSAdjoint` sensitivity of a terminal state
functional ``J = q^T y_N`` for the coupled transient thermoelastic system.
`terminal_gradient` is a local state vector (`[u; v; T]` per owned node) or a
function of the final local state vector. Returns `solution`, `objective`,
`gradient` (local owned-cell density sensitivities), `initial_gradient`, `steps`,
and `times`.
"""
function petsc_dmda_transient_thermoelasticity_adjoint(
    prob::PETScDMDAThermoElasticProblem{T,D};
    final_time::Real,
    dt::Real,
    terminal_gradient,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    density_mass::Real=1.0,
    heat_capacity::Real=1.0,
    damping_mass::Real=0.0,
    damping_stiffness::Real=0.0,
    initial_displacement::Real=0.0,
    initial_velocity::Real=0.0,
    initial_temperature::Real=0.0,
    load_case::Int=1,
    ts_type::Symbol=:beuler,
    ksp_opts=nothing,
) where {T,D}
    prob.active || throw(ArgumentError("PETScDMDAThermoElasticProblem has been destroyed."))
    ts_type in (:beuler, :cn) ||
        throw(ArgumentError("ts_type must be :beuler or :cn, got $(repr(ts_type))."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density has length $(length(density)); expected $(length(prob.density))."
        ),
    )
    tf = convert(T, final_time)
    dtt = convert(T, dt)
    (isfinite(tf) && tf > zero(T)) ||
        throw(ArgumentError("final_time must be positive and finite."))
    (isfinite(dtt) && dtt > zero(T)) ||
        throw(ArgumentError("dt must be positive and finite."))
    nsteps = round(Int, tf / dtt)
    nsteps >= 1 || throw(ArgumentError("final_time/dt must be at least one step."))
    abs(T(nsteps) * dtt - tf) <= T(1.0e-10) * max(one(T), abs(tf)) ||
        throw(ArgumentError("final_time must be an integer multiple of dt."))
    lc = clamp(load_case, 1, max(length(prob.load_cases), length(prob.heat_loads)))
    state_ndof = 2D + 1
    p = convert(T, penalty)
    xm = convert(T, xmin)
    dpx = Vector{T}(undef, length(density))
    for k in eachindex(dpx)
        rho = max(convert(T, density[k]), xm)
        dpx[k] = p * (one(T) - xm) * rho^(p - one(T))
    end
    cell_M, cell_A, _ = _dmda_thermo_state_cell_matrices(
        prob;
        density,
        penalty,
        xmin,
        density_mass,
        heat_capacity,
        damping_mass,
        damping_stiffness,
    )
    # Base cell matrices at unit stiffness factor, for parameter derivatives.
    ones_density = fill(one(T), length(prob.density))
    cell_M_base, cell_A_base, bref = _dmda_thermo_state_cell_matrices(
        prob;
        density=ones_density,
        penalty=one(T),
        xmin=zero(T),
        density_mass,
        heat_capacity,
        damping_mass,
        damping_stiffness,
    )
    cell_stencils, _, fixed_stencils = _dmda_thermo_state_layout(
        prob,
        PETSc.DMDA(
            prob.petsclib,
            prob.comm,
            ntuple(_ -> PETSc.DM_BOUNDARY_NONE, Val(D)),
            prob.nodes,
            state_ndof;
            stencil_width=1,
            stencil_type=:box,
        ),
        state_ndof,
    )
    # Build a clean da_state once; the layout stencils are independent of it.
    da_state = PETSc.DMDA(
        prob.petsclib,
        prob.comm,
        ntuple(_ -> PETSc.DM_BOUNDARY_NONE, Val(D)),
        prob.nodes,
        state_ndof;
        stencil_width=1,
        stencil_type=:box,
    )
    pc = prob.petsclib
    M_state = PETSc.PetscMat(da_state)
    A_state = PETSc.PetscMat(da_state)
    J = PETSc.PetscMat(da_state)
    load = nothing
    y = nothing
    y_local = nothing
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
    try
        _dmda_thermo_state_assemble!(
            M_state, cell_M, cell_stencils, fixed_stencils; add_fixed_diagonal=false
        )
        _dmda_thermo_state_assemble!(
            A_state, cell_A, cell_stencils, fixed_stencils; add_fixed_diagonal=true
        )
        load = _dmda_thermo_state_load(
            prob, da_state, state_ndof; density, penalty, xmin, load_case=lc, bref
        )
        y = PETSc.global_vec(da_state)
        _dmda_thermo_state_initialize!(
            y,
            prob,
            da_state,
            state_ndof;
            initial_displacement,
            initial_velocity,
            initial_temperature,
        )
        work = similar(y)
        ts = PETSc.TS(pc, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, nsteps)
        PETSc.set_exact_final_time!(ts, PETSc.LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
        PETSc.set_ifunction!(ts) do F, _ts, _t, yv, ydot
            mul!(work, M_state, ydot)
            mul!(F, A_state, yv)
            axpy!(one(T), work, F)
            axpy!(-one(T), load, F)
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do Amat, _P, _ts, _t, _yv, _ydot, shift
            _dmda_thermo_state_jacobian!(
                prob,
                Amat,
                cell_A,
                cell_M,
                cell_stencils,
                fixed_stencils,
                convert(T, shift);
                density,
                penalty,
                xmin,
            )
            return 0
        end
        PETSc.LibPETSc.TSSetSaveTrajectory(pc, ts)
        PETSc.solve!(y, ts)
        fields = _dmda_thermo_state_solution(prob, da_state, state_ndof, y)
        solution = fields.state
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
                    "terminal_gradient must be a local state vector or a function of the solution, got $(typeof(terminal_gradient)).",
                ),
            )
        end
        length(qlocal) == nlocal || throw(
            DimensionMismatch(
                "terminal_gradient has length $(length(qlocal)); expected $nlocal local state entries.",
            ),
        )
        objective = MPI.Allreduce(dot(qlocal, solution), +, prob.comm)
        lambda = PETSc.global_vec(da_state)
        _dmda_state_initialize_values!(lambda, prob, da_state, state_ndof, qlocal)
        nlocal_cells = length(prob.owned_cells)
        mu = PETSc.PetscVec(pc, prob.comm, prod(prob.nels); local_size=nlocal_cells)
        PETSc.with_local_array!(mu; read=false, write=true) do arr
            return fill!(arr, zero(T))
        end
        y_local = PETSc.local_vec(da_state)
        udot_local = PETSc.local_vec(da_state)
        lambda_local = PETSc.local_vec(da_state)
        out_local = PETSc.local_vec(da_state)
        y_scratch = PETSc.global_vec(da_state)
        state = _PETScThermoTransientAdjointState{T}(
            pc,
            prob,
            da_state,
            state_ndof,
            y_local,
            udot_local,
            lambda_local,
            out_local,
            y_scratch,
            cell_M_base,
            cell_A_base,
            dpx,
            bref,
            nothing,
        )
        local_state_size = state_ndof * length(_dmda_owned_nodes_thermo(prob))
        pmat = PETSc.MatShell(
            (yv, xp) -> _petsc_thermo_tsadj_mult!(state, yv, xp),
            pc,
            prob.comm,
            local_state_size,
            nlocal_cells;
            global_rows=prod(prob.nodes) * state_ndof,
            global_cols=prod(prob.nels),
            mult_transpose=(yv, xp) -> _petsc_thermo_tsadj_mult_transpose!(state, yv, xp),
        )
        cb = @cfunction(
            _petsc_thermo_ijacobianp_callback,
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
        PETSc.global_to_local!(lambda_local, da_state, lambda)
        init_fields = _dmda_thermo_state_solution(prob, da_state, state_ndof, lambda)
        return (;
            solution,
            objective=Float64(objective),
            gradient,
            initial_gradient=init_fields.state,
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
        udot_local === nothing || PETSc.destroy!(udot_local)
        y_local === nothing || PETSc.destroy!(y_local)
        ts === nothing || PETSc.destroy!(ts)
        J === nothing || PETSc.destroy!(J)
        M_state === nothing || PETSc.destroy!(M_state)
        A_state === nothing || PETSc.destroy!(A_state)
        load === nothing || PETSc.destroy!(load)
        work === nothing || PETSc.destroy!(work)
        y === nothing || PETSc.destroy!(y)
        PETSc.destroy!(da_state)
    end
end
