mutable struct _PETScHeatTSAdjointState{T}
    pc::Any
    prob::Any
    comm::Any
    u_local::Any
    udot_local::Any
    lambda_local::Any
    out_local::Any
    y_scratch::Any
    Me0::Matrix{T}
    dpx_drho::Vector{T}
    Ke_masked::Vector{Matrix{T}}
    Me_masked::Vector{Matrix{T}}
    prescribed_function::Any
    prescribed_derivative::Any
    capacity::T
    bc_delta::T
    current_t::T
    error::Any
end

function _petsc_tsadj_fixed_value(
    state::_PETScHeatTSAdjointState{T}, node, comp, t::T
) where {T}
    prob = state.prob
    if state.prescribed_function === nothing
        return convert(T, get(prob.fixed_values, (node, comp), zero(T)))
    end
    value = state.prescribed_function(node, comp, t)
    value isa Real || throw(
        ArgumentError("prescribed_function must return a Real, got $(typeof(value)).")
    )
    out = convert(T, value)
    isfinite(out) ||
        throw(ArgumentError("prescribed_function returned a non-finite value."))
    return out
end

function _petsc_tsadj_fixed_rate(
    state::_PETScHeatTSAdjointState{T}, node, comp, t::T
) where {T}
    state.prescribed_function === nothing && return zero(T)
    if state.prescribed_derivative !== nothing
        value = state.prescribed_derivative(node, comp, t)
        value isa Real || throw(
            ArgumentError(
                "prescribed_derivative must return a Real, got $(typeof(value))."
            ),
        )
        return convert(T, value)
    end
    δ = state.bc_delta
    return (
        _petsc_tsadj_fixed_value(state, node, comp, t + δ) -
        _petsc_tsadj_fixed_value(state, node, comp, t - δ)
    ) / (T(2) * δ)
end

function _petsc_heat_tsadjoint_param_terms!(
    state::_PETScHeatTSAdjointState{T}, cell::Int, out::Vector{T}
) where {T}
    prob = state.prob
    D = length(prob.nels)
    corners = _corner_offsets(Val(D))
    ndof = prob.dofs_per_node
    nloc = length(corners) * ndof
    fill!(out, zero(T))
    PETSc.with_local_array!(state.u_local; read=true, write=false) do uarr
        ug = PETSc.reshape_local_array(uarr, prob.dm, ndof)
        PETSc.with_local_array!(state.udot_local; read=true, write=false) do darr
            dg = PETSc.reshape_local_array(darr, prob.dm, ndof)
            cell_index = prob.owned_cells[cell]
            ue = Vector{T}(undef, nloc)
            de = Vector{T}(undef, nloc)
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell_index[d] + off[d], Val(D))
                for comp in 1:ndof
                    idx = (a - 1) * ndof + comp
                    ue[idx] = ug[comp, node...]
                    de[idx] = dg[comp, node...]
                end
            end
            Kv = state.Ke_masked[cell] * ue
            Mv = state.Me_masked[cell] * de
            for i in eachindex(out)
                out[i] = Kv[i] + Mv[i]
            end
            mask = prob.cell_masks[cell]
            if any(mask)
                t = state.current_t
                for (a, off) in enumerate(corners), comp in 1:ndof
                    jidx = (a - 1) * ndof + comp
                    mask[jidx] || continue
                    node = ntuple(d -> cell_index[d] + off[d], Val(D))
                    g = _petsc_tsadj_fixed_value(state, node, comp, t)
                    gd = _petsc_tsadj_fixed_rate(state, node, comp, t)
                    (iszero(g) && iszero(gd)) && continue
                    for (b, off2) in enumerate(corners), comp2 in 1:ndof
                        iidx = (b - 1) * ndof + comp2
                        mask[iidx] && continue
                        out[iidx] +=
                            prob.Ke0[iidx, jidx] * g +
                            state.capacity * state.Me0[iidx, jidx] * gd
                    end
                end
            end
        end
    end
    return out
end

function _petsc_heat_tsadjoint_mult!(
    state::_PETScHeatTSAdjointState{T}, y, xparam
) where {T}
    prob = state.prob
    nlocal_cells = length(prob.owned_cells)
    xp = Vector{T}(undef, nlocal_cells)
    PETSc.with_local_array!(xparam; read=true, write=false) do arr
        return copyto!(xp, arr)
    end
    PETSc.with_local_array!(state.out_local; read=false, write=true) do barr
        return fill!(barr, zero(T))
    end
    corners = _corner_offsets(Val(length(prob.nels)))
    ndof = prob.dofs_per_node
    fvec = zeros(T, length(corners) * ndof)
    PETSc.with_local_array!(state.out_local; read=false, write=true) do barr
        outg = PETSc.reshape_local_array(barr, prob.dm, ndof)
        for (e, cell_index) in enumerate(prob.owned_cells)
            iszero(xp[e]) && continue
            _petsc_heat_tsadjoint_param_terms!(state, e, fvec)
            factor = xp[e] * state.dpx_drho[e]
            iszero(factor) && continue
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell_index[d] + off[d], Val(length(prob.nels)))
                for comp in 1:ndof
                    idx = (a - 1) * ndof + comp
                    outg[comp, node...] += factor * fvec[idx]
                end
            end
        end
    end
    PETSc.fill!(state.y_scratch, zero(T))
    PETSc.local_to_global!(state.y_scratch, prob.dm, state.out_local; mode=PETSc.ADD_VALUES)
    PETSc.assemble!(state.y_scratch)
    copyto!(y, state.y_scratch)
    return nothing
end

function _petsc_heat_tsadjoint_mult_transpose!(
    state::_PETScHeatTSAdjointState{T}, yparam, xstate
) where {T}
    prob = state.prob
    nlocal_cells = length(prob.owned_cells)
    PETSc.global_to_local!(state.lambda_local, prob.dm, xstate)
    corners = _corner_offsets(Val(length(prob.nels)))
    ndof = prob.dofs_per_node
    nloc = length(corners) * ndof
    result = zeros(T, nlocal_cells)
    fvec = zeros(T, nloc)
    le = zeros(T, nloc)
    PETSc.with_local_array!(state.lambda_local; read=true, write=false) do larr
        lg = PETSc.reshape_local_array(larr, prob.dm, ndof)
        for (e, cell_index) in enumerate(prob.owned_cells)
            _petsc_heat_tsadjoint_param_terms!(state, e, fvec)
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell_index[d] + off[d], Val(length(prob.nels)))
                for comp in 1:ndof
                    le[(a - 1) * ndof + comp] = lg[comp, node...]
                end
            end
            result[e] = dot(le, fvec) * state.dpx_drho[e]
        end
    end
    PETSc.with_local_array!(yparam; read=false, write=true) do arr
        return copyto!(arr, result)
    end
    return nothing
end

function _petsc_heat_ijacobianp_callback(
    ::Ptr{Cvoid},
    time::Cdouble,
    u_ptr::Ptr{Cvoid},
    udot_ptr::Ptr{Cvoid},
    ::Cdouble,
    ::Ptr{Cvoid},
    ctx_ptr::Ptr{Cvoid},
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScHeatTSAdjointState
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
    petsc_dmda_transient_heat_adjoint_ts(prob; final_time, dt,
        terminal_gradient, ts_type=:beuler, capacity=1.0,
        initial_temperature=0.0, load_case=1, density=prob.density,
        penalty=1.0, xmin=1e-3, ksp_opts=...)

Compute the same terminal linear-functional sensitivity as
`petsc_dmda_transient_heat_adjoint` using PETSc's native `TSAdjoint` interface
and the backward-Euler or Crank-Nicolson theta time integrator. Static and
time-dependent Dirichlet values are supported via the same `prescribed_function`
and `prescribed_derivative` callbacks as the manual adjoint.
"""
function petsc_dmda_transient_heat_adjoint_ts(
    prob::PETScDMDAProblem{T,D,P};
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
) where {T,D,P}
    prob.active ||
        throw(ArgumentError("PETScDMDAProblem has been destroyed; rebuild it first."))
    P === HeatTransfer || throw(
        ArgumentError(
            "petsc_dmda_transient_heat_adjoint_ts requires a PETScDMDAHeatProblem, got physics $P.",
        ),
    )
    ts_type in (:beuler, :cn) || throw(
        ArgumentError(
            "petsc_dmda_transient_heat_adjoint_ts supports ts_type=:beuler or :cn, got $(repr(ts_type)).",
        ),
    )
    if prescribed_function !== nothing
        prescribed_function isa Function ||
            throw(ArgumentError("prescribed_function must be a function or nothing."))
    end
    if prescribed_derivative !== nothing
        prescribed_function === nothing &&
            throw(ArgumentError("prescribed_derivative requires prescribed_function."))
        prescribed_derivative isa Function ||
            throw(ArgumentError("prescribed_derivative must be a function or nothing."))
    end
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    1 <= load_case <= length(prob.load_cases) || throw(
        ArgumentError("load_case $load_case is outside 1:$(length(prob.load_cases)).")
    )
    tf = convert(T, final_time)
    dtt = convert(T, dt)
    cap = convert(T, capacity)
    initial_t = convert(T, initial_temperature)
    xm = convert(T, xmin)
    p = convert(T, penalty)
    (isfinite(tf) && tf > zero(T)) ||
        throw(ArgumentError("final_time must be positive and finite, got $final_time."))
    (isfinite(dtt) && dtt > zero(T)) ||
        throw(ArgumentError("dt must be positive and finite, got $dt."))
    (isfinite(cap) && cap > zero(T)) ||
        throw(ArgumentError("capacity must be positive and finite, got $capacity."))
    isfinite(initial_t) || throw(
        ArgumentError("initial_temperature must be finite, got $initial_temperature.")
    )
    nsteps = round(Int, tf / dtt)
    nsteps >= 1 || throw(ArgumentError("final_time/dt must be at least one step."))
    abs(T(nsteps) * dtt - tf) <= T(1.0e-10) * max(one(T), abs(tf)) || throw(
        ArgumentError(
            "final_time must be an integer multiple of dt; got final_time=$final_time and dt=$dt.",
        ),
    )
    density_v = Vector{T}(density)
    _, dpx_drho = _dmda_nonlinear_terms(prob, density_v, penalty, xmin)
    Me0 = _q1_heat_mass(T, Val(D), prob.sizes)
    corners = _corner_offsets(Val(D))
    ndof = prob.dofs_per_node
    nlocal_cells = length(prob.owned_cells)
    Me_masked = Vector{Matrix{T}}(undef, nlocal_cells)
    Ke_masked = Vector{Matrix{T}}(undef, nlocal_cells)
    for e in 1:nlocal_cells
        mask = prob.cell_masks[e]
        Ke = copy(prob.Ke0)
        Me = copy(Me0)
        if any(mask)
            for i in eachindex(mask), j in eachindex(mask)
                if mask[i] || mask[j]
                    Ke[i, j] = zero(T)
                    Me[i, j] = zero(T)
                end
            end
        end
        Ke_masked[e] = Ke
        Me_masked[e] = Me
    end
    own = PETSc.corners(prob.dm)
    key_entries = sort!(collect(prob.fixed_values); by=first)
    fixed_entries = [
        (node, comp) for ((node, comp), _) in key_entries if _dmda_owned_node(own, node)
    ]
    fixed_set = Set(fixed_entries)
    for node in _dmda_owned_nodes(prob), comp in 1:ndof
        if prob.fixed_pred(node, comp) && !((node, comp) in fixed_set)
            push!(fixed_entries, (node, comp))
            push!(fixed_set, (node, comp))
        end
    end
    tb0 = zero(T)
    bc_δ = sqrt(eps(T)) * max(one(T), abs(tf))
    function fixed_value_at(node, comp, t)
        if prescribed_function === nothing
            return convert(T, get(prob.fixed_values, (node, comp), zero(T)))
        end
        value = prescribed_function(node, comp, t)
        value isa Real || throw(
            ArgumentError("prescribed_function must return a Real, got $(typeof(value))."),
        )
        v = convert(T, value)
        isfinite(v) ||
            throw(ArgumentError("prescribed_function returned a non-finite value."))
        return v
    end
    function fixed_rate_at(node, comp, t)
        if prescribed_derivative !== nothing
            value = prescribed_derivative(node, comp, t)
            value isa Real || throw(
                ArgumentError(
                    "prescribed_derivative must return a Real, got $(typeof(value))."
                ),
            )
            return convert(T, value)
        end
        prescribed_function === nothing && return zero(T)
        return (
            fixed_value_at(node, comp, t + bc_δ) - fixed_value_at(node, comp, t - bc_δ)
        ) / (T(2) * bc_δ)
    end
    fixed_terms, free_terms = if prescribed_function === nothing
        (nothing, nothing)
    else
        _dmda_transient_cell_terms(prob, prob.fixed_pred)
    end
    pc = prob.petsclib
    comm = prob.comm
    bc_corr = nothing
    bc_xl = nothing
    u = nothing
    load = nothing
    K = nothing
    M = nothing
    J = nothing
    ts = nothing
    work = nothing
    lambda = nothing
    mu = nothing
    u_local = nothing
    udot_local = nothing
    lambda_local = nothing
    out_local = nothing
    y_scratch = nothing
    pmat = nothing
    state = nothing
    try
        load = _dmda_build_rhs(prob, load_case; density=density_v, penalty, xmin)
        u = PETSc.global_vec(prob.dm)
        _dmda_initialize_transient_field!(u, load, prob, fixed_entries, initial_t)
        if prescribed_function !== nothing
            _dmda_set_owned_fixed_values!(u, prob, fixed_entries, fixed_value_at, tb0)
        end
        K = PETSc.PetscMat(prob.dm)
        M = PETSc.PetscMat(prob.dm)
        J = PETSc.PetscMat(prob.dm)
        _dmda_assemble_matrix!(prob, K; density=density_v, penalty, xmin)
        _dmda_assemble_mass!(prob, M, Me0; density=density_v, penalty, xmin, capacity)
        work = similar(u)
        u_local = PETSc.local_vec(prob.dm)
        if prescribed_function !== nothing
            bc_corr = PETSc.local_vec(prob.dm)
            bc_xl = PETSc.local_vec(prob.dm)
        end
        ts = PETSc.TS(pc, comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, nsteps)
        PETSc.set_exact_final_time!(ts, PETSc.LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
        PETSc.set_ifunction!(ts) do F, _ts, t, x, xdot
            mul!(work, M, xdot)
            mul!(F, K, x)
            axpy!(one(T), work, F)
            axpy!(-one(T), load, F)
            if prescribed_function !== nothing
                tT = convert(T, t)
                PETSc.with_local_array!(bc_corr; read=false, write=true) do carr
                    fill!(carr, zero(T))
                    cg = PETSc.reshape_local_array(carr, prob.dm, ndof)
                    for (e, cell) in enumerate(prob.owned_cells)
                        flist = fixed_terms[e]
                        isempty(flist) && continue
                        frlist = free_terms[e]
                        isempty(frlist) && continue
                        rho = density_v[e]
                        px = xm + (one(T) - xm) * rho^p
                        for (idx, node, comp) in flist
                            gval = fixed_value_at(node, comp, tT)
                            static_val = convert(
                                T, get(prob.fixed_values, (node, comp), zero(T))
                            )
                            dg = gval - static_val
                            gd = fixed_rate_at(node, comp, tT)
                            for (idx2, node2, comp2) in frlist
                                coeff = prob.Ke0[idx2, idx] * dg + cap * Me0[idx2, idx] * gd
                                cg[comp2, node2...] += px * coeff
                            end
                        end
                    end
                    for (node, comp) in fixed_entries
                        gval = fixed_value_at(node, comp, tT)
                        static_val = convert(
                            T, get(prob.fixed_values, (node, comp), zero(T))
                        )
                        cg[comp, node...] += static_val - gval
                    end
                end
                PETSc.local_to_global!(F, prob.dm, bc_corr; mode=PETSc.ADD_VALUES)
            end
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do A, _P, _ts, _t, _x, _xdot, shift
            shift_t = convert(T, shift)
            _dmda_assemble_transient_jacobian!(
                prob, A, Me0, shift_t; density=density_v, penalty, xmin, capacity
            )
            if prescribed_function !== nothing
                for (e, cell) in enumerate(prob.owned_cells)
                    flist = fixed_terms[e]
                    isempty(flist) && continue
                    frlist = free_terms[e]
                    isempty(frlist) && continue
                    rho = density_v[e]
                    px = xm + (one(T) - xm) * rho^p
                    stencils = prob.cell_stencils[e]
                    for (idx_f, _, _) in flist, (idx_r, _, _) in frlist
                        coeff =
                            px *
                            (prob.Ke0[idx_r, idx_f] + shift_t * cap * Me0[idx_r, idx_f])
                        iszero(coeff) && continue
                        PETSc.set_values!(
                            A,
                            [stencils[idx_r]],
                            [stencils[idx_f]],
                            fill(coeff, 1, 1);
                            mode=PETSc.ADD_VALUES,
                        )
                    end
                end
                PETSc.assemble!(A)
            end
            return 0
        end
        PETSc.LibPETSc.TSSetSaveTrajectory(pc, ts)
        PETSc.solve!(u, ts)
        solution = _dmda_local_solution(prob, u, u_local)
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
        all(isfinite, qlocal) ||
            throw(ArgumentError("terminal_gradient must contain finite values."))
        objective = MPI.Allreduce(dot(qlocal, solution), +, comm)
        lambda = PETSc.global_vec(prob.dm)
        _dmda_initialize_transient_solution!(lambda, prob, qlocal)
        total_cells = prod(prob.nels)
        mu = PETSc.PetscVec(pc, comm, total_cells; local_size=nlocal_cells)
        PETSc.with_local_array!(mu; read=false, write=true) do arr
            return fill!(arr, zero(T))
        end
        udot_local = PETSc.local_vec(prob.dm)
        lambda_local = PETSc.local_vec(prob.dm)
        out_local = PETSc.local_vec(prob.dm)
        y_scratch = PETSc.global_vec(prob.dm)
        state = _PETScHeatTSAdjointState{T}(
            pc,
            prob,
            comm,
            u_local,
            udot_local,
            lambda_local,
            out_local,
            y_scratch,
            Me0,
            dpx_drho,
            Ke_masked,
            Me_masked,
            prescribed_function,
            prescribed_derivative,
            cap,
            bc_δ,
            zero(T),
            nothing,
        )
        local_state_size = ndof * length(_dmda_owned_nodes(prob))
        pmat = PETSc.MatShell(
            (y, x) -> _petsc_heat_tsadjoint_mult!(state, y, x),
            pc,
            comm,
            local_state_size,
            nlocal_cells;
            global_rows=prod(prob.nodes) * ndof,
            global_cols=total_cells,
            mult_transpose=(y, x) -> _petsc_heat_tsadjoint_mult_transpose!(state, y, x),
        )
        cb = @cfunction(
            _petsc_heat_ijacobianp_callback,
            Cint,
            (Ptr{Cvoid}, Cdouble, Ptr{Cvoid}, Ptr{Cvoid}, Cdouble, Ptr{Cvoid}, Ptr{Cvoid})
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
        initial_gradient = _dmda_local_solution(prob, lambda, lambda_local)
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
        bc_corr === nothing || PETSc.destroy!(bc_corr)
        bc_xl === nothing || PETSc.destroy!(bc_xl)
        pmat === nothing || PETSc.destroy!(pmat)
        y_scratch === nothing || PETSc.destroy!(y_scratch)
        out_local === nothing || PETSc.destroy!(out_local)
        lambda_local === nothing || PETSc.destroy!(lambda_local)
        udot_local === nothing || PETSc.destroy!(udot_local)
        u_local === nothing || PETSc.destroy!(u_local)
        mu === nothing || PETSc.destroy!(mu)
        lambda === nothing || PETSc.destroy!(lambda)
        ts === nothing || PETSc.destroy!(ts)
        J === nothing || PETSc.destroy!(J)
        M === nothing || PETSc.destroy!(M)
        K === nothing || PETSc.destroy!(K)
        load === nothing || PETSc.destroy!(load)
        work === nothing || PETSc.destroy!(work)
        u === nothing || PETSc.destroy!(u)
    end
end
