function _q1_heat_mass(::Type{T}, ::Val{D}, dims::NTuple{D,T}) where {T,D}
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    Me = zeros(T, nb, nb)
    gp = -one(T) / sqrt(T(3))
    signs = [corners[a][d] == 1 ? one(T) : -one(T) for a in 1:nb, d in 1:D]
    detJ = prod(dims) / T(2)^D
    for qbits in 0:(2 ^ D - 1)
        ξ = ntuple(d -> ((qbits >> (d - 1)) & 1) == 1 ? gp : -gp, Val(D))
        N = [prod((one(T) + signs[a, d] * ξ[d]) / T(2) for d in 1:D) for a in 1:nb]
        for a in 1:nb, b in 1:nb
            Me[a, b] += N[a] * N[b] * detJ
        end
    end
    return Me
end

function _dmda_assemble_mass!(
    prob::PETScDMDAProblem{T,D,P},
    M,
    Me0::Matrix{T};
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    capacity::Real=1.0,
) where {T,D,P}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cap = convert(T, capacity)
    PETSc.fill!(M, zero(T))
    for (e, stencils) in enumerate(prob.cell_stencils)
        rho = convert(T, density[e])
        px = xm + (one(T) - xm) * rho^p
        mask = prob.cell_masks[e]
        Me = (px * cap) .* Me0
        if any(mask)
            for i in eachindex(mask), j in eachindex(mask)
                if mask[i] || mask[j]
                    Me[i, j] = zero(T)
                end
            end
        end
        PETSc.set_values!(M, stencils, stencils, Me; mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(M)
    return M
end

function _dmda_assemble_transient_jacobian!(
    prob::PETScDMDAProblem{T,D,P},
    A,
    Me0::Matrix{T},
    shift::T;
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    capacity::Real=1.0,
) where {T,D,P}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cap = convert(T, capacity)
    PETSc.fill!(A, zero(T))
    for (e, stencils) in enumerate(prob.cell_stencils)
        rho = convert(T, density[e])
        px = xm + (one(T) - xm) * rho^p
        mask = prob.cell_masks[e]
        Ke = px .* (prob.Ke0 + shift * cap .* Me0)
        if any(mask)
            for i in eachindex(mask), j in eachindex(mask)
                if mask[i] || mask[j]
                    Ke[i, j] = zero(T)
                end
            end
        end
        PETSc.set_values!(A, stencils, stencils, Ke; mode=PETSc.ADD_VALUES)
    end
    for st in prob.fixed_stencils
        PETSc.set_values!(A, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(A)
    return A
end

function _dmda_initialize_transient_field!(
    u, load, prob::PETScDMDAProblem{T,D,P}, fixed_entries, initial_temperature::T
) where {T,D,P}
    ndof = prob.dofs_per_node
    PETSc.with_local_array!(u; read=false, write=true) do uarr
        fill!(uarr, initial_temperature)
        u_local = PETSc.reshape_local_array(uarr, prob.dm, ndof)
        PETSc.with_local_array!(load; read=true, write=false) do larr
            load_local = PETSc.reshape_local_array(larr, prob.dm, ndof)
            for (node, comp) in fixed_entries
                u_local[comp, node...] = load_local[comp, node...]
            end
        end
    end
    return u
end

"""
    PETScExt.petsc_dmda_transient_heat(prob; final_time, dt, capacity=1.0,
                                       initial_temperature=0.0, load_case=1,
                                       density=prob.density, penalty=1.0,
                                       xmin=1e-3, ts_type=:beuler)

Solve a transient heat-conduction problem on a structured `PETScDMDAProblem`
using PETSc's time-stepping package (`TS`) with implicit backward Euler
(`:beuler`, default) or Crank-Nicolson (`:cn`). Conductivity and consistent
heat capacity are scaled by the same SIMP interpolation
`xmin + (1 - xmin) ρ^p`; `capacity` is a constant volumetric heat-capacity
factor. Prescribed temperatures are held constant in time. `final_time` must be
an integer multiple of `dt`. Point loads come from `prob.load_cases[load_case]`.
Returns `solution` (local owned-node temperatures, compatible with
`save_mesh`), `final_time`, `dt`, `steps`, `snes_iterations`,
`ksp_iterations`, and `converged_reason`. This is a serial/DMDA proof of concept.
"""
function _dmda_initialize_transient_solution!(
    u, prob::PETScDMDAProblem{T,D,P}, initial_solution
) where {T,D,P}
    ndof = prob.dofs_per_node
    owned = _dmda_owned_nodes(prob)
    expected = ndof * length(owned)
    length(initial_solution) == expected || throw(
        DimensionMismatch(
            "initial_solution has length $(length(initial_solution)); expected $expected local nodal entries.",
        ),
    )
    all(isfinite, initial_solution) ||
        throw(ArgumentError("initial_solution must contain finite values."))
    lvec = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do uarr
            u_local = PETSc.reshape_local_array(uarr, prob.dm, ndof)
            pos = 0
            for node in owned, comp in 1:ndof
                pos += 1
                u_local[comp, node...] = convert(T, initial_solution[pos])
            end
        end
        PETSc.local_to_global!(u, prob.dm, lvec; mode=PETSc.INSERT_VALUES)
        PETSc.assemble!(u)
        return u
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmda_transient_cell_terms(prob::PETScDMDAProblem{T,D,P}, fixed_pred) where {T,D,P}
    corners = _corner_offsets(Val(D))
    ndof = prob.dofs_per_node
    fixed_terms = Vector{Vector{Tuple{Int,NTuple{D,Int},Int}}}(
        undef, length(prob.owned_cells)
    )
    free_terms = Vector{Vector{Tuple{Int,NTuple{D,Int},Int}}}(
        undef, length(prob.owned_cells)
    )
    for (e, cell) in enumerate(prob.owned_cells)
        fixed_list = Tuple{Int,NTuple{D,Int},Int}[]
        free_list = Tuple{Int,NTuple{D,Int},Int}[]
        for (a, off) in enumerate(corners)
            node = ntuple(d -> cell[d] + off[d], Val(D))
            for comp in 1:ndof
                idx = (a - 1) * ndof + comp
                if fixed_pred(node, comp)
                    push!(fixed_list, (idx, node, comp))
                else
                    push!(free_list, (idx, node, comp))
                end
            end
        end
        fixed_terms[e] = fixed_list
        free_terms[e] = free_list
    end
    return fixed_terms, free_terms
end

function _dmda_transient_bc_derivative(
    prescribed_function, prescribed_derivative, node, comp, t::T, δ::T
) where {T}
    if prescribed_derivative !== nothing
        val = prescribed_derivative(node, comp, t)
        val isa Real || throw(
            ArgumentError("prescribed_derivative must return a Real, got $(typeof(val))."),
        )
        return convert(T, val)
    end
    tp = t + δ
    tm = t - δ
    return (
        convert(T, prescribed_function(node, comp, tp)) -
        convert(T, prescribed_function(node, comp, tm))
    ) / (2 * δ)
end

"""
    PETScExt.petsc_dmda_transient_heat(prob; final_time, dt, capacity=1.0,
                                       initial_temperature=0.0, load_case=1,
                                       density=prob.density, penalty=1.0,
                                       xmin=1e-3, ts_type=:beuler,
                                       adapt_type=:none, rtol=nothing, atol=nothing,
                                       dt_min=nothing, dt_max=nothing, max_steps=nothing,
                                       start_time=0.0, initial_solution=nothing,
                                       monitor=nothing, prescribed_function=nothing,
                                       prescribed_derivative=nothing)

Solve a transient heat-conduction problem on a structured `PETScDMDAProblem`
using PETSc's time-stepping package (`TS`) with implicit backward Euler
(`:beuler`, default) or Crank-Nicolson (`:cn`). Conductivity and consistent
heat capacity are scaled by the same SIMP interpolation
`xmin + (1 - xmin) ρ^p`; `capacity` is a constant volumetric heat-capacity
factor. `dt` is the initial (or fixed) step size. Set `adapt_type=:basic` (or
another PETSc `TSAdapt` type) and optional `rtol`/`atol`/`dt_min`/`dt_max` for
adaptive time stepping; `max_steps` overrides the default step cap. `monitor`
is called as `monitor(step, time, local_solution)` before the first step and
after each accepted step and receives a copy of the local owned solution.

`prescribed_function(node, comp, t)` may be supplied to evaluate time-dependent
Dirichlet values on fixed nodes (with optional `prescribed_derivative(node,
comp, t)` used for the consistent mass term; a centered finite difference is
used when omitted). `initial_solution` accepts a local owned nodal vector (for
example from [`petsc_load_checkpoint`](@ref) or
[`petsc_load_trajectory`](@ref)) and `start_time` sets the initial time for
restart. Returns `solution` (local owned-node temperatures, compatible with
`save_mesh`), `final_time`, `dt`, `steps`, `rejected_steps`,
`snes_iterations`, `ksp_iterations`, and `converged_reason`.
"""
function petsc_dmda_transient_heat(
    prob::PETScDMDAProblem{T,D,P};
    final_time::Real,
    dt::Real,
    capacity::Real=1.0,
    initial_temperature::Real=0.0,
    load_case::Int=1,
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    ts_type::Symbol=:beuler,
    adapt_type::Symbol=:none,
    rtol::Union{Nothing,Real}=nothing,
    atol::Union{Nothing,Real}=nothing,
    dt_min::Union{Nothing,Real}=nothing,
    dt_max::Union{Nothing,Real}=nothing,
    max_steps::Union{Nothing,Integer}=nothing,
    start_time::Real=0.0,
    initial_solution=nothing,
    monitor=nothing,
    prescribed_function=nothing,
    prescribed_derivative=nothing,
    event_function=nothing,
    event_nevents::Integer=1,
    event_direction=0,
    event_terminate::Bool=false,
    event_postevent=nothing,
    event_tolerance::Union{Nothing,Real}=nothing,
) where {T,D,P}
    prob.active || throw(
        ArgumentError("PETScDMDAProblem has been destroyed; rebuild it before solving.")
    )
    P === HeatTransfer || throw(
        ArgumentError(
            "petsc_dmda_transient_heat requires a PETScDMDAHeatProblem, got physics $P."
        ),
    )
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    1 <= load_case <= length(prob.load_cases) || throw(
        ArgumentError("load_case $load_case is outside 1:$(length(prob.load_cases)).")
    )
    ts_type in (:beuler, :cn) || throw(
        ArgumentError(
            "petsc_dmda_transient_heat supports implicit ts_type=:beuler or :cn, got $(repr(ts_type)).",
        ),
    )
    tf = convert(T, final_time)
    t0 = convert(T, start_time)
    dtt = convert(T, dt)
    cap = convert(T, capacity)
    initial_t = convert(T, initial_temperature)
    xm = convert(T, xmin)
    p = convert(T, penalty)
    (isfinite(tf) && isfinite(t0) && tf > t0) || throw(
        ArgumentError(
            "final_time must be finite and greater than start_time; got final_time=$final_time, start_time=$start_time.",
        ),
    )
    (isfinite(dtt) && dtt > zero(T)) ||
        throw(ArgumentError("dt must be positive and finite, got $dt."))
    (isfinite(cap) && cap > zero(T)) ||
        throw(ArgumentError("capacity must be positive and finite, got $capacity."))
    isfinite(initial_t) || throw(
        ArgumentError("initial_temperature must be finite, got $initial_temperature.")
    )
    adapt_type in (:none, :basic, :cfl, :dsp, :bdf, :grow, :trim, :size) ||
        throw(ArgumentError("unsupported TS adapt_type $(repr(adapt_type))."))
    if adapt_type === :none
        nsteps = round(Int, (tf - t0) / dtt)
        nsteps >= 1 ||
            throw(ArgumentError("(final_time - start_time)/dt must be at least one step."))
        abs(T(nsteps) * dtt - (tf - t0)) <= T(1.0e-10) * max(one(T), abs(tf - t0)) || throw(
            ArgumentError(
                "final_time - start_time must be an integer multiple of dt; got final_time=$final_time, start_time=$start_time, dt=$dt.",
            ),
        )
        step_cap = max_steps === nothing ? nsteps : Int(max_steps)
    else
        nsteps = max(1, round(Int, (tf - t0) / dtt))
        step_cap = max_steps === nothing ? max(1000, 10 * nsteps) : Int(max_steps)
    end
    step_cap >= 1 || throw(ArgumentError("max_steps must be positive, got $max_steps."))
    for tol in (rtol, atol)
        tol === nothing && continue
        isfinite(tol) && tol >= 0 ||
            throw(ArgumentError("TS tolerances must be finite and nonnegative, got $tol."))
    end
    if dt_min !== nothing
        isfinite(dt_min) && dt_min >= 0 ||
            throw(ArgumentError("dt_min must be finite and nonnegative, got $dt_min."))
    end
    if dt_max !== nothing
        isfinite(dt_max) && dt_max > 0 ||
            throw(ArgumentError("dt_max must be finite and positive, got $dt_max."))
    end
    monitor === nothing ||
        monitor isa Function ||
        throw(
            ArgumentError("monitor must be a function or nothing, got $(typeof(monitor)).")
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
    own = PETSc.corners(prob.dm)
    key_entries = sort!(collect(prob.fixed_values); by=first)
    fixed_entries = [
        (node, comp) for ((node, comp), _) in key_entries if _dmda_owned_node(own, node)
    ]
    fixed_set = Set(fixed_entries)
    for node in _dmda_owned_nodes(prob), comp in 1:prob.dofs_per_node
        if prob.fixed_pred(node, comp) && !((node, comp) in fixed_set)
            push!(fixed_entries, (node, comp))
            push!(fixed_set, (node, comp))
        end
    end
    function fixed_value_at(node, comp, t)
        if prescribed_function === nothing
            return convert(T, get(prob.fixed_values, (node, comp), zero(T)))
        end
        value = prescribed_function(node, comp, t)
        value isa Real || throw(
            ArgumentError(
                "prescribed_function must return a Real for node $node component $comp, got $(typeof(value)).",
            ),
        )
        v = convert(T, value)
        isfinite(v) || throw(
            ArgumentError("prescribed_function returned a non-finite value at time $t.")
        )
        return v
    end
    fixed_terms, free_terms = if prescribed_function === nothing
        (nothing, nothing)
    else
        _dmda_transient_cell_terms(prob, prob.fixed_pred)
    end
    bc_δ = sqrt(eps(T)) * max(one(T), abs(tf - t0))
    Me0 = _q1_heat_mass(T, Val(D), prob.sizes)
    u = nothing
    load = nothing
    K = nothing
    M = nothing
    J = nothing
    work = nothing
    ts = nothing
    u_local = nothing
    bc_corr = nothing
    bc_xl = nothing
    try
        load = _dmda_build_rhs(prob, load_case; density, penalty, xmin)
        u = PETSc.global_vec(prob.dm)
        if initial_solution !== nothing
            _dmda_initialize_transient_solution!(u, prob, initial_solution)
            if prescribed_function !== nothing
                PETSc.with_local_array!(u; read=false, write=true) do uarr
                    u_local_arr = PETSc.reshape_local_array(
                        uarr, prob.dm, prob.dofs_per_node
                    )
                    for (node, comp) in fixed_entries
                        u_local_arr[comp, node...] = fixed_value_at(node, comp, t0)
                    end
                end
            end
        else
            _dmda_initialize_transient_field!(u, load, prob, fixed_entries, initial_t)
            if prescribed_function !== nothing
                PETSc.with_local_array!(u; read=false, write=true) do uarr
                    u_local_arr = PETSc.reshape_local_array(
                        uarr, prob.dm, prob.dofs_per_node
                    )
                    for (node, comp) in fixed_entries
                        u_local_arr[comp, node...] = fixed_value_at(node, comp, t0)
                    end
                end
            end
        end
        K = PETSc.PetscMat(prob.dm)
        M = PETSc.PetscMat(prob.dm)
        J = PETSc.PetscMat(prob.dm)
        _dmda_assemble_matrix!(prob, K; density, penalty, xmin)
        _dmda_assemble_mass!(prob, M, Me0; density, penalty, xmin, capacity)
        work = similar(u)
        if prescribed_function !== nothing
            bc_corr = PETSc.local_vec(prob.dm)
            bc_xl = PETSc.local_vec(prob.dm)
        end
        ts = PETSc.TS(prob.petsclib, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_adapt_type!(ts, adapt_type)
        if rtol !== nothing || atol !== nothing
            PETSc.set_tolerances!(ts; atol=atol, rtol=rtol)
        end
        if dt_min !== nothing || dt_max !== nothing
            adapt = PETSc.LibPETSc.TSGetAdapt(prob.petsclib, ts)
            hmin = dt_min === nothing ? zero(T) : convert(T, dt_min)
            hmax = dt_max === nothing ? convert(T, T(1.0e30)) : convert(T, dt_max)
            PETSc.LibPETSc.TSAdaptSetStepLimits(prob.petsclib, adapt, hmin, hmax)
        end
        PETSc.set_time!(ts, t0)
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, step_cap)
        if monitor !== nothing
            monitored = monitor
            PETSc.set_monitor!(
                (ts_obj, step, t, uvec) -> begin
                    local_values = PETSc.with_local_array!(uvec; read=true, write=false) do arr
                        return Vector{T}(arr)
                    end
                    monitored(Int(step), Float64(t), local_values)
                    return nothing
                end,
                ts,
            )
        end
        PETSc.set_ifunction!(ts) do F, _ts, t, x, xdot
            mul!(work, M, xdot)
            mul!(F, K, x)
            axpy!(one(T), work, F)
            axpy!(-one(T), load, F)
            if prescribed_function !== nothing
                tT = convert(T, t)
                PETSc.global_to_local!(bc_xl, prob.dm, x)
                PETSc.with_local_array!(bc_xl; read=true, write=false) do xarr
                    xg = PETSc.reshape_local_array(xarr, prob.dm, prob.dofs_per_node)
                    PETSc.with_local_array!(bc_corr; read=false, write=true) do carr
                        fill!(carr, zero(T))
                        cg = PETSc.reshape_local_array(carr, prob.dm, prob.dofs_per_node)
                        for (e, cell) in enumerate(prob.owned_cells)
                            fixed_list = fixed_terms[e]
                            isempty(fixed_list) && continue
                            free_list = free_terms[e]
                            isempty(free_list) && continue
                            rho = convert(T, density[e])
                            px = xm + (one(T) - xm) * rho^p
                            for (idx, node, comp) in fixed_list
                                gval = fixed_value_at(node, comp, tT)
                                static_val = convert(
                                    T, get(prob.fixed_values, (node, comp), zero(T))
                                )
                                dg = gval - static_val
                                gd = _dmda_transient_bc_derivative(
                                    prescribed_function,
                                    prescribed_derivative,
                                    node,
                                    comp,
                                    tT,
                                    bc_δ,
                                )
                                for (idx2, node2, comp2) in free_list
                                    coeff =
                                        prob.Ke0[idx2, idx] * dg + cap * Me0[idx2, idx] * gd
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
                end
                PETSc.local_to_global!(F, prob.dm, bc_corr; mode=PETSc.ADD_VALUES)
            end
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do A, _P, _ts, _t, _x, _xdot, shift
            shift_t = convert(T, shift)
            _dmda_assemble_transient_jacobian!(
                prob, A, Me0, shift_t; density, penalty, xmin, capacity
            )
            if prescribed_function !== nothing
                for (e, cell) in enumerate(prob.owned_cells)
                    fixed_list = fixed_terms[e]
                    isempty(fixed_list) && continue
                    free_list = free_terms[e]
                    isempty(free_list) && continue
                    rho = convert(T, density[e])
                    px = xm + (one(T) - xm) * rho^p
                    stencils = prob.cell_stencils[e]
                    for (idx_f, _, _) in fixed_list, (idx_r, _, _) in free_list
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
        u_local = PETSc.local_vec(prob.dm)
        solution = _dmda_local_solution(prob, u, u_local)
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
        bc_corr === nothing || PETSc.destroy!(bc_corr)
        bc_xl === nothing || PETSc.destroy!(bc_xl)
        u_local === nothing || PETSc.destroy!(u_local)
        work === nothing || PETSc.destroy!(work)
        J === nothing || PETSc.destroy!(J)
        M === nothing || PETSc.destroy!(M)
        K === nothing || PETSc.destroy!(K)
        u === nothing || PETSc.destroy!(u)
        load === nothing || PETSc.destroy!(load)
    end
end

function _dmda_ghosted_state(prob::PETScDMDAProblem{T,D,P}, u, lvec) where {T,D,P}
    PETSc.global_to_local!(lvec, prob.dm, u)
    return PETSc.with_local_array!(lvec; read=true, write=false) do arr
        return Vector{T}(arr)
    end
end

"""
    petsc_dmda_transient_heat_adjoint(prob; final_time, dt, terminal_gradient,
                                      capacity=1.0, initial_temperature=0.0,
                                      load_case=1, density=prob.density,
                                      penalty=1.0, xmin=1e-3,
                                      ksp_opts=(ksp_type="preonly", pc_type="lu"))

Backward-Euler transient heat solve with a discrete adjoint sensitivity for a
terminal linear functional ``J = q^T T_N``. `terminal_gradient` is either a
local owned nodal vector matching the solution layout or a function receiving
the final local owned solution and returning that vector `q`. All fixed values
are held constant in time (the same static Dirichlet convention as the forward
transient solver).

Returns `(; solution, objective, gradient, steps, times)`, where `solution` is
the final local owned nodal field, `objective` is the global sum of
`q .* solution`, and `gradient` is the local owned cell sensitivity ``dJ/dρ``
computed by the discrete adjoint recurrence and PETSc linear solves. This is a
backward-Euler proof of concept; transient optimization with Crank-Nicolson or
time-dependent Dirichlet data can use the forward solver and a different
adjoint discretization.
"""
function _dmda_assemble_transient_theta_jacobian!(
    prob::PETScDMDAProblem{T,D,P},
    A,
    Me0::Matrix{T},
    theta::T,
    dt::T;
    density=prob.density,
    penalty::Real=1.0,
    xmin::Real=1.0e-3,
    capacity::Real=1.0,
) where {T,D,P}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cap = convert(T, capacity)
    PETSc.fill!(A, zero(T))
    for (e, stencils) in enumerate(prob.cell_stencils)
        rho = convert(T, density[e])
        px = xm + (one(T) - xm) * rho^p
        mask = prob.cell_masks[e]
        Ke = px .* (theta .* prob.Ke0 .+ (cap / dt) .* Me0)
        if any(mask)
            for i in eachindex(mask), j in eachindex(mask)
                if mask[i] || mask[j]
                    Ke[i, j] = zero(T)
                end
            end
        end
        PETSc.set_values!(A, stencils, stencils, Ke; mode=PETSc.ADD_VALUES)
    end
    for st in prob.fixed_stencils
        PETSc.set_values!(A, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(A)
    return A
end

function _dmda_set_owned_fixed_values!(
    vec, prob::PETScDMDAProblem{T,D,P}, fixed_entries, value_fn, t
) where {T,D,P}
    PETSc.with_local_array!(vec; read=false, write=true) do arr
        g = PETSc.reshape_local_array(arr, prob.dm, prob.dofs_per_node)
        for (node, comp) in fixed_entries
            g[comp, node...] = convert(T, value_fn(node, comp, t))
        end
    end
    return vec
end

function _dmda_adjoint_fixed_value_fn(prob, prescribed_function::T, default_fn) where {T}
    return prescribed_function === nothing ? default_fn : prescribed_function
end

"""
    petsc_dmda_transient_heat_adjoint(prob; final_time, dt, terminal_gradient,
                                      ts_type=:beuler, capacity=1.0,
                                      initial_temperature=0.0, load_case=1,
                                      density=prob.density, penalty=1.0,
                                      xmin=1e-3, prescribed_function=nothing,
                                      prescribed_derivative=nothing,
                                      ksp_opts=(ksp_type="preonly", pc_type="lu"))

Backward Euler or Crank-Nicolson transient heat solve with a discrete adjoint
sensitivity for a terminal linear functional ``J = q^T T_N``. `terminal_gradient`
is either a local owned nodal vector matching the solution layout or a function
receiving the final local owned solution and returning that vector `q`.

Crank-Nicolson adjoints require static Dirichlet values; time-dependent
Dirichlet values are supported for backward Euler via `prescribed_function` and
optional `prescribed_derivative`. The result contains `solution`, `objective`,
`gradient` (local owned cell sensitivities), `steps`, and `times`.
"""
function petsc_dmda_transient_heat_adjoint(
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
    prescribed_function=nothing,
    prescribed_derivative=nothing,
    ksp_opts=(; ksp_type="preonly", pc_type="lu"),
) where {T,D,P}
    prob.active || throw(
        ArgumentError("PETScDMDAProblem has been destroyed; rebuild it before solving.")
    )
    P === HeatTransfer || throw(
        ArgumentError(
            "petsc_dmda_transient_heat_adjoint requires a PETScDMDAHeatProblem, got physics $P.",
        ),
    )
    ts_type in (:beuler, :cn) || throw(
        ArgumentError(
            "petsc_dmda_transient_heat_adjoint supports ts_type=:beuler or :cn, got $(repr(ts_type)).",
        ),
    )
    if ts_type === :cn && prescribed_function !== nothing
        throw(
            ArgumentError(
                "petsc_dmda_transient_heat_adjoint does not support Crank-Nicolson with time-dependent Dirichlet values; use ts_type=:beuler or static fixed values.",
            ),
        )
    end
    prescribed_function === nothing ||
        prescribed_function isa Function ||
        throw(ArgumentError("prescribed_function must be a function or nothing."))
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
    theta = ts_type === :cn ? convert(T, 0.5) : one(T)
    density_v = Vector{T}(density)
    ndof = prob.dofs_per_node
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
    function fixed_value_at(node, comp, t)
        if prescribed_function === nothing
            return convert(T, get(prob.fixed_values, (node, comp), zero(T)))
        end
        v = prescribed_function(node, comp, t)
        v isa Real || throw(
            ArgumentError("prescribed_function must return a Real, got $(typeof(v)).")
        )
        vf = convert(T, v)
        isfinite(vf) ||
            throw(ArgumentError("prescribed_function returned a non-finite value."))
        return vf
    end
    function fixed_rate_at(node, comp, t)
        if prescribed_derivative !== nothing
            v = prescribed_derivative(node, comp, t)
            v isa Real || throw(
                ArgumentError(
                    "prescribed_derivative must return a Real, got $(typeof(v))."
                ),
            )
            return convert(T, v)
        end
        prescribed_function === nothing && return zero(T)
        δ = sqrt(eps(T)) * max(one(T), abs(t))
        return (fixed_value_at(node, comp, t + δ) - fixed_value_at(node, comp, t - δ)) /
               (2δ)
    end
    fixed_terms, free_terms = if prescribed_function === nothing
        (nothing, nothing)
    else
        _dmda_transient_cell_terms(prob, prob.fixed_pred)
    end
    corners_offsets = _corner_offsets(Val(D))
    Me0 = _q1_heat_mass(T, Val(D), prob.sizes)
    u = nothing
    load = nothing
    K = nothing
    M = nothing
    A = nothing
    ksp = nothing
    rhs = nothing
    work = nothing
    work2 = nothing
    corr_vec = nothing
    corr_local = nothing
    mu = nothing
    mu_prev = nothing
    qvec = nothing
    uloc = nothing
    lvec = nothing
    try
        load = _dmda_build_rhs(prob, load_case; density=density_v, penalty, xmin)
        u = PETSc.global_vec(prob.dm)
        _dmda_initialize_transient_field!(u, load, prob, fixed_entries, initial_t)
        if prescribed_function !== nothing
            _dmda_set_owned_fixed_values!(u, prob, fixed_entries, fixed_value_at, zero(T))
        end
        K = PETSc.PetscMat(prob.dm)
        M = PETSc.PetscMat(prob.dm)
        A = PETSc.PetscMat(prob.dm)
        _dmda_assemble_matrix!(prob, K; density=density_v, penalty, xmin)
        _dmda_assemble_mass!(prob, M, Me0; density=density_v, penalty, xmin, capacity)
        _dmda_assemble_transient_theta_jacobian!(
            prob, A, Me0, theta, dtt; density=density_v, penalty, xmin, capacity
        )
        ksp = PETSc.KSP(A; ksp_opts...)
        rhs = similar(u)
        work = similar(u)
        work2 = similar(u)
        if prescribed_function !== nothing
            corr_vec = similar(u)
            corr_local = PETSc.local_vec(prob.dm)
        end
        lvec = PETSc.local_vec(prob.dm)
        states = Vector{Vector{T}}(undef, nsteps + 1)
        states[1] = _dmda_ghosted_state(prob, u, lvec)
        for step in 1:nsteps
            tstep = T(step) * dtt
            if ts_type === :beuler
                mul!(work, M, u)
                axpby!(one(T) / dtt, work, zero(T), rhs)
                axpy!(one(T), load, rhs)
                if prescribed_function !== nothing
                    # Subtract the free-row correction C = K_fc*(g-v) + cap*M_fc*gdot.
                    PETSc.fill!(corr_vec, zero(T))
                    PETSc.with_local_array!(corr_local; read=false, write=true) do carr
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
                                gval = fixed_value_at(node, comp, tstep)
                                static_val = convert(
                                    T, get(prob.fixed_values, (node, comp), zero(T))
                                )
                                dg = gval - static_val
                                gd = fixed_rate_at(node, comp, tstep)
                                for (idx2, node2, comp2) in frlist
                                    coeff =
                                        prob.Ke0[idx2, idx] * dg + cap * Me0[idx2, idx] * gd
                                    cg[comp2, node2...] += px * coeff
                                end
                            end
                        end
                    end
                    PETSc.local_to_global!(
                        corr_vec, prob.dm, corr_local; mode=PETSc.ADD_VALUES
                    )
                    axpy!(-one(T), corr_vec, rhs)
                end
            else
                mul!(work, M, u)
                axpby!(one(T) / dtt, work, zero(T), rhs)
                mul!(work2, K, u)
                axpy!(-(one(T) - theta), work2, rhs)
                axpy!(one(T), load, rhs)
            end
            _dmda_set_owned_fixed_values!(
                rhs,
                prob,
                fixed_entries,
                (node, comp, t) -> fixed_value_at(node, comp, t),
                tstep,
            )
            PETSc.solve!(u, ksp, rhs)
            states[step + 1] = _dmda_ghosted_state(prob, u, lvec)
        end
        uloc = PETSc.local_vec(prob.dm)
        solution = _dmda_local_solution(prob, u, uloc)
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
        objective = MPI.Allreduce(dot(qlocal, solution), +, prob.comm)
        pos = 0
        for node in _dmda_owned_nodes(prob), comp in 1:ndof
            pos += 1
            prob.fixed_pred(node, comp) && (qlocal[pos] = zero(T))
        end
        qvec = PETSc.global_vec(prob.dm)
        _dmda_initialize_transient_solution!(qvec, prob, qlocal)
        mu = similar(u)
        mu_prev = similar(u)
        PETSc.solve!(mu, ksp, qvec)
        gradient = zeros(T, length(prob.owned_cells))
        for step in nsteps:-1:1
            tstep = T(step) * dtt
            mu_flat = _dmda_ghosted_state(prob, mu, lvec)
            mu_local = PETSc.reshape_local_array(mu_flat, prob.dm, ndof)
            ui = PETSc.reshape_local_array(states[step + 1], prob.dm, ndof)
            uprev = PETSc.reshape_local_array(states[step], prob.dm, ndof)
            for (e, cell) in enumerate(prob.owned_cells)
                rho = density_v[e]
                rho_safe = max(rho, xm)
                px_deriv = p * (one(T) - xm) * rho_safe^(p - one(T))
                nb = length(corners_offsets) * ndof
                ue = Vector{T}(undef, nb)
                up = Vector{T}(undef, nb)
                mue = Vector{T}(undef, nb)
                free_mask = falses(nb)
                fixed_val = zeros(T, nb)
                fixed_rate = zeros(T, nb)
                for (a, off) in enumerate(corners_offsets)
                    node = ntuple(d -> cell[d] + off[d], Val(D))
                    for comp in 1:ndof
                        idx = (a - 1) * ndof + comp
                        ue[idx] = ui[comp, node...]
                        up[idx] = uprev[comp, node...]
                        mue[idx] = mu_local[comp, node...]
                        isfixed = prob.fixed_pred(node, comp)
                        free_mask[idx] = !isfixed
                        if isfixed
                            fixed_val[idx] = fixed_value_at(node, comp, tstep)
                            fixed_rate[idx] = fixed_rate_at(node, comp, tstep)
                        end
                    end
                end
                udot = (ue .- up) ./ dtt
                ustage = theta .* ue .+ (one(T) - theta) .* up
                val = zero(T)
                for idxr in eachindex(ue)
                    free_mask[idxr] || continue
                    acc = zero(T)
                    for idxc in eachindex(ue)
                        if free_mask[idxc]
                            acc +=
                                Me0[idxr, idxc] * udot[idxc] +
                                prob.Ke0[idxr, idxc] * ustage[idxc]
                        else
                            acc +=
                                prob.Ke0[idxr, idxc] * fixed_val[idxc] +
                                cap * Me0[idxr, idxc] * fixed_rate[idxc]
                        end
                    end
                    val += mue[idxr] * acc
                end
                gradient[e] -= px_deriv * val
            end
            if step > 1
                mul!(work, A, mu)
                mul!(work2, K, mu)
                axpy!(-one(T), work2, work)
                PETSc.solve!(mu_prev, ksp, work)
                mu, mu_prev = mu_prev, mu
            end
        end
        return (;
            solution,
            objective=Float64(objective),
            gradient,
            steps=nsteps,
            times=collect(0.0:Float64(dtt):Float64(tf)),
        )
    finally
        lvec === nothing || PETSc.destroy!(lvec)
        uloc === nothing || PETSc.destroy!(uloc)
        qvec === nothing || PETSc.destroy!(qvec)
        mu_prev === nothing || PETSc.destroy!(mu_prev)
        mu === nothing || PETSc.destroy!(mu)
        corr_local === nothing || PETSc.destroy!(corr_local)
        corr_vec === nothing || PETSc.destroy!(corr_vec)
        work2 === nothing || PETSc.destroy!(work2)
        work === nothing || PETSc.destroy!(work)
        rhs === nothing || PETSc.destroy!(rhs)
        ksp === nothing || PETSc.destroy!(ksp)
        A === nothing || PETSc.destroy!(A)
        M === nothing || PETSc.destroy!(M)
        K === nothing || PETSc.destroy!(K)
        load === nothing || PETSc.destroy!(load)
        u === nothing || PETSc.destroy!(u)
    end
end
