function _dmda_external_point_load(
    prob::PETScDMDAProblem{T,D,P}, load_case::Int
) where {T,D,P}
    1 <= load_case <= length(prob.load_cases) || throw(
        ArgumentError("load_case $load_case is outside 1:$(length(prob.load_cases)).")
    )
    b = PETSc.global_vec(prob.dm)
    try
        fill!(b, zero(T))
        own = PETSc.corners(prob.dm)
        ndof = prob.dofs_per_node
        PETSc.with_local_array!(b; read=false, write=true) do barr
            arr = PETSc.reshape_local_array(barr, prob.dm, ndof)
            for (node, comp, value) in prob.load_cases[load_case]
                if _dmda_owned_node(own, node)
                    arr[comp, node...] += value
                end
            end
        end
        return b
    catch
        PETSc.destroy!(b)
        rethrow()
    end
end

function _dmda_nonlinear_heat_fixed_value(
    prob, prescribed_function, node, comp, t::T
) where {T}
    if prescribed_function === nothing
        return convert(T, get(prob.fixed_values, (node, comp), zero(T)))
    end
    v = prescribed_function(node, comp, t)
    v isa Real ||
        throw(ArgumentError("prescribed_function must return a Real, got $(typeof(v))."))
    vf = convert(T, v)
    isfinite(vf) || throw(ArgumentError("prescribed_function returned a non-finite value."))
    return vf
end

function _dmda_nonlinear_heat_rate(
    prescribed_function, prescribed_derivative, node, comp, t::T
) where {T}
    prescribed_derivative === nothing && return nothing
    v = prescribed_derivative(node, comp, t)
    v isa Real ||
        throw(ArgumentError("prescribed_derivative must return a Real, got $(typeof(v))."))
    return convert(T, v)
end

"""
    petsc_dmda_transient_heat_nonlinear(prob; final_time, dt, conductivity,
                                        conductivity_derivative=nothing,
                                        capacity=1.0, initial_temperature=0.0,
                                        load_case=1, density=prob.density,
                                        penalty=3.0, xmin=1e-3,
                                        ts_type=:beuler, adapt_type=:none,
                                        rtol=nothing, atol=nothing,
                                        dt_min=nothing, dt_max=nothing,
                                        max_steps=nothing,
                                        prescribed_function=nothing,
                                        prescribed_derivative=nothing,
                                        monitor=nothing)

Nonlinear transient heat conduction on a `PETScDMDAHeatProblem` using PETSc
`TS`. Element conductivity is scaled by `conductivity(Tbar)`, where `Tbar` is
the cell-average temperature; `conductivity_derivative(Tbar)` is optional
(centered finite difference if omitted). The residual and consistent tangent
are assembled element-by-element for every Newton iteration, including the
derivative of conductivity with respect to nodal temperature. `ts_type` may be
`:beuler` or `:cn`; adaptive controls, time-dependent Dirichlet values, and a
monitor follow [`petsc_dmda_transient_heat`](@ref).
"""
function petsc_dmda_transient_heat_nonlinear(
    prob::PETScDMDAProblem{T,D,P};
    final_time::Real,
    dt::Real,
    conductivity::Function,
    conductivity_derivative=nothing,
    capacity::Real=1.0,
    initial_temperature::Real=0.0,
    load_case::Int=1,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ts_type::Symbol=:beuler,
    adapt_type::Symbol=:none,
    rtol::Union{Nothing,Real}=nothing,
    atol::Union{Nothing,Real}=nothing,
    dt_min::Union{Nothing,Real}=nothing,
    dt_max::Union{Nothing,Real}=nothing,
    max_steps::Union{Nothing,Integer}=nothing,
    prescribed_function=nothing,
    prescribed_derivative=nothing,
    monitor=nothing,
) where {T,D,P}
    prob.active || throw(
        ArgumentError("PETScDMDAProblem has been destroyed; rebuild it before solving.")
    )
    P === HeatTransfer || throw(
        ArgumentError(
            "petsc_dmda_transient_heat_nonlinear requires a PETScDMDAHeatProblem, got physics $P.",
        ),
    )
    ts_type in (:beuler, :cn) ||
        throw(ArgumentError("ts_type must be :beuler or :cn, got $(repr(ts_type))."))
    conductivity_derivative === nothing ||
        conductivity_derivative isa Function ||
        throw(ArgumentError("conductivity_derivative must be a function or nothing."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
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
    nsteps = round(Int, tf / dtt)
    nsteps >= 1 || throw(ArgumentError("final_time/dt must be at least one step."))
    if adapt_type === :none
        abs(T(nsteps) * dtt - tf) <= T(1.0e-10) * max(one(T), abs(tf)) || throw(
            ArgumentError(
                "final_time must be an integer multiple of dt; got final_time=$final_time and dt=$dt.",
            ),
        )
        step_cap = max_steps === nothing ? nsteps : Int(max_steps)
    else
        step_cap = max_steps === nothing ? max(1000, 10 * nsteps) : Int(max_steps)
    end
    step_cap >= 1 || throw(ArgumentError("max_steps must be positive."))
    function conductivity_at(Tbar::T)
        value = conductivity(Tbar)
        value isa Real || throw(
            ArgumentError("conductivity(T) must return a Real, got $(typeof(value)).")
        )
        v = convert(T, value)
        isfinite(v) || throw(ArgumentError("conductivity(T) returned a non-finite value."))
        return v
    end
    function derivative_at(Tbar::T)
        if conductivity_derivative !== nothing
            value = conductivity_derivative(Tbar)
            value isa Real || throw(
                ArgumentError(
                    "conductivity_derivative(T) must return a Real, got $(typeof(value)).",
                ),
            )
            v = convert(T, value)
            isfinite(v) || throw(
                ArgumentError("conductivity_derivative(T) returned a non-finite value.")
            )
            return v
        end
        δ = sqrt(eps(T)) * max(one(T), abs(Tbar))
        return (conductivity_at(Tbar + δ) - conductivity_at(Tbar - δ)) / (2δ)
    end
    density_v = Vector{T}(density)
    ndof = prob.dofs_per_node
    ndof == 1 || throw(
        ArgumentError(
            "nonlinear transient heat requires scalar heat problems (ndof=1), got $ndof.",
        ),
    )
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    Me0 = _q1_heat_mass(T, Val(D), prob.sizes)
    own = PETSc.corners(prob.dm)
    fixed_entries = [
        (node, comp) for node in _dmda_owned_nodes(prob) for
        comp in 1:ndof if prob.fixed_pred(node, comp)
    ]
    load = nothing
    u = nothing
    ts = nothing
    xl = nothing
    xdl = nothing
    flocal = nothing
    ylocal = nothing
    try
        load = _dmda_external_point_load(prob, load_case)
        xl = PETSc.local_vec(prob.dm)
        xdl = PETSc.local_vec(prob.dm)
        flocal = PETSc.local_vec(prob.dm)
        u = PETSc.global_vec(prob.dm)
        fill!(u, initial_t)
        PETSc.with_local_array!(u; read=false, write=true) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, ndof)
            for (node, comp) in fixed_entries
                ug[comp, node...] = _dmda_nonlinear_heat_fixed_value(
                    prob, prescribed_function, node, comp, zero(T)
                )
            end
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
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, step_cap)
        if monitor !== nothing
            monitored = monitor
            PETSc.set_monitor!(
                (ts_obj, step, t, uvec) -> begin
                    vals = PETSc.with_local_array!(uvec; read=true, write=false) do arr
                        return Vector{T}(arr)
                    end
                    monitored(Int(step), Float64(t), vals)
                    return nothing
                end,
                ts,
            )
        end
        function assemble_residual!(F, x, xdot, t)
            PETSc.global_to_local!(xl, prob.dm, x)
            PETSc.global_to_local!(xdl, prob.dm, xdot)
            PETSc.with_local_array!(xl; read=true, write=false) do xarr
                xg = PETSc.reshape_local_array(xarr, prob.dm, ndof)
                PETSc.with_local_array!(xdl; read=true, write=false) do xdarr
                    xdg = PETSc.reshape_local_array(xdarr, prob.dm, ndof)
                    PETSc.with_local_array!(flocal; read=false, write=true) do farr
                        fill!(farr, zero(T))
                        fg = PETSc.reshape_local_array(farr, prob.dm, ndof)
                        for (e, cell) in enumerate(prob.owned_cells)
                            rho = density_v[e]
                            px = xm + (one(T) - xm) * rho^p
                            tbar = zero(T)
                            for off in corners
                                node = ntuple(d -> cell[d] + off[d], Val(D))
                                tbar += xg[1, node...]
                            end
                            tbar /= T(nb)
                            gk = conductivity_at(tbar)
                            ue = Vector{T}(undef, nb)
                            ude = Vector{T}(undef, nb)
                            for (a, off) in enumerate(corners)
                                node = ntuple(d -> cell[d] + off[d], Val(D))
                                ue[a] = xg[1, node...]
                                ude[a] = xdg[1, node...]
                            end
                            re =
                                px .* (gk .* (prob.Ke0 * ue) .+ (cap / T(1)) .* (Me0 * ude))
                            for (a, off) in enumerate(corners)
                                node = ntuple(d -> cell[d] + off[d], Val(D))
                                fg[1, node...] += re[a]
                            end
                        end
                    end
                end
            end
            PETSc.local_to_global!(F, prob.dm, flocal; mode=PETSc.INSERT_VALUES)
            axpy!(-one(T), load, F)
            PETSc.with_local_array!(F; read=false, write=true) do farr
                Fg = PETSc.reshape_local_array(farr, prob.dm, ndof)
                PARENT_T = T
                for (node, comp) in fixed_entries
                    xval = PETSc.with_local_array!(xl; read=true, write=false) do xarr
                        xg = PETSc.reshape_local_array(xarr, prob.dm, ndof)
                        return xg[comp, node...]
                    end
                    gval = _dmda_nonlinear_heat_fixed_value(
                        prob, prescribed_function, node, comp, convert(T, t)
                    )
                    Fg[comp, node...] = xval - gval
                end
            end
            return 0
        end
        function assemble_jacobian!(A, x, shift)
            PETSc.fill!(A, zero(T))
            PETSc.global_to_local!(xl, prob.dm, x)
            PETSc.with_local_array!(xl; read=true, write=false) do xarr
                xg = PETSc.reshape_local_array(xarr, prob.dm, ndof)
                for (e, cell) in enumerate(prob.owned_cells)
                    rho = density_v[e]
                    px = xm + (one(T) - xm) * rho^p
                    tbar = zero(T)
                    for off in corners
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        tbar += xg[1, node...]
                    end
                    tbar /= T(nb)
                    gk = conductivity_at(tbar)
                    dgk = derivative_at(tbar)
                    ue = Vector{T}(undef, nb)
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        ue[a] = xg[1, node...]
                    end
                    Ku = prob.Ke0 * ue
                    Te = px .* (gk .* prob.Ke0 .+ shift .* cap .* Me0)
                    for i in 1:nb, j in 1:nb
                        Te[i, j] += px * dgk * Ku[i] / T(nb)
                    end
                    mask = prob.cell_masks[e]
                    for i in 1:nb
                        mask[i] || continue
                        for j in 1:nb
                            Te[i, j] = zero(T)
                        end
                    end
                    PETSc.set_values!(
                        A,
                        prob.cell_stencils[e],
                        prob.cell_stencils[e],
                        Te;
                        mode=PETSc.ADD_VALUES,
                    )
                end
            end
            for st in prob.fixed_stencils
                PETSc.set_values!(A, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
            end
            PETSc.assemble!(A)
            return 0
        end
        PETSc.set_ifunction!(ts) do F, _ts, t, x, xdot
            return assemble_residual!(F, x, xdot, t)
        end
        A = PETSc.PetscMat(prob.dm)
        try
            PETSc.set_ijacobian!(ts, A) do Amat, _P, _ts, _t, x, _xdot, shift
                return assemble_jacobian!(Amat, x, convert(T, shift))
            end
            PETSc.solve!(u, ts)
        finally
            PETSc.destroy!(A)
        end
        uloc = PETSc.local_vec(prob.dm)
        try
            solution = _dmda_local_solution(prob, u, uloc)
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
            PETSc.destroy!(uloc)
        end
    finally
        ts === nothing || PETSc.destroy!(ts)
        flocal === nothing || PETSc.destroy!(flocal)
        xdl === nothing || PETSc.destroy!(xdl)
        xl === nothing || PETSc.destroy!(xl)
        u === nothing || PETSc.destroy!(u)
        load === nothing || PETSc.destroy!(load)
    end
end

function _dmda_state_stencil(node::NTuple{D,Int}, comp::Int) where {D}
    if D == 2
        return PETSc.MatStencil(0, node[2] - 1, node[1] - 1, comp - 1)
    else
        return PETSc.MatStencil(node[3] - 1, node[2] - 1, node[1] - 1, comp - 1)
    end
end

function _dmda_structural_state_layout(
    prob::PETScDMDAProblem{T,D,P}, da_state, ndof_state::Int
) where {T,D,P}
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    nd = prob.dofs_per_node
    cell_stencils = Vector{Vector{PETSc.MatStencil}}(undef, length(prob.owned_cells))
    cell_masks = Vector{BitVector}(undef, length(prob.owned_cells))
    for (e, cell) in enumerate(prob.owned_cells)
        stencils = PETSc.MatStencil[]
        mask = falses(nb * ndof_state)
        for (a, off) in enumerate(corners)
            node = ntuple(d -> cell[d] + off[d], Val(D))
            for comp in 1:ndof_state
                idx = (a - 1) * ndof_state + comp
                push!(stencils, _dmda_state_stencil(node, comp))
                if comp <= nd
                    fixed = prob.fixed_pred(node, comp)
                else
                    fixed = prob.fixed_pred(node, comp - nd)
                end
                mask[idx] = fixed
            end
        end
        cell_stencils[e] = stencils
        cell_masks[e] = mask
    end
    fixed_stencils = PETSc.MatStencil[]
    for node in _dmda_owned_nodes(prob)
        for comp in 1:nd
            prob.fixed_pred(node, comp) || continue
            push!(fixed_stencils, _dmda_state_stencil(node, comp))
            push!(fixed_stencils, _dmda_state_stencil(node, comp + nd))
        end
    end
    return cell_stencils, cell_masks, fixed_stencils
end

function _dmda_assemble_state_matrix!(
    mat, cell_mats, cell_stencils, cell_masks, fixed_stencils; add_fixed_diagonal::Bool=true
)
    T = eltype(cell_mats[1])
    PETSc.fill!(mat, zero(T))
    for (e, stencils) in enumerate(cell_stencils)
        Me = copy(cell_mats[e])
        mask = cell_masks[e]
        n = length(mask)
        for i in 1:n, j in 1:n
            if mask[i] || mask[j]
                Me[i, j] = zero(T)
            end
        end
        PETSc.set_values!(mat, stencils, stencils, Me; mode=PETSc.ADD_VALUES)
    end
    if add_fixed_diagonal
        for st in fixed_stencils
            PETSc.set_values!(mat, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
        end
    end
    PETSc.assemble!(mat)
    return mat
end

function _dmda_assemble_state_jacobian!(
    mat, cell_A, cell_M, cell_stencils, cell_masks, fixed_stencils, shift::T
) where {T}
    PETSc.fill!(mat, zero(T))
    for (e, stencils) in enumerate(cell_stencils)
        Me = cell_A[e] .+ shift .* cell_M[e]
        mask = cell_masks[e]
        n = length(mask)
        for i in 1:n, j in 1:n
            if mask[i] || mask[j]
                Me[i, j] = zero(T)
            end
        end
        PETSc.set_values!(mat, stencils, stencils, Me; mode=PETSc.ADD_VALUES)
    end
    for st in fixed_stencils
        PETSc.set_values!(mat, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(mat)
    return mat
end

"""
    petsc_dmda_transient_elasticity(prob; final_time, dt, density=prob.density,
                                    penalty=1.0, xmin=1e-3,
                                    density_mass=1.0,
                                    damping_mass=0.0, damping_stiffness=0.0,
                                    initial_displacement=0.0,
                                    initial_velocity=0.0, load_case=1,
                                    ts_type=:beuler, adapt_type=:none,
                                    rtol=nothing, atol=nothing, monitor=nothing)

Linear elastodynamics on a structured `PETScDMDAProblem` using PETSc `TS` in
first-order state-space form. The state per node is `[u; v]` with `D`
displacement components and `D` velocity components. The residual is
`M_state y_dot + A_state y = f_state` with consistent Q1 mass blocks,
elasticity stiffness, and optional Rayleigh damping
`C = damping_mass * M + damping_stiffness * K`. Homogeneous fixed displacement
components fix both displacement and velocity components. Returns local owned
`displacement` and `velocity` vectors with the usual `D`-component nodal layout.
"""
function petsc_dmda_transient_elasticity(
    prob::PETScDMDAProblem{T,D,P};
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
    monitor=nothing,
) where {T,D,P}
    prob.active || throw(
        ArgumentError("PETScDMDAProblem has been destroyed; rebuild it before solving.")
    )
    P === LinearElasticity || throw(
        ArgumentError(
            "petsc_dmda_transient_elasticity requires a structural PETScDMDAProblem, got physics $P.",
        ),
    )
    ts_type in (:beuler, :cn) ||
        throw(ArgumentError("ts_type must be :beuler or :cn, got $(repr(ts_type))."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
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
    nd = prob.dofs_per_node
    nd == D || throw(
        ArgumentError("structural transient requires D displacement components per node."),
    )
    state_ndof = 2 * nd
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
    cell_stencils = nothing
    cell_masks = nothing
    fixed_stencils = nothing
    cell_A = Matrix{T}[]
    cell_M = Matrix{T}[]
    M_state = nothing
    A_state = nothing
    load_state = nothing
    y = nothing
    ts = nothing
    work = nothing
    try
        cell_stencils, cell_masks, fixed_stencils = _dmda_structural_state_layout(
            prob, da_state, state_ndof
        )
        corners = _corner_offsets(Val(D))
        nb = length(corners)
        Me_scalar = _q1_heat_mass(T, Val(D), prob.sizes)
        density_v = Vector{T}(density)
        p = convert(T, penalty)
        xm = convert(T, xmin)
        dmass = convert(T, density_mass)
        am = convert(T, damping_mass)
        bk = convert(T, damping_stiffness)
        sizeA = nb * nd
        for e in eachindex(prob.owned_cells)
            rho = density_v[e]
            px = xm + (one(T) - xm) * rho^p
            Ke = px .* prob.Ke0
            Me = zeros(T, sizeA, sizeA)
            for a in 1:nb, b in 1:nb, alpha in 1:nd
                Me[(a - 1) * nd + alpha, (b - 1) * nd + alpha] =
                    dmass * px * Me_scalar[a, b]
            end
            Ce = am .* Me .+ bk .* Ke
            Mel = zeros(T, nb * state_ndof, nb * state_ndof)
            Ael = zeros(T, nb * state_ndof, nb * state_ndof)
            for a in 1:nb, b in 1:nb, alpha in 1:nd
                ai = (a - 1) * state_ndof + alpha
                bi = (b - 1) * state_ndof + alpha
                ai_v = (a - 1) * state_ndof + nd + alpha
                bi_v = (b - 1) * state_ndof + nd + alpha
                # M_state block diagonal (Me, Me); A_state coupling -Me, K, C.
                Mel[ai, bi] = Me[(a - 1) * nd + alpha, (b - 1) * nd + alpha]
                Mel[ai_v, bi_v] = Me[(a - 1) * nd + alpha, (b - 1) * nd + alpha]
                Ael[ai, bi_v] = -Me[(a - 1) * nd + alpha, (b - 1) * nd + alpha]
                Ael[ai_v, bi] = Ke[(a - 1) * nd + alpha, (b - 1) * nd + alpha]
                Ael[ai_v, bi_v] = Ce[(a - 1) * nd + alpha, (b - 1) * nd + alpha]
            end
            push!(cell_M, Mel)
            push!(cell_A, Ael)
        end
        M_state = PETSc.PetscMat(da_state)
        A_state = PETSc.PetscMat(da_state)
        _dmda_assemble_state_matrix!(
            M_state,
            cell_M,
            cell_stencils,
            cell_masks,
            fixed_stencils;
            add_fixed_diagonal=false,
        )
        _dmda_assemble_state_matrix!(
            A_state, cell_A, cell_stencils, cell_masks, fixed_stencils
        )
        load_state = PETSc.global_vec(da_state)
        fill!(load_state, zero(T))
        own = PETSc.corners(prob.dm)
        PETSc.with_local_array!(load_state; read=false, write=true) do larr
            lg = PETSc.reshape_local_array(larr, da_state, state_ndof)
            for (node, comp, value) in prob.load_cases[load_case]
                _dmda_owned_node(own, node) || continue
                lg[nd + comp, node...] += convert(T, value)
            end
        end
        y = PETSc.global_vec(da_state)
        fill!(y, zero(T))
        PETSc.with_local_array!(y; read=false, write=true) do yarr
            yg = PETSc.reshape_local_array(yarr, da_state, state_ndof)
            for node in _dmda_owned_nodes(prob)
                for comp in 1:nd
                    fixed = prob.fixed_pred(node, comp)
                    yg[comp, node...] = fixed ? zero(T) : convert(T, initial_displacement)
                    yg[nd + comp, node...] = fixed ? zero(T) : convert(T, initial_velocity)
                end
            end
        end
        ts = PETSc.TS(pc, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_adapt_type!(ts, adapt_type)
        if rtol !== nothing || atol !== nothing
            PETSc.set_tolerances!(ts; atol=atol, rtol=rtol)
        end
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, max(nsteps, 1))
        if monitor !== nothing
            monitored = monitor
            PETSc.set_monitor!(
                (ts_obj, step, t, yvec) -> begin
                    vals = PETSc.with_local_array!(yvec; read=true, write=false) do arr
                        return Vector{T}(arr)
                    end
                    monitored(Int(step), Float64(t), vals)
                    return nothing
                end,
                ts,
            )
        end
        work = similar(y)
        J = PETSc.PetscMat(da_state)
        try
            PETSc.set_ifunction!(ts) do F, _ts, _t, yv, ydot
                mul!(work, M_state, ydot)
                mul!(F, A_state, yv)
                axpy!(one(T), work, F)
                axpy!(-one(T), load_state, F)
                return 0
            end
            PETSc.set_ijacobian!(ts, J) do Amat, _P, _ts, _t, _yv, _ydot, shift
                _dmda_assemble_state_jacobian!(
                    Amat,
                    cell_A,
                    cell_M,
                    cell_stencils,
                    cell_masks,
                    fixed_stencils,
                    convert(T, shift),
                )
                return 0
            end
            PETSc.solve!(y, ts)
        finally
            PETSc.destroy!(J)
        end
        ylocal = PETSc.local_vec(da_state)
        try
            PETSc.global_to_local!(ylocal, da_state, y)
            owned = _dmda_owned_nodes(prob)
            displacement = Vector{T}(undef, nd * length(owned))
            velocity = Vector{T}(undef, nd * length(owned))
            PETSc.with_local_array!(ylocal; read=true, write=false) do yarr
                yg = PETSc.reshape_local_array(yarr, da_state, state_ndof)
                pos = 0
                for node in owned
                    for comp in 1:nd
                        pos += 1
                        displacement[pos] = yg[comp, node...]
                        velocity[pos] = yg[nd + comp, node...]
                    end
                end
            end
            return (;
                displacement,
                velocity,
                final_time=Float64(PETSc.solve_time(ts)),
                dt=Float64(dtt),
                steps=Int(PETSc.step_number(ts)),
                rejected_steps=Int(PETSc.step_rejections(ts)),
                snes_iterations=Int(PETSc.snes_iterations(ts)),
                ksp_iterations=Int(PETSc.ksp_iterations(ts)),
                converged_reason=PETSc.converged_reason(ts),
            )
        finally
            PETSc.destroy!(ylocal)
        end
    finally
        ts === nothing || PETSc.destroy!(ts)
        work === nothing || PETSc.destroy!(work)
        y === nothing || PETSc.destroy!(y)
        load_state === nothing || PETSc.destroy!(load_state)
        A_state === nothing || PETSc.destroy!(A_state)
        M_state === nothing || PETSc.destroy!(M_state)
        PETSc.destroy!(da_state)
    end
end
