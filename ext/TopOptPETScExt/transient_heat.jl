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
    Me0 = _q1_heat_mass(T, Val(D), prob.sizes)
    u = nothing
    load = nothing
    K = nothing
    M = nothing
    J = nothing
    work = nothing
    ts = nothing
    u_local = nothing
    try
        load = _dmda_build_rhs(prob, load_case; density, penalty, xmin)
        u = PETSc.global_vec(prob.dm)
        _dmda_initialize_transient_field!(u, load, prob, fixed_entries, initial_t)
        K = PETSc.PetscMat(prob.dm)
        M = PETSc.PetscMat(prob.dm)
        J = PETSc.PetscMat(prob.dm)
        _dmda_assemble_matrix!(prob, K; density, penalty, xmin)
        _dmda_assemble_mass!(prob, M, Me0; density, penalty, xmin, capacity)
        work = similar(u)
        ts = PETSc.TS(prob.petsclib, prob.comm)
        PETSc.set_type!(ts, ts_type)
        PETSc.set_problem_type!(ts, PETSc.LibPETSc.TS_NONLINEAR)
        PETSc.set_adapt_type!(ts, :none)
        PETSc.set_time!(ts, zero(T))
        PETSc.set_timestep!(ts, dtt)
        PETSc.set_max_time!(ts, tf)
        PETSc.set_max_steps!(ts, nsteps)
        PETSc.set_ifunction!(ts) do F, _ts, _t, x, xdot
            mul!(work, M, xdot)
            mul!(F, K, x)
            axpy!(one(T), work, F)
            axpy!(-one(T), load, F)
            return 0
        end
        PETSc.set_ijacobian!(ts, J) do A, _P, _ts, _t, _x, _xdot, shift
            shift_t = convert(T, shift)
            _dmda_assemble_transient_jacobian!(
                prob, A, Me0, shift_t; density, penalty, xmin, capacity
            )
            return 0
        end
        PETSc.solve!(u, ts)
        u_local = PETSc.local_vec(prob.dm)
        solution = _dmda_local_solution(prob, u, u_local)
        return (;
            solution,
            final_time=Float64(PETSc.solve_time(ts)),
            dt=Float64(dtt),
            steps=Int(PETSc.step_number(ts)),
            snes_iterations=Int(PETSc.snes_iterations(ts)),
            ksp_iterations=Int(PETSc.ksp_iterations(ts)),
            converged_reason=PETSc.converged_reason(ts),
        )
    finally
        ts === nothing || PETSc.destroy!(ts)
        u_local === nothing || PETSc.destroy!(u_local)
        work === nothing || PETSc.destroy!(work)
        J === nothing || PETSc.destroy!(J)
        M === nothing || PETSc.destroy!(M)
        K === nothing || PETSc.destroy!(K)
        u === nothing || PETSc.destroy!(u)
        load === nothing || PETSc.destroy!(load)
    end
end
