function _q1_stvk_element(
    ::Type{T},
    ::Val{D},
    dims::NTuple{D,T},
    E::T,
    nu::T,
    ue::AbstractVector;
    need_tangent::Bool=true,
) where {T,D}
    λ = E * nu / ((one(T) + nu) * (one(T) - T(2) * nu))
    μ = E / (T(2) * (one(T) + nu))
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    nloc = nb * D
    signs = [corners[a][d] == 1 ? one(T) : -one(T) for a in 1:nb, d in 1:D]
    gp = -one(T) / sqrt(T(3))
    re = zeros(T, nloc)
    Ke = need_tangent ? zeros(T, nloc, nloc) : zeros(T, 0, 0)
    detJ = prod(dims) / T(2)^D
    for qbits in 0:(2 ^ D - 1)
        ξ = ntuple(d -> ((qbits >> (d - 1)) & 1) == 1 ? gp : -gp, Val(D))
        grads = [zeros(T, D) for _ in 1:nb]
        for a in 1:nb, k in 1:D
            val = signs[a, k] / T(2)
            for d in 1:D
                d == k && continue
                val *= (one(T) + signs[a, d] * ξ[d]) / T(2)
            end
            grads[a][k] = (T(2) / dims[k]) * val
        end
        H = zeros(T, D, D)
        for a in 1:nb, i in 1:D, j in 1:D
            H[i, j] += ue[(a - 1) * D + i] * grads[a][j]
        end
        F = Matrix{T}(I, D, D) + H
        Egr = zeros(T, D, D)
        for m in 1:D, n in 1:D
            s = zero(T)
            for p in 1:D
                s += F[p, m] * F[p, n]
            end
            Egr[m, n] = (s - (m == n ? one(T) : zero(T))) / T(2)
        end
        trE = sum(Egr[i, i] for i in 1:D)
        S = zeros(T, D, D)
        for k in 1:D, j in 1:D
            S[k, j] = λ * trE * (k == j ? one(T) : zero(T)) + T(2) * μ * Egr[k, j]
        end
        P = zeros(T, D, D)
        for i in 1:D, j in 1:D
            P[i, j] = sum(F[i, k] * S[k, j] for k in 1:D)
            for a in 1:nb
                re[(a - 1) * D + i] += P[i, j] * grads[a][j] * detJ
            end
        end
        if need_tangent
            for b in 1:nb, l in 1:D
                Gb = grads[b]
                dE = zeros(T, D, D)
                for m in 1:D, n in 1:D
                    dE[m, n] = (Gb[m] * F[l, n] + F[l, m] * Gb[n]) / T(2)
                end
                dtr = sum(dE[m, m] for m in 1:D)
                dS = zeros(T, D, D)
                for k in 1:D, j in 1:D
                    dS[k, j] = λ * dtr * (k == j ? one(T) : zero(T)) + T(2) * μ * dE[k, j]
                end
                dP = zeros(T, D, D)
                for i in 1:D, j in 1:D
                    term = zero(T)
                    if i == l
                        for k in 1:D
                            term += Gb[k] * S[k, j]
                        end
                    end
                    for k in 1:D
                        term += F[i, k] * dS[k, j]
                    end
                    dP[i, j] = term
                end
                for a in 1:nb, i in 1:D
                    col = (b - 1) * D + l
                    row = (a - 1) * D + i
                    Ke[row, col] += sum(dP[i, j] * grads[a][j] for j in 1:D) * detJ
                end
            end
        end
    end
    return re, Ke
end

function _dmda_nonlinear_terms(
    prob::PETScDMDAProblem{T,D,P}, density, penalty::Real, xmin::Real
) where {T,D,P}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    factors = Vector{T}(undef, length(prob.density))
    derivatives = Vector{T}(undef, length(prob.density))
    for e in eachindex(prob.density)
        rho = convert(T, density[e])
        rho_safe = max(rho, xm)
        factors[e] = xm + (one(T) - xm) * rho_safe^p
        derivatives[e] = p * (one(T) - xm) * rho_safe^(p - one(T))
    end
    return factors, derivatives
end

function _dmda_nonlinear_residual!(
    r, prob::PETScDMDAProblem{T,D,P}, x, u_local, f_ext, density, penalty::Real, xmin::Real
) where {T,D,P}
    factors, _ = _dmda_nonlinear_terms(prob, density, penalty, xmin)
    fixed_pred = prob.fixed_pred
    corners = _corner_offsets(Val(D))
    ndof = prob.dofs_per_node
    PETSc.global_to_local!(u_local, prob.dm, x)
    r_local = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(r_local; read=false, write=true) do barr
            return fill!(barr, zero(T))
        end
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, ndof)
            PETSc.with_local_array!(r_local; read=false, write=true) do barr
                rg = PETSc.reshape_local_array(barr, prob.dm, ndof)
                for (e, cell) in enumerate(prob.owned_cells)
                    ue = Vector{T}(undef, length(corners) * D)
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:D
                            ue[(a - 1) * D + comp] = ug[comp, node...]
                        end
                    end
                    re0, _ = _q1_stvk_element(
                        T, Val(D), prob.sizes, prob.E, prob.nu, ue; need_tangent=false
                    )
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:D
                            rg[comp, node...] += factors[e] * re0[(a - 1) * D + comp]
                        end
                    end
                end
            end
        end
        PETSc.fill!(r, zero(T))
        PETSc.local_to_global!(r, prob.dm, r_local; mode=PETSc.ADD_VALUES)
        PETSc.axpy!(-one(T), f_ext, r)
        PETSc.assemble!(r)
        # Fixed DOFs satisfy x_i = 0 in the residual.
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, ndof)
            PETSc.with_local_array!(r; read=false, write=true) do barr
                rg = PETSc.reshape_local_array(barr, prob.dm, ndof)
                for node in _dmda_owned_nodes(prob), comp in 1:ndof
                    fixed_pred(node, comp) && (rg[comp, node...] = ug[comp, node...])
                end
            end
        end
        return r
    finally
        PETSc.destroy!(r_local)
    end
end

function _dmda_nonlinear_tangent!(
    A, prob::PETScDMDAProblem{T,D,P}, x, u_local, density, penalty::Real, xmin::Real
) where {T,D,P}
    factors, _ = _dmda_nonlinear_terms(prob, density, penalty, xmin)
    PETSc.fill!(A, zero(T))
    PETSc.global_to_local!(u_local, prob.dm, x)
    PETSc.with_local_array!(u_local; read=true, write=false) do uarr
        ug = PETSc.reshape_local_array(uarr, prob.dm, prob.dofs_per_node)
        for (e, cell) in enumerate(prob.owned_cells)
            corners = _corner_offsets(Val(D))
            ue = Vector{T}(undef, length(corners) * D)
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell[d] + off[d], Val(D))
                for comp in 1:D
                    ue[(a - 1) * D + comp] = ug[comp, node...]
                end
            end
            _, Ke0 = _q1_stvk_element(
                T, Val(D), prob.sizes, prob.E, prob.nu, ue; need_tangent=true
            )
            Ke = factors[e] .* Ke0
            mask = prob.cell_masks[e]
            if any(mask)
                for i in eachindex(mask), j in eachindex(mask)
                    if mask[i] || mask[j]
                        Ke[i, j] = zero(T)
                    end
                end
            end
            PETSc.set_values!(
                A, prob.cell_stencils[e], prob.cell_stencils[e], Ke; mode=PETSc.ADD_VALUES
            )
        end
    end
    for st in prob.fixed_stencils
        PETSc.set_values!(A, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(A)
    return A
end

"""
    petsc_dmda_nonlinear_elasticity(prob; density=prob.density, penalty=3.0,
        xmin=1e-3, load_case=1, ksp_opts=..., snes_type="newtonls",
        snes_rtol=1e-9, snes_atol=1e-11, snes_max_it=30, initial_solution=nothing)

Solve a distributed 2D/3D Q1 St. Venant-Kirchhoff nonlinear elasticity problem
on a structural `PETScDMDAProblem` with PETSc SNES. The internal force and
consistent tangent are assembled element by element with SIMP scaling
`px = xmin + (1 - xmin) ρ^penalty`; external point/traction loads use the same
rhs as `petsc_dmda_forward`, and structural body forces are scaled by `px`.

Returns a named tuple with `solution` (local owned nodal displacement),
`compliance` (external load dot displacement), `gradient` (local owned-cell
compliance sensitivity), `volume_fraction`, `iterations`, `converged_reason`,
and `residual_norm`. The adjoint tangent solve uses the consistent SNES
tangent; the St. Venant-Kirchhoff tangent is symmetric.
"""
function petsc_dmda_nonlinear_elasticity(
    prob::PETScDMDAProblem{T,D,P};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    snes_type::AbstractString="newtonls",
    snes_rtol::Real=1.0e-9,
    snes_atol::Real=1.0e-11,
    snes_max_it::Integer=30,
    initial_solution=nothing,
    petsc_prefix::AbstractString="",
    options...,
) where {T,D,P}
    prob.active ||
        throw(ArgumentError("PETScDMDAProblem has been destroyed; rebuild it first."))
    P === LinearElasticity || throw(
        ArgumentError(
            "petsc_dmda_nonlinear_elasticity requires a structural PETScDMDAProblem."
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
    isfinite(snes_rtol) && isfinite(snes_atol) && snes_rtol >= 0 && snes_atol >= 0 ||
        throw(ArgumentError("SNES tolerances must be finite and nonnegative."))
    pc = prob.petsclib
    comm = prob.comm
    u = PETSc.global_vec(prob.dm)
    u_local = PETSc.local_vec(prob.dm)
    f_ext = nothing
    r = nothing
    A = PETSc.PetscMat(prob.dm)
    ksp = nothing
    lambda = nothing
    lambda_local = nothing
    snes = nothing
    try
        zero_local = zeros(T, prob.dofs_per_node * length(_dmda_owned_nodes(prob)))
        if initial_solution === nothing
            _dmda_initialize_transient_solution!(u, prob, zero_local)
        else
            _dmda_initialize_transient_solution!(u, prob, initial_solution)
        end
        f_ext = _dmda_build_rhs(prob, load_case; density, penalty, xmin)
        r = PETSc.global_vec(prob.dm)
        snes_opts = merge(
            (;
                snes_type=String(snes_type),
                snes_rtol=Float64(snes_rtol),
                snes_atol=Float64(snes_atol),
                snes_max_it=Int(snes_max_it),
                ksp_rtol=Float64(get(ksp_opts, :ksp_rtol, 1.0e-8)),
                ksp_type=String(get(ksp_opts, :ksp_type, "gmres")),
                pc_type=String(get(ksp_opts, :pc_type, "jacobi")),
            ),
            (; options...),
        )
        snes = PETSc.SNES(
            pc, comm; prefix=String(petsc_prefix), options_at=:construction, snes_opts...
        )
        function residual_cb!(fx, _snes, x)
            _dmda_nonlinear_residual!(fx, prob, x, u_local, f_ext, density, penalty, xmin)
            return nothing
        end
        function jacobian_cb!(J, _snes, x)
            _dmda_nonlinear_tangent!(J, prob, x, u_local, density, penalty, xmin)
            return nothing
        end
        PETSc.set_function!(residual_cb!, snes, r)
        PETSc.set_snes_jacobian!(jacobian_cb!, snes, A)
        PETSc.solve!(u, snes)
        _dmda_nonlinear_tangent!(A, prob, u, u_local, density, penalty, xmin)
        ksp = PETSc.KSP(A; ksp_opts...)
        lambda = PETSc.global_vec(prob.dm)
        lambda_local = PETSc.local_vec(prob.dm)
        PETSc.solve!(lambda, ksp, f_ext)
        PETSc.global_to_local!(u_local, prob.dm, u)
        PETSc.global_to_local!(lambda_local, prob.dm, lambda)
        corners = _corner_offsets(Val(D))
        ndof = prob.dofs_per_node
        _, dpx_drho = _dmda_nonlinear_terms(prob, density, penalty, xmin)
        grad = zeros(T, length(prob.density))
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, ndof)
            PETSc.with_local_array!(lambda_local; read=true, write=false) do larr
                lg = PETSc.reshape_local_array(larr, prob.dm, ndof)
                for (e, cell) in enumerate(prob.owned_cells)
                    ue = Vector{T}(undef, length(corners) * D)
                    λe = Vector{T}(undef, length(corners) * D)
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:D
                            idx = (a - 1) * D + comp
                            ue[idx] = ug[comp, node...]
                            λe[idx] = lg[comp, node...]
                        end
                    end
                    re0, _ = _q1_stvk_element(
                        T, Val(D), prob.sizes, prob.E, prob.nu, ue; need_tangent=false
                    )
                    body = prob.cell_body_loads[e]
                    dC_ds = dot(ue, body) + dot(λe, body) - dot(λe, re0)
                    grad[e] = dC_ds * dpx_drho[e]
                end
            end
        end
        compliance = Float64(PETSc.dot(f_ext, u))
        volume = MPI.Allreduce(sum(density), +, comm) / T(prod(prob.nels))
        solution = _dmda_local_solution(prob, u, u_local)
        residual_norm = Float64(norm(r))
        return (;
            solution,
            compliance,
            gradient=grad,
            volume_fraction=volume,
            iterations=Int(PETSc.iteration_number(snes)),
            converged_reason=PETSc.converged_reason(snes),
            residual_norm,
        )
    finally
        snes === nothing || PETSc.destroy!(snes)
        lambda_local === nothing || PETSc.destroy!(lambda_local)
        lambda === nothing || PETSc.destroy!(lambda)
        ksp === nothing || PETSc.destroy!(ksp)
        A === nothing || PETSc.destroy!(A)
        r === nothing || PETSc.destroy!(r)
        f_ext === nothing || PETSc.destroy!(f_ext)
        PETSc.destroy!(u_local)
        PETSc.destroy!(u)
    end
end
