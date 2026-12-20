function _dmplex_stvk_element(
    ::Type{T}, ::Val{D}, cv, ue::AbstractVector{T}, E::T, nu::T; need_tangent::Bool=true
) where {T,D}
    λ = E * nu / ((one(T) + nu) * (one(T) - T(2) * nu))
    μ = E / (T(2) * (one(T) + nu))
    nb = Ferrite.getnbasefunctions(cv)
    nloc = nb * D
    re = zeros(T, nloc)
    Ke = need_tangent ? zeros(T, nloc, nloc) : zeros(T, 0, 0)
    grads = [zeros(T, D) for _ in 1:nb]
    for qp in 1:Ferrite.getnquadpoints(cv)
        dV = convert(T, Ferrite.getdetJdV(cv, qp))
        for a in 1:nb
            g = Ferrite.shape_gradient(cv, qp, a)
            for j in 1:D
                grads[a][j] = convert(T, g[j])
            end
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
                re[(a - 1) * D + i] += P[i, j] * grads[a][j] * dV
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
                    Ke[row, col] += sum(dP[i, j] * grads[a][j] for j in 1:D) * dV
                end
            end
        end
    end
    return re, Ke
end

function _dmplex_nonlinear_terms(
    prob::PETScDMPlexProblem{T,D}, density, penalty::Real, xmin::Real
) where {T,D}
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

function _dmplex_cell_ue(prob, u_local, cellid::Int, sdofs::AbstractVector{<:Integer})
    nloc = length(sdofs)
    ue = Vector{eltype(prob.density)}(undef, nloc)
    PETSc.with_local_array!(u_local; read=true, write=false) do arr
        for (i, sdof) in enumerate(sdofs)
            lidx = prob.serial_to_local[sdof]
            lidx >= 0 || throw(
                ArgumentError(
                    "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex local section.",
                ),
            )
            ue[i] = convert(eltype(prob.density), arr[lidx + 1])
        end
    end
    return ue
end

function _dmplex_nonlinear_residual!(
    r, prob::PETScDMPlexProblem{T,D}, x, u_local, f_ext, density, penalty::Real, xmin::Real
) where {T,D}
    factors, _ = _dmplex_nonlinear_terms(prob, density, penalty, xmin)
    grid = prob.problem.ch.dh.grid
    cv = deepcopy(prob.elementinfo.cellvalues)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    E = convert(T, TopOpt.TopOptProblems.getE(prob.problem))
    nu = convert(T, TopOpt.TopOptProblems.getν(prob.problem))
    PETSc.global_to_local!(u_local, prob.dm, x)
    r_local = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(r_local; read=false, write=true) do barr
            return fill!(barr, zero(T))
        end
        for (e, cellid) in enumerate(prob.local_cell_ids)
            cell = Ferrite.getcells(grid, cellid)
            coords = zeros(Ferrite.Vec{D,T}, length(cell.nodes))
            Ferrite.getcoordinates!(coords, grid, cellid)
            Ferrite.reinit!(cv, coords)
            sdofs = cell_dofs[:, cellid]
            ue = _dmplex_cell_ue(prob, u_local, cellid, sdofs)
            re0, _ = _dmplex_stvk_element(T, Val(D), cv, ue, E, nu; need_tangent=false)
            factor = factors[e]
            PETSc.with_local_array!(r_local; read=false, write=true) do barr
                for (i, sdof) in enumerate(sdofs)
                    lidx = prob.serial_to_local[sdof]
                    lidx >= 0 || throw(
                        ArgumentError(
                            "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex local section.",
                        ),
                    )
                    barr[lidx + 1] += factor * re0[i]
                end
                return nothing
            end
        end
        PETSc.fill!(r, zero(T))
        PETSc.local_to_global!(r, prob.dm, r_local; mode=PETSc.ADD_VALUES)
        PETSc.axpy!(-one(T), f_ext, r)
        PETSc.assemble!(r)
        rows = Int[]
        vals = T[]
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            for (i, node) in enumerate(prob.local_vertex_nodes)
                prob.local_vertex_owned[i] || continue
                for comp in 1:size(prob.elementinfo.metadata.node_dofs, 1)
                    sdof = Int(prob.elementinfo.metadata.node_dofs[comp, node])
                    prob.fixed_mask[sdof] || continue
                    lidx = prob.serial_to_local[sdof]
                    lidx >= 0 || throw(
                        ArgumentError(
                            "Serial DOF $sdof of node $node is not mapped to the DMPlex local section.",
                        ),
                    )
                    push!(rows, prob.serial_to_global[sdof])
                    push!(vals, convert(T, uarr[lidx + 1]))
                end
            end
        end
        if !isempty(rows)
            PetscInt = PETSc.inttype(prob.petsclib)
            _DMPLEX_LIB.VecSetValues(
                prob.petsclib,
                r,
                PetscInt(length(rows)),
                PetscInt.(rows),
                vals,
                _DMPLEX_LIB.INSERT_VALUES,
            )
        end
        PETSc.assemble!(r)
        return r
    finally
        PETSc.destroy!(r_local)
    end
end

function _dmplex_nonlinear_tangent!(
    A, prob::PETScDMPlexProblem{T,D}, x, u_local, density, penalty::Real, xmin::Real
) where {T,D}
    factors, _ = _dmplex_nonlinear_terms(prob, density, penalty, xmin)
    grid = prob.problem.ch.dh.grid
    cv = deepcopy(prob.elementinfo.cellvalues)
    cell_dofs = prob.elementinfo.metadata.cell_dofs
    E = convert(T, TopOpt.TopOptProblems.getE(prob.problem))
    nu = convert(T, TopOpt.TopOptProblems.getν(prob.problem))
    PETSc.global_to_local!(u_local, prob.dm, x)
    PETSc.fill!(A, zero(T))
    for (e, cellid) in enumerate(prob.local_cell_ids)
        cell = Ferrite.getcells(grid, cellid)
        coords = zeros(Ferrite.Vec{D,T}, length(cell.nodes))
        Ferrite.getcoordinates!(coords, grid, cellid)
        Ferrite.reinit!(cv, coords)
        sdofs = cell_dofs[:, cellid]
        ue = _dmplex_cell_ue(prob, u_local, cellid, sdofs)
        _, Ke0 = _dmplex_stvk_element(T, Val(D), cv, ue, E, nu; need_tangent=true)
        Ke = factors[e] .* Ke0
        mask = [prob.fixed_mask[sdof] for sdof in sdofs]
        if any(mask)
            for i in eachindex(mask), j in eachindex(mask)
                if mask[i] || mask[j]
                    Ke[i, j] = zero(T)
                end
            end
        end
        rows = Int[prob.serial_to_global[sdof] for sdof in sdofs]
        all(row -> row >= 0, rows) ||
            throw(ArgumentError("Missing PETSc global row for a cell DOF."))
        PETSc.set_values!(A, rows, rows, Ke; mode=_DMPLEX_LIB.ADD_VALUES)
    end
    for row in prob.owned_fixed_rows
        PETSc.set_values!(A, [row], [row], fill(one(T), 1, 1); mode=_DMPLEX_LIB.ADD_VALUES)
    end
    PETSc.assemble!(A)
    return A
end

function _dmplex_nonlinear_load_terms(
    prob::PETScDMPlexProblem{T,D}, cellid::Int, k::Int
) where {T,D}
    sdofs = prob.elementinfo.metadata.cell_dofs[:, cellid]
    n_e = length(sdofs)
    fpen = zeros(T, n_e)
    prob.penalize_load || return fpen
    body = prob.cell_body_loads[k]
    fes = prob.load_matrix === nothing ? prob.elementinfo.fes[cellid] : nothing
    for i in 1:n_e
        prob.fixed_mask[sdofs[i]] && continue
        value = zero(T)
        fes !== nothing && i <= length(fes) && (value += convert(T, fes[i]))
        i <= length(body) && (value += convert(T, body[i]))
        fpen[i] = value
    end
    return fpen
end

"""
    petsc_dmplex_nonlinear_elasticity(prob; density=prob.density, penalty=3.0,
        xmin=1e-3, load_case=1, ksp_opts=...,
        snes_type="newtonls", snes_rtol=1e-9, snes_atol=1e-11,
        snes_max_it=30, initial_solution=nothing, petsc_prefix="",
        options...)

Solve distributed finite-strain St. Venant-Kirchhoff elasticity on a structural
`PETScDMPlexProblem` with PETSc SNES. Element residuals and consistent tangents
are assembled from Ferrite Q1 shape gradients for unstructured 2D/3D cells.
Homogeneous fixed displacement components are enforced through fixed-row
equations. Returns local owned-node `solution`, `compliance`, local
owned-cell `gradient`, `volume_fraction`, `iterations`, `converged_reason`, and
`residual_norm`.
"""
function petsc_dmplex_nonlinear_elasticity(
    prob::PETScDMPlexProblem{T,D};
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
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    prob.penalize_load || throw(
        ArgumentError(
            "petsc_dmplex_nonlinear_elasticity requires a structural PETScDMPlexProblem.",
        ),
    )
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    ncases = _dmplex_load_case_count(prob)
    1 <= load_case <= ncases ||
        throw(ArgumentError("load_case $load_case is outside 1:$ncases."))
    (isfinite(snes_rtol) && isfinite(snes_atol) && snes_rtol >= 0 && snes_atol >= 0) ||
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
        if initial_solution === nothing
            PETSc.fill!(u, zero(T))
        else
            u_init, u_init_local = _dmplex_solution_to_ghosted_vec(prob, initial_solution)
            try
                PETSc.copyto!(u, u_init)
            finally
                PETSc.destroy!(u_init_local)
                PETSc.destroy!(u_init)
            end
        end
        f_ext = _dmplex_build_rhs(prob; case_index=load_case, density, penalty, xmin)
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
            _dmplex_nonlinear_residual!(fx, prob, x, u_local, f_ext, density, penalty, xmin)
            return nothing
        end
        function jacobian_cb!(J, _snes, x)
            _dmplex_nonlinear_tangent!(J, prob, x, u_local, density, penalty, xmin)
            return nothing
        end
        PETSc.set_function!(residual_cb!, snes, r)
        PETSc.set_snes_jacobian!(jacobian_cb!, snes, A)
        PETSc.solve!(u, snes)
        _dmplex_nonlinear_tangent!(A, prob, u, u_local, density, penalty, xmin)
        ksp = PETSc.KSP(A; ksp_opts...)
        lambda = PETSc.global_vec(prob.dm)
        lambda_local = PETSc.local_vec(prob.dm)
        PETSc.solve!(lambda, ksp, f_ext)
        PETSc.global_to_local!(u_local, prob.dm, u)
        PETSc.global_to_local!(lambda_local, prob.dm, lambda)
        cell_dofs = prob.elementinfo.metadata.cell_dofs
        grid = prob.problem.ch.dh.grid
        cv = deepcopy(prob.elementinfo.cellvalues)
        E = convert(T, TopOpt.TopOptProblems.getE(prob.problem))
        nu = convert(T, TopOpt.TopOptProblems.getν(prob.problem))
        _, dpx_drho = _dmplex_nonlinear_terms(prob, density, penalty, xmin)
        grad = zeros(T, length(prob.density))
        for (e, cellid) in enumerate(prob.local_cell_ids)
            cell = Ferrite.getcells(grid, cellid)
            coords = zeros(Ferrite.Vec{D,T}, length(cell.nodes))
            Ferrite.getcoordinates!(coords, grid, cellid)
            Ferrite.reinit!(cv, coords)
            sdofs = cell_dofs[:, cellid]
            n_e = length(sdofs)
            ue = zeros(T, n_e)
            λe = zeros(T, n_e)
            PETSc.with_local_array!(u_local; read=true, write=false) do uarr
                PETSc.with_local_array!(lambda_local; read=true, write=false) do larr
                    for (i, sdof) in enumerate(sdofs)
                        lidx = prob.serial_to_local[sdof]
                        lidx >= 0 || throw(
                            ArgumentError(
                                "Serial DOF $sdof of cell $cellid is not mapped to the DMPlex local section.",
                            ),
                        )
                        ue[i] = convert(T, uarr[lidx + 1])
                        λe[i] = convert(T, larr[lidx + 1])
                    end
                    return nothing
                end
            end
            re0, _ = _dmplex_stvk_element(T, Val(D), cv, ue, E, nu; need_tangent=false)
            fpen = _dmplex_nonlinear_load_terms(prob, cellid, e)
            dC_ds = dot(ue, fpen) + dot(λe, fpen) - dot(λe, re0)
            grad[e] = dC_ds * dpx_drho[e]
        end
        compliance = Float64(PETSc.dot(f_ext, u))
        volume = MPI.Allreduce(sum(density), +, comm) / T(prob.total_cells)
        solution = _dmplex_local_solution(prob, u_local)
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
