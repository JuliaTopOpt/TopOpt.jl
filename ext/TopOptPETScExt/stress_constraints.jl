function _petsc_von_mises_and_gradient(stress::AbstractMatrix{T}) where {T}
    D = size(stress, 1)
    g = zeros(T, D, D)
    if D == 2
        sx, sy, sxy = stress[1, 1], stress[2, 2], stress[1, 2]
        vm = sqrt(sx^2 - sx * sy + sy^2 + T(3) * sxy^2)
        if vm > zero(T)
            g[1, 1] = (T(2) * sx - sy) / (T(2) * vm)
            g[2, 2] = (T(2) * sy - sx) / (T(2) * vm)
            g[1, 2] = T(3) * sxy / vm
        end
        return vm, g
    end
    sx, sy, sz = stress[1, 1], stress[2, 2], stress[3, 3]
    sxy, syz, szx = stress[1, 2], stress[2, 3], stress[3, 1]
    vm = sqrt(
        T(0.5) * ((sx - sy)^2 + (sy - sz)^2 + (sz - sx)^2) + T(3) * (sxy^2 + syz^2 + szx^2)
    )
    if vm > zero(T)
        g[1, 1] = (T(2) * sx - sy - sz) / (T(2) * vm)
        g[2, 2] = (T(2) * sy - sx - sz) / (T(2) * vm)
        g[3, 3] = (T(2) * sz - sx - sy) / (T(2) * vm)
        g[1, 2] = T(3) * sxy / vm
        g[2, 3] = T(3) * syz / vm
        g[3, 1] = T(3) * szx / vm
    end
    return vm, g
end

function _petsc_stress_weights(
    vm_local::AbstractVector{T},
    comm;
    aggregation::Symbol=:pnorm,
    p::Real=8.0,
    normalize::Bool=true,
    gamma::Real=12.0,
) where {T}
    nlocal = length(vm_local)
    if aggregation === :pnorm
        pp = convert(T, p)
        (isfinite(pp) && pp >= one(T)) ||
            throw(ArgumentError("pnorm exponent must be finite and at least 1, got $p."))
        local_sum = sum(x -> x^pp, vm_local; init=zero(T))
        global_sum = MPI.Allreduce(local_sum, +, comm)
        total_cells = MPI.Allreduce(nlocal, +, comm)
        raw = global_sum > zero(T) ? global_sum^(inv(pp)) : zero(T)
        scale = if normalize && total_cells > 0
            T(total_cells)^(inv(pp))
        else
            one(T)
        end
        measure = raw / scale
        weights = zeros(T, nlocal)
        if global_sum > zero(T)
            # d(raw)/d(vm_e) = raw^(1-p) * vm_e^(p-1)
            pref = raw^(one(T) - pp) / scale
            for i in eachindex(weights)
                x = vm_local[i]
                weights[i] = x > zero(T) ? pref * x^(pp - one(T)) : zero(T)
            end
        end
        return measure, weights
    elseif aggregation === :ks
        gg = convert(T, gamma)
        (isfinite(gg) && gg > zero(T)) ||
            throw(ArgumentError("KS gamma must be finite and positive, got $gamma."))
        local_max = isempty(vm_local) ? T(-Inf) : maximum(vm_local)
        mx = MPI.Allreduce(local_max, max, comm)
        isfinite(mx) || return zero(T), zeros(T, nlocal)
        local_shift = sum(x -> exp(gg * (x - mx)), vm_local; init=zero(T))
        global_shift = MPI.Allreduce(local_shift, +, comm)
        measure = mx + log(global_shift) / gg
        weights = [exp(gg * (vm_local[i] - mx)) / global_shift for i in eachindex(vm_local)]
        return measure, weights
    end
    return throw(
        ArgumentError("stress aggregation must be :pnorm or :ks, got $(repr(aggregation)).")
    )
end

function _dmda_stress_operator(
    prob::PETScDMDAProblem{T,D,P}; penalty::Real, xmin::Real, density
) where {T,D,P}
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    nloc = nb * D
    Mstress = zeros(T, D * D, nloc)
    for k in 1:nloc
        ek = zeros(T, nloc)
        ek[k] = one(T)
        S0 = _q1_elasticity_stress_average(T, Val(D), prob.sizes, prob.E, prob.nu, ek)
        Mstress[:, k] = vec(S0)
    end
    p = convert(T, penalty)
    xm = convert(T, xmin)
    factors = T[
        xm + (one(T) - xm) * max(convert(T, density[e]), xm)^p for
        e in eachindex(prob.density)
    ]
    dpx = T[
        p * (one(T) - xm) * max(convert(T, density[e]), xm)^(p - one(T)) for
        e in eachindex(prob.density)
    ]
    return Mstress, factors, dpx
end

function _dmplex_cell_stress_operator(
    cv, coords, ::Type{T}, ::Val{D}, ndof_node::Int, E::T, nu::T
) where {T,D}
    λ = E * nu / ((one(T) + nu) * (one(T) - T(2) * nu))
    μ = E / (T(2) * (one(T) + nu))
    nbase = Ferrite.getnbasefunctions(cv)
    nloc = nbase * ndof_node
    nqp = Ferrite.getnquadpoints(cv)
    M = zeros(T, D * D, nloc)
    for qp in 1:nqp
        for a in 1:nbase
            ∇N = Ferrite.shape_gradient(cv, qp, a)
            for comp in 1:ndof_node
                idx = (a - 1) * ndof_node + comp
                tr = convert(T, ∇N[comp])
                for i in 1:D, j in 1:D
                    εij =
                        T(0.5) * (
                            (i == comp ? convert(T, ∇N[j]) : zero(T)) +
                            (j == comp ? convert(T, ∇N[i]) : zero(T))
                        )
                    σij = λ * tr * (i == j ? one(T) : zero(T)) + T(2) * μ * εij
                    M[(j - 1) * D + i, idx] += σij / T(nqp)
                end
            end
        end
    end
    return M
end

"""
    petsc_dmda_stress_constraint(prob; density=prob.density, penalty=3.0,
        xmin=1e-3, load_case=1, solution=nothing, aggregation=:pnorm,
        p=8.0, normalize=true, gamma=12.0, ksp_opts=...)

Evaluate a global von Mises stress measure and its local owned-cell density
gradient for a structural `PETScDMDAProblem` by solving the tangent adjoint
system. `aggregation=:pnorm` uses the p-norm of local average von Mises stress
(optionally normalized by `N^(1/p)`), and `aggregation=:ks` uses a
Kreisselmeier-Steinhauser log-sum-exp approximation with parameter `gamma`.
The result contains `measure`, `gradient`, local `von_mises`, cell `stress`
matrices, and the solution used for evaluation.
"""
function petsc_dmda_stress_constraint(
    prob::PETScDMDAProblem{T,D,P};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
    solution=nothing,
    aggregation::Symbol=:pnorm,
    p::Real=8.0,
    normalize::Bool=true,
    gamma::Real=12.0,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
) where {T,D,P}
    prob.active ||
        throw(ArgumentError("PETScDMDAProblem has been destroyed; rebuild it first."))
    P === LinearElasticity || throw(
        ArgumentError(
            "petsc_dmda_stress_constraint requires a structural PETScDMDAProblem."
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
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    nloc = nb * D
    Mstress, factors, dpx = _dmda_stress_operator(prob; penalty, xmin, density)
    K = PETSc.PetscMat(prob.dm)
    u = PETSc.global_vec(prob.dm)
    u_local = PETSc.local_vec(prob.dm)
    f = nothing
    rhs_adj = nothing
    gvec = nothing
    g_local = nothing
    lambda = nothing
    lambda_local = nothing
    ksp = nothing
    try
        _dmda_assemble_matrix!(prob, K; density, penalty, xmin)
        ksp = PETSc.KSP(K; ksp_opts...)
        local_solution = if solution === nothing
            f = _dmda_build_rhs(prob, load_case; density, penalty, xmin)
            PETSc.solve!(u, ksp, f)
            PETSc.global_to_local!(u_local, prob.dm, u)
            _dmda_local_solution(prob, u, u_local)
        else
            length(solution) == prob.dofs_per_node * length(_dmda_owned_nodes(prob)) ||
                throw(
                    DimensionMismatch(
                        "solution has length $(length(solution)); expected $(prob.dofs_per_node * length(_dmda_owned_nodes(prob))) local entries.",
                    ),
                )
            _dmda_initialize_transient_solution!(u, prob, solution)
            PETSc.global_to_local!(u_local, prob.dm, u)
            Vector{T}(solution)
        end
        nlocal = length(prob.owned_cells)
        vm = Vector{T}(undef, nlocal)
        stress = Vector{Matrix{T}}(undef, nlocal)
        g_local = PETSc.local_vec(prob.dm)
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, prob.dofs_per_node)
            PETSc.with_local_array!(g_local; read=false, write=true) do garr
                fill!(garr, zero(T))
                gg = PETSc.reshape_local_array(garr, prob.dm, prob.dofs_per_node)
                for (e, cell) in enumerate(prob.owned_cells)
                    ue = Vector{T}(undef, nloc)
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:D
                            ue[(a - 1) * D + comp] = ug[comp, node...]
                        end
                    end
                    σ0 = reshape(Mstress * ue, D, D)
                    σ = factors[e] .* σ0
                    vm_e, _ = _petsc_von_mises_and_gradient(σ)
                    vm[e] = vm_e
                    stress[e] = σ
                end
            end
        end
        measure, weights = _petsc_stress_weights(
            vm, prob.comm; aggregation, p, normalize, gamma
        )
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, prob.dofs_per_node)
            PETSc.with_local_array!(g_local; read=false, write=true) do garr
                gg = PETSc.reshape_local_array(garr, prob.dm, prob.dofs_per_node)
                for (e, cell) in enumerate(prob.owned_cells)
                    weights[e] == zero(T) && continue
                    ue = Vector{T}(undef, nloc)
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:D
                            ue[(a - 1) * D + comp] = ug[comp, node...]
                        end
                    end
                    σ0 = reshape(Mstress * ue, D, D)
                    σ = factors[e] .* σ0
                    _, gσ = _petsc_von_mises_and_gradient(σ)
                    dvm_due = factors[e] .* (Mstress' * vec(gσ))
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:D
                            prob.fixed_pred(node, comp) && continue
                            idx = (a - 1) * D + comp
                            gg[comp, node...] += weights[e] * dvm_due[idx]
                        end
                    end
                end
            end
        end
        gvec = PETSc.global_vec(prob.dm)
        PETSc.fill!(gvec, zero(T))
        PETSc.local_to_global!(gvec, prob.dm, g_local; mode=PETSc.ADD_VALUES)
        PETSc.assemble!(gvec)
        rhs_adj = PETSc.global_vec(prob.dm)
        PETSc.fill!(rhs_adj, zero(T))
        PETSc.axpy!(-one(T), gvec, rhs_adj)
        lambda = PETSc.global_vec(prob.dm)
        PETSc.solve!(lambda, ksp, rhs_adj)
        lambda_local = PETSc.local_vec(prob.dm)
        PETSc.global_to_local!(lambda_local, prob.dm, lambda)
        grad = zeros(T, nlocal)
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, prob.dofs_per_node)
            PETSc.with_local_array!(lambda_local; read=true, write=false) do larr
                lg = PETSc.reshape_local_array(larr, prob.dm, prob.dofs_per_node)
                for (e, cell) in enumerate(prob.owned_cells)
                    ue = Vector{T}(undef, nloc)
                    λe = Vector{T}(undef, nloc)
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:D
                            idx = (a - 1) * D + comp
                            ue[idx] = ug[comp, node...]
                            λe[idx] = lg[comp, node...]
                        end
                    end
                    σ0 = reshape(Mstress * ue, D, D)
                    σ = factors[e] .* σ0
                    _, gσ = _petsc_von_mises_and_gradient(σ)
                    explicit = weights[e] * dpx[e] * dot(gσ, σ0)
                    adjoint = dpx[e] * dot(λe, prob.Ke0 * ue)
                    body = dpx[e] * dot(λe, prob.cell_body_loads[e])
                    grad[e] = explicit + adjoint - body
                end
            end
        end
        return (;
            measure=Float64(measure),
            gradient=grad,
            von_mises=vm,
            stress,
            solution=local_solution,
            aggregation,
        )
    finally
        lambda_local === nothing || PETSc.destroy!(lambda_local)
        lambda === nothing || PETSc.destroy!(lambda)
        rhs_adj === nothing || PETSc.destroy!(rhs_adj)
        g_local === nothing || PETSc.destroy!(g_local)
        gvec === nothing || PETSc.destroy!(gvec)
        ksp === nothing || PETSc.destroy!(ksp)
        f === nothing || PETSc.destroy!(f)
        PETSc.destroy!(u_local)
        PETSc.destroy!(u)
        PETSc.destroy!(K)
    end
end

"""
    petsc_dmplex_stress_constraint(prob; density=prob.density, penalty=3.0,
        xmin=1e-3, load_case=1, solution=nothing, aggregation=:pnorm,
        p=8.0, normalize=true, gamma=12.0, ksp_opts=...)

Evaluate the distributed von Mises stress measure and local owned-cell density
gradient on a structural `PETScDMPlexProblem` using the consistent tangent
adjoint.
"""
function petsc_dmplex_stress_constraint(
    prob::PETScDMPlexProblem{T,D};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
    solution=nothing,
    aggregation::Symbol=:pnorm,
    p::Real=8.0,
    normalize::Bool=true,
    gamma::Real=12.0,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    prob.penalize_load || throw(
        ArgumentError(
            "petsc_dmplex_stress_constraint requires a structural PETScDMPlexProblem."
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
    pc = prob.petsclib
    pval = convert(T, penalty)
    xm = convert(T, xmin)
    ndof_node = size(prob.elementinfo.metadata.node_dofs, 1)
    grid = prob.problem.ch.dh.grid
    problem = prob.problem
    E = convert(T, TopOpt.TopOptProblems.getE(problem))
    nu = convert(T, TopOpt.TopOptProblems.getν(problem))
    cv = deepcopy(prob.elementinfo.cellvalues)
    nlocal = length(prob.local_cell_ids)
    Mstress = Vector{Matrix{T}}(undef, nlocal)
    for (k, cellid) in enumerate(prob.local_cell_ids)
        cell = Ferrite.getcells(grid, cellid)
        coords = zeros(Ferrite.Vec{D,T}, length(cell.nodes))
        Ferrite.getcoordinates!(coords, grid, cellid)
        Ferrite.reinit!(cv, coords)
        Mstress[k] = _dmplex_cell_stress_operator(cv, coords, T, Val(D), ndof_node, E, nu)
    end
    factors = Vector{T}(undef, nlocal)
    dpx = Vector{T}(undef, nlocal)
    for k in 1:nlocal
        rho = convert(T, density[k])
        rho_safe = max(rho, xm)
        factors[k] = xm + (one(T) - xm) * rho_safe^pval
        dpx[k] = pval * (one(T) - xm) * rho_safe^(pval - one(T))
    end
    K = PETSc.PetscMat(prob.dm)
    u = nothing
    u_local = nothing
    rhs = nothing
    rhs_adj = nothing
    gvec = nothing
    g_local = nothing
    lambda = nothing
    lambda_local = nothing
    ksp = nothing
    try
        _dmplex_assemble_matrix!(prob, K; density, penalty, xmin)
        ksp = PETSc.KSP(K; ksp_opts...)
        local_solution = if solution === nothing
            rhs = _dmplex_build_rhs(prob; case_index=load_case, density, penalty, xmin)
            u = PETSc.global_vec(prob.dm)
            PETSc.solve!(u, ksp, rhs)
            u_local = PETSc.local_vec(prob.dm)
            PETSc.global_to_local!(u_local, prob.dm, u)
            _dmplex_local_solution(prob, u_local)
        else
            u, u_local = _dmplex_solution_to_ghosted_vec(prob, solution)
            Vector{T}(solution)
        end
        cell_dofs = prob.elementinfo.metadata.cell_dofs
        vm = Vector{T}(undef, nlocal)
        stress = Vector{Matrix{T}}(undef, nlocal)
        g_local = PETSc.local_vec(prob.dm)
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            PETSc.with_local_array!(g_local; read=false, write=true) do garr
                fill!(garr, zero(T))
                for (k, cellid) in enumerate(prob.local_cell_ids)
                    sdofs = cell_dofs[:, cellid]
                    ue = Vector{T}(undef, length(sdofs))
                    for a in eachindex(sdofs)
                        lidx = prob.serial_to_local[sdofs[a]]
                        lidx >= 0 || throw(
                            ArgumentError(
                                "Serial DOF $(sdofs[a]) of cell $cellid is not mapped to the DMPlex local section.",
                            ),
                        )
                        ue[a] = uarr[lidx + 1]
                    end
                    σ0 = reshape(Mstress[k] * ue, D, D)
                    σ = factors[k] .* σ0
                    vm_k, _ = _petsc_von_mises_and_gradient(σ)
                    vm[k] = vm_k
                    stress[k] = σ
                end
            end
        end
        measure, weights = _petsc_stress_weights(
            vm, prob.comm; aggregation, p, normalize, gamma
        )
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            PETSc.with_local_array!(g_local; read=false, write=true) do garr
                for (k, cellid) in enumerate(prob.local_cell_ids)
                    weights[k] == zero(T) && continue
                    sdofs = cell_dofs[:, cellid]
                    ue = Vector{T}(undef, length(sdofs))
                    for a in eachindex(sdofs)
                        lidx = prob.serial_to_local[sdofs[a]]
                        lidx >= 0 || throw(
                            ArgumentError(
                                "Serial DOF $(sdofs[a]) of cell $cellid is not mapped to the DMPlex local section.",
                            ),
                        )
                        ue[a] = uarr[lidx + 1]
                    end
                    σ0 = reshape(Mstress[k] * ue, D, D)
                    σ = factors[k] .* σ0
                    _, gσ = _petsc_von_mises_and_gradient(σ)
                    dvm_due = factors[k] .* (Mstress[k]' * vec(gσ))
                    for a in eachindex(sdofs)
                        prob.fixed_mask[sdofs[a]] && continue
                        lidx = prob.serial_to_local[sdofs[a]]
                        lidx >= 0 || throw(
                            ArgumentError(
                                "Serial DOF $(sdofs[a]) of cell $cellid is not mapped to the DMPlex local section.",
                            ),
                        )
                        garr[lidx + 1] += weights[k] * dvm_due[a]
                    end
                end
            end
        end
        gvec = PETSc.global_vec(prob.dm)
        PETSc.fill!(gvec, zero(T))
        PETSc.local_to_global!(gvec, prob.dm, g_local; mode=PETSc.ADD_VALUES)
        PETSc.assemble!(gvec)
        rhs_adj = PETSc.global_vec(prob.dm)
        PETSc.fill!(rhs_adj, zero(T))
        PETSc.axpy!(-one(T), gvec, rhs_adj)
        lambda = PETSc.global_vec(prob.dm)
        PETSc.solve!(lambda, ksp, rhs_adj)
        lambda_local = PETSc.local_vec(prob.dm)
        PETSc.global_to_local!(lambda_local, prob.dm, lambda)
        grad = zeros(T, nlocal)
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            PETSc.with_local_array!(lambda_local; read=true, write=false) do larr
                for (k, cellid) in enumerate(prob.local_cell_ids)
                    sdofs = cell_dofs[:, cellid]
                    ue = Vector{T}(undef, length(sdofs))
                    λe = Vector{T}(undef, length(sdofs))
                    for a in eachindex(sdofs)
                        lidx = prob.serial_to_local[sdofs[a]]
                        lidx >= 0 || throw(
                            ArgumentError(
                                "Serial DOF $(sdofs[a]) of cell $cellid is not mapped to the DMPlex local section.",
                            ),
                        )
                        ue[a] = uarr[lidx + 1]
                        λe[a] = larr[lidx + 1]
                    end
                    σ0 = reshape(Mstress[k] * ue, D, D)
                    σ = factors[k] .* σ0
                    _, gσ = _petsc_von_mises_and_gradient(σ)
                    explicit = weights[k] * dpx[k] * dot(gσ, σ0)
                    Ke = TopOpt.TopOptProblems.rawmatrix(prob.elementinfo.Kes[cellid])
                    Ke_data = Ke isa Symmetric ? Ke.data : Ke
                    adjoint = dpx[k] * dot(λe, Ke_data * ue)
                    body = dpx[k] * dot(λe, prob.cell_body_loads[k])
                    grad[k] = explicit + adjoint - body
                end
            end
        end
        return (;
            measure=Float64(measure),
            gradient=grad,
            von_mises=vm,
            stress,
            cell_ids=copy(prob.local_cell_ids),
            solution=local_solution,
            aggregation,
        )
    finally
        lambda_local === nothing || PETSc.destroy!(lambda_local)
        lambda === nothing || PETSc.destroy!(lambda)
        rhs_adj === nothing || PETSc.destroy!(rhs_adj)
        g_local === nothing || PETSc.destroy!(g_local)
        gvec === nothing || PETSc.destroy!(gvec)
        ksp === nothing || PETSc.destroy!(ksp)
        rhs === nothing || PETSc.destroy!(rhs)
        u_local === nothing || PETSc.destroy!(u_local)
        u === nothing || PETSc.destroy!(u)
        PETSc.destroy!(K)
    end
end

function petsc_stress_constraint(prob::PETScDMDAProblem; kwargs...)
    return petsc_dmda_stress_constraint(prob; kwargs...)
end

function petsc_stress_constraint(prob::PETScDMPlexProblem; kwargs...)
    return petsc_dmplex_stress_constraint(prob; kwargs...)
end
