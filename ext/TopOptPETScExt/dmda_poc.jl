function _corner_offsets(::Val{2})
    return ((0, 0), (1, 0), (0, 1), (1, 1))
end
function _corner_offsets(::Val{3})
    return (
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    )
end

function _global_point_index(coords::NTuple{D,Int}, nodes::NTuple{D,Int}) where {D}
    idx = 0
    stride = 1
    for d in 1:D
        idx += (coords[d] - 1) * stride
        stride *= nodes[d]
    end
    return idx
end

function _q1_elasticity_stiffness(
    ::Type{T}, ::Val{D}, dims::NTuple{D,T}, E::T, nu::T
) where {T,D}
    λ = E * nu / ((one(T) + nu) * (one(T) - T(2) * nu))
    μ = E / (T(2) * (one(T) + nu))
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    ndof = nb * D
    Ke = zeros(T, ndof, ndof)
    gp = -one(T) / sqrt(T(3))
    signs = [corners[a][d] == 1 ? one(T) : -one(T) for a in 1:nb, d in 1:D]
    for qbits in 0:(2 ^ D - 1)
        ξ = ntuple(d -> (qbits >> (d - 1)) & 1 == 1 ? gp : -gp, Val(D))
        grads = [zeros(T, D) for _ in 1:nb]
        for a in 1:nb, k in 1:D
            val = signs[a, k] / T(2)
            for d in 1:D
                d == k && continue
                val *= (one(T) + signs[a, d] * ξ[d]) / T(2)
            end
            grads[a][k] = (T(2) / dims[k]) * val
        end
        strains = [zeros(T, D, D) for _ in 1:ndof]
        stresses = [zeros(T, D, D) for _ in 1:ndof]
        for a in 1:nb, α in 1:D
            idx = (a - 1) * D + α
            Ea = zeros(T, D, D)
            for i in 1:D, j in 1:D
                Ea[i, j] =
                    T(0.5) *
                    ((i == α ? grads[a][j] : zero(T)) + (j == α ? grads[a][i] : zero(T)))
            end
            tr = zero(T)
            for i in 1:D
                tr += Ea[i, i]
            end
            S = zeros(T, D, D)
            for i in 1:D, j in 1:D
                S[i, j] = λ * tr * (i == j ? one(T) : zero(T)) + T(2) * μ * Ea[i, j]
            end
            strains[idx] = Ea
            stresses[idx] = S
        end
        detJ = prod(dims) / T(2)^D
        for k1 in 1:ndof, k2 in 1:ndof
            s = zero(T)
            for i in 1:D, j in 1:D
                s += strains[k1][i, j] * stresses[k2][i, j]
            end
            Ke[k1, k2] += detJ * s
        end
    end
    return Ke
end

"""
    PETScDMDAProblem(nels, sizes, E, nu; comm=MPI.COMM_WORLD, force=1.0)

Proof-of-concept distributed linear-elasticity problem on a structured Q1
quadrilateral/hexahedral grid using PETSc `DMDA`.

The mesh is a uniform rectangular cantilever: all displacement components are
fixed on the left face and a downward point force is applied at the right-face
midpoint. Each rank owns a block of cells (associated with its owned DMDA
nodes), stores one local design density per owned cell, and assembles/solves on
PETSc global vectors and matrices.
"""
struct PETScDMDAProblem{T,D}
    nels::NTuple{D,Int}
    sizes::NTuple{D,T}
    E::T
    nu::T
    petsclib::Any
    comm::Any
    dm::Any
    dm_cells::Any
    nodes::NTuple{D,Int}
    owned_cells::Vector{CartesianIndex{D}}
    cell_dofs::Vector{Vector{Int}}
    cell_stencils::Vector{Vector{PETSc.MatStencil}}
    cell_masks::Vector{BitVector}
    fixed_dofs_owned::Vector{Int}
    fixed_stencils::Vector{PETSc.MatStencil}
    load_node::NTuple{D,Int}
    load_comp::Int
    force::T
    Ke0::Matrix{T}
    density::Vector{T}
end

function PETScDMDAProblem(
    nels::NTuple{D,Int},
    sizes::NTuple{D,Real},
    E::Real,
    nu::Real;
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
    force::Real=1.0,
) where {D}
    D in (2, 3) || throw(
        ArgumentError("PETScDMDAProblem currently supports 2D and 3D grids, got D=$D.")
    )
    nels_t = ntuple(d -> Int(nels[d]), Val(D))
    sizes_t = ntuple(d -> float(sizes[d]), Val(D))
    T = promote_type(typeof(E), typeof(nu), typeof(force), eltype(sizes_t), Float64)
    pc = petsclib === nothing ? _petsc_lib(T) : petsclib
    _ensure_petsc_initialized!(pc)
    sizes_tt = ntuple(d -> convert(T, sizes[d]), Val(D))
    nodes = ntuple(d -> nels_t[d] + 1, Val(D))
    da = PETSc.DMDA(
        pc,
        comm,
        ntuple(_ -> PETSc.DM_BOUNDARY_NONE, Val(D)),
        nodes,
        D;
        stencil_width=1,
        stencil_type=:box,
    )
    da_cells = PETSc.DMDA(
        pc,
        comm,
        ntuple(_ -> PETSc.DM_BOUNDARY_NONE, Val(D)),
        nels_t,
        1;
        stencil_width=1,
        stencil_type=:star,
    )
    own = PETSc.corners(da)
    cell_own = PETSc.corners(da_cells)
    owned_cells = CartesianIndex{D}[]
    if all(d -> cell_own.lower[d] <= cell_own.upper[d], 1:D)
        ranges = ntuple(d -> cell_own.lower[d]:cell_own.upper[d], Val(D))
        for cell in CartesianIndices(ranges)
            push!(owned_cells, cell)
        end
    end
    corners = _corner_offsets(Val(D))
    function _stencil(node::NTuple{D,Int}, comp::Int) where {D}
        if D == 2
            return PETSc.MatStencil(0, node[2] - 1, node[1] - 1, comp - 1)
        else
            return PETSc.MatStencil(node[3] - 1, node[2] - 1, node[1] - 1, comp - 1)
        end
    end
    cell_dofs = Vector{Vector{Int}}(undef, length(owned_cells))
    cell_stencils = Vector{Vector{PETSc.MatStencil}}(undef, length(owned_cells))
    cell_masks = Vector{BitVector}(undef, length(owned_cells))
    for (e, cell) in enumerate(owned_cells)
        dofs = Int[]
        stencils = PETSc.MatStencil[]
        mask = BitVector()
        for off in corners
            node = ntuple(d -> cell[d] + off[d], Val(D))
            point = _global_point_index(node, nodes)
            fixed = node[1] == 1
            for comp in 1:D
                push!(dofs, point * D + (comp - 1))
                push!(stencils, _stencil(node, comp))
                push!(mask, fixed)
            end
        end
        cell_dofs[e] = dofs
        cell_stencils[e] = stencils
        cell_masks[e] = mask
    end
    fixed_dofs_owned = Int[]
    fixed_stencils = PETSc.MatStencil[]
    for node in CartesianIndices(ntuple(d -> own.lower[d]:own.upper[d], Val(D)))
        node[1] == 1 || continue
        coords = Tuple(node)
        point = _global_point_index(ntuple(d -> coords[d], Val(D)), nodes)
        for comp in 1:D
            push!(fixed_dofs_owned, point * D + (comp - 1))
            push!(fixed_stencils, _stencil(ntuple(d -> coords[d], Val(D)), comp))
        end
    end
    load_node = ntuple(d -> if d == 1
        nodes[1]
    elseif d == 2
        nels_t[2] ÷ 2 + 1
    else
        nels_t[3] ÷ 2 + 1
    end, Val(D))
    Ke0 = _q1_elasticity_stiffness(T, Val(D), sizes_tt, convert(T, E), convert(T, nu))
    density = fill(0.5, length(owned_cells))
    return PETScDMDAProblem{T,D}(
        nels_t,
        sizes_tt,
        convert(T, E),
        convert(T, nu),
        pc,
        comm,
        da,
        da_cells,
        nodes,
        owned_cells,
        cell_dofs,
        cell_stencils,
        cell_masks,
        fixed_dofs_owned,
        fixed_stencils,
        load_node,
        2,
        convert(T, force),
        Ke0,
        density,
    )
end

function _dmda_owned_node(own, coords::NTuple{D,Int}) where {D}
    return all(d -> own.lower[d] <= coords[d] <= own.upper[d], 1:D)
end

function _dmda_build_rhs(prob::PETScDMDAProblem{T,D}) where {T,D}
    b = PETSc.global_vec(prob.dm)
    own = PETSc.corners(prob.dm)
    PETSc.with_local_array!(b; read=false) do barr
        fill!(barr, zero(T))
        if _dmda_owned_node(own, prob.load_node)
            arr = PETSc.reshape_local_array(barr, prob.dm, D)
            arr[prob.load_comp, prob.load_node...] = -prob.force
        end
    end
    return b
end

function _dmda_assemble_matrix!(
    prob::PETScDMDAProblem{T,D},
    A;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    PETSc.fill!(A, zero(T))
    for (e, stencils) in enumerate(prob.cell_stencils)
        rho = convert(T, density[e])
        px = xm + (one(T) - xm) * rho^p
        mask = prob.cell_masks[e]
        Ke = px .* prob.Ke0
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

function _dmda_compliance_sensitivity!(
    prob::PETScDMDAProblem{T,D},
    u;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
) where {T,D}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    u_local = PETSc.global_to_local!(PETSc.local_vec(prob.dm), prob.dm, u)
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    ndof = nb * D
    local_obj = zero(T)
    grad = zeros(T, length(prob.owned_cells))
    PETSc.with_local_array!(u_local; write=false) do uarr
        u_ghost = PETSc.reshape_local_array(uarr, prob.dm, D)
        for (e, cell) in enumerate(prob.owned_cells)
            ue = Vector{T}(undef, ndof)
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell[d] + off[d], Val(D))
                for comp in 1:D
                    ue[(a - 1) * D + comp] = u_ghost[comp, node...]
                end
            end
            energy = dot(ue, prob.Ke0 * ue)
            rho = convert(T, density[e])
            rho_safe = max(rho, xm)
            px = xm + (one(T) - xm) * rho_safe^p
            dpx = p * (one(T) - xm) * rho_safe^(p - one(T))
            local_obj += px * energy
            grad[e] = -dpx * energy
        end
    end
    PETSc.destroy!(u_local)
    return local_obj, grad
end

function _dmda_forward(
    prob::PETScDMDAProblem{T,D};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
) where {T,D}
    A = PETSc.PetscMat(prob.dm)
    b = _dmda_build_rhs(prob)
    u = similar(b)
    ksp = nothing
    try
        _dmda_assemble_matrix!(prob, A; density, penalty, xmin)
        ksp = PETSc.KSP(A; ksp_opts...)
        PETSc.solve!(u, ksp, b)
        local_obj, grad = _dmda_compliance_sensitivity!(prob, u; density, penalty, xmin)
        g_obj = MPI.Allreduce(local_obj, +, prob.comm)
        g_vol = MPI.Allreduce(sum(density), +, prob.comm) / prod(prob.nels)
        return (; compliance=g_obj, gradient=grad, volume_fraction=g_vol)
    finally
        PETSc.destroy!(u)
        ksp === nothing || PETSc.destroy!(ksp)
        PETSc.destroy!(b)
        PETSc.destroy!(A)
    end
end

"""
    petsc_dmda_cantilever(nels, sizes, E, nu; kwargs...)

Run one distributed PETSc DMDA forward solve and return compliance, local
sensitivities, and volume fraction.
"""
function petsc_dmda_cantilever(
    nels::NTuple{D,Int},
    sizes::NTuple{D,Real},
    E::Real,
    nu::Real;
    density=nothing,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    force::Real=1.0,
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
) where {D}
    prob = PETScDMDAProblem(nels, sizes, E, nu; comm, petsclib, force)
    if density !== nothing
        length(density) == length(prob.density) || throw(
            DimensionMismatch(
                "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
            ),
        )
        copyto!(prob.density, density)
    end
    try
        return _dmda_forward(prob; density=prob.density, penalty, xmin, ksp_opts)
    finally
        PETSc.destroy!(prob.dm)
        PETSc.destroy!(prob.dm_cells)
    end
end

"""
    PETScDMDAFilter(prob; rmin, ksp_opts=...)

Distributed Helmholtz/PDE density filter on the cell DMDA of `prob`:
`(1 - rmin² ∇²) ρ_filtered = ρ` with natural Neumann boundary conditions.
The operator is symmetric positive definite, so the same solve applies the
transpose filter to sensitivities. Call `apply!(out, filter, x)` to filter a
local owned-cell vector, and `PETSc.destroy!(filter)` to release PETSc objects.
"""
mutable struct PETScDMDAFilter{T}
    prob::Any
    rmin::T
    A::Any
    ksp::Any
    rhs::Any
    sol::Any
    owned::Bool
end

function _cell_stencil(cell::CartesianIndex{D}) where {D}
    if D == 2
        return PETSc.MatStencil(0, cell[2] - 1, cell[1] - 1, 0)
    else
        return PETSc.MatStencil(cell[3] - 1, cell[2] - 1, cell[1] - 1, 0)
    end
end

function PETScDMDAFilter(
    prob::PETScDMDAProblem{T,D};
    rmin::Real,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-10),
) where {T,D}
    rmin_t = convert(T, rmin)
    rmin_t > zero(T) ||
        throw(ArgumentError("PETScDMDAFilter: rmin must be positive, got $rmin."))
    dm = prob.dm_cells
    A = PETSc.PetscMat(dm)
    PETSc.fill!(A, zero(T))
    γ = ntuple(
        d -> (rmin_t * convert(T, prob.nels[d]) / convert(T, prob.sizes[d]))^2, Val(D)
    )
    for cell in prob.owned_cells
        st = _cell_stencil(cell)
        diag = one(T)
        nbs = PETSc.MatStencil[]
        weights = T[]
        for d in 1:D, sign in (-1, 1)
            nc = ntuple(q -> q == d ? cell[q] + sign : cell[q], Val(D))
            all(q -> 1 <= nc[q] <= prob.nels[q], 1:D) || continue
            w = convert(T, γ[d])
            diag += w
            push!(nbs, _cell_stencil(CartesianIndex(nc)))
            push!(weights, w)
        end
        PETSc.set_values!(A, [st], [st], fill(diag, 1, 1); mode=PETSc.ADD_VALUES)
        for (nst, w) in zip(nbs, weights)
            PETSc.set_values!(A, [st], [nst], fill(-w, 1, 1); mode=PETSc.ADD_VALUES)
        end
    end
    PETSc.assemble!(A)
    ksp = PETSc.KSP(A; ksp_opts...)
    rhs = PETSc.global_vec(dm)
    sol = similar(rhs)
    return PETScDMDAFilter{T}(prob, rmin_t, A, ksp, rhs, sol, true)
end

function apply!(out::AbstractVector, filter::PETScDMDAFilter, x::AbstractVector)
    n = length(filter.prob.density)
    length(x) == n && length(out) == n || throw(
        DimensionMismatch(
            "PETScDMDAFilter: expected local vectors of length $n, got $(length(x)) and $(length(out)).",
        ),
    )
    PETSc.with_local_array!(filter.rhs; read=false) do arr
        return copyto!(arr, x)
    end
    PETSc.solve!(filter.sol, filter.ksp, filter.rhs)
    PETSc.with_local_array!(filter.sol; read=false) do arr
        return copyto!(out, arr)
    end
    return out
end

function PETSc.destroy!(filter::PETScDMDAFilter)
    filter.owned || return nothing
    PETSc.destroy!(filter.ksp)
    PETSc.destroy!(filter.A)
    PETSc.destroy!(filter.rhs)
    PETSc.destroy!(filter.sol)
    filter.owned = false
    return nothing
end

"""
    petsc_dmda_optimize!(prob; volume_fraction=0.5, max_iter=30, ...)

Small proof-of-concept distributed optimality-criteria (OC) optimizer for
compliance minimization with a global volume constraint. Primal density
updates are element-local; the volume multiplier and scalar objective use MPI
reductions.
"""
function petsc_dmda_optimize!(
    prob::PETScDMDAProblem{T,D};
    volume_fraction::Real=0.5,
    max_iter::Int=30,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    move_limit::Real=0.2,
    tol::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    filter::Union{Nothing,PETScDMDAFilter}=nothing,
    filter_rmin::Union{Nothing,Real}=nothing,
    filter_ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-10),
) where {T,D}
    total_cells = prod(prob.nels)
    vf = convert(T, volume_fraction)
    xm = convert(T, xmin)
    move = convert(T, move_limit)
    p = convert(T, penalty)
    if filter !== nothing && filter_rmin !== nothing
        throw(
            ArgumentError(
                "petsc_dmda_optimize!: pass either filter or filter_rmin, not both."
            ),
        )
    end
    own_filter = false
    if filter === nothing && filter_rmin !== nothing
        filter = PETScDMDAFilter(prob; rmin=filter_rmin, ksp_opts=filter_ksp_opts)
        own_filter = true
    end
    fill!(prob.density, vf)
    history = T[]
    compliance = zero(T)
    changed = zero(T)
    b = _dmda_build_rhs(prob)
    A = PETSc.PetscMat(prob.dm)
    filtered_density = similar(prob.density)
    filtered_grad = similar(prob.density)
    try
        for iter in 1:max_iter
            u = similar(b)
            ksp = nothing
            local_obj = zero(T)
            forward_density = if filter === nothing
                prob.density
            else
                apply!(filtered_density, filter, prob.density)
            end
            grad = zeros(T, length(prob.density))
            try
                _dmda_assemble_matrix!(prob, A; density=forward_density, penalty=p, xmin=xm)
                ksp = PETSc.KSP(A; ksp_opts...)
                PETSc.solve!(u, ksp, b)
                local_obj, grad = _dmda_compliance_sensitivity!(
                    prob, u; density=forward_density, penalty=p, xmin=xm
                )
            finally
                PETSc.destroy!(u)
                ksp === nothing || PETSc.destroy!(ksp)
            end
            if filter !== nothing
                apply!(filtered_grad, filter, grad)
                grad = filtered_grad
            end
            compliance = MPI.Allreduce(local_obj, +, prob.comm)
            push!(history, compliance)
            iter == max_iter && break
            new_density = similar(prob.density)
            lo = -20.0
            hi = 20.0
            for _ in 1:80
                mid = (lo + hi) / 2
                lam = exp(mid)
                local_sum = zero(T)
                for e in eachindex(prob.density)
                    rho = prob.density[e]
                    sens = max(-grad[e], zero(T))
                    cand = rho * sqrt(sens / lam)
                    cand = clamp(cand, max(xm, rho - move), min(one(T), rho + move))
                    new_density[e] = cand
                    local_sum += cand
                end
                global_sum = MPI.Allreduce(local_sum, +, prob.comm)
                if global_sum > vf * total_cells
                    lo = mid
                else
                    hi = mid
                end
            end
            local_change =
                isempty(new_density) ? zero(T) : maximum(abs.(new_density .- prob.density))
            changed = MPI.Allreduce(local_change, max, prob.comm)
            copyto!(prob.density, new_density)
            changed < tol && break
        end
    finally
        PETSc.destroy!(b)
        PETSc.destroy!(A)
        own_filter && filter !== nothing && PETSc.destroy!(filter)
    end
    vol = MPI.Allreduce(sum(prob.density), +, prob.comm) / total_cells
    return (;
        compliance,
        volume_fraction=vol,
        iterations=length(history),
        history,
        density=copy(prob.density),
        local_density=prob.density,
    )
end
