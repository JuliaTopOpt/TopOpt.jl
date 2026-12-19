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

function _q1_heat_stiffness(::Type{T}, ::Val{D}, dims::NTuple{D,T}, k::T) where {T,D}
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    Ke = zeros(T, nb, nb)
    gp = -one(T) / sqrt(T(3))
    signs = [corners[a][d] == 1 ? one(T) : -one(T) for a in 1:nb, d in 1:D]
    for qbits in 0:(2 ^ D - 1)
        ξ = ntuple(d -> (qbits >> (d - 1)) & 1 == 1 ? gp : -gp, Val(D))
        grads = [zeros(T, D) for _ in 1:nb]
        for a in 1:nb, dir in 1:D
            val = signs[a, dir] / T(2)
            for d in 1:D
                d == dir && continue
                val *= (one(T) + signs[a, d] * ξ[d]) / T(2)
            end
            grads[a][dir] = (T(2) / dims[dir]) * val
        end
        detJ = prod(dims) / T(2)^D
        for a in 1:nb, b in 1:nb
            Ke[a, b] += k * dot(grads[a], grads[b]) * detJ
        end
    end
    return Ke
end

function _dmda_grid_dims(nels::NTuple{D,<:Integer}, sizes::NTuple{D,Real}) where {D}
    D in (2, 3) || throw(
        ArgumentError("PETScDMDAProblem currently supports 2D and 3D grids, got D=$D.")
    )
    nels_t = ntuple(d -> Int(nels[d]), Val(D))
    all(n -> n > 0, nels_t) ||
        throw(ArgumentError("nels must contain positive element counts, got $nels."))
    sizes_f = ntuple(d -> float(sizes[d]), Val(D))
    all(s -> isfinite(s) && s > 0, sizes_f) || throw(
        ArgumentError("sizes must contain positive finite element sizes, got $sizes.")
    )
    return nels_t, sizes_f
end

function _dmda_fixed_predicate(fixed, ndof::Int, nodes::NTuple{D,Int}) where {D}
    if fixed === nothing
        return (node, comp) -> false
    elseif fixed isa Function
        return (node, comp) -> begin
            value = fixed(node, comp)
            value isa Bool || throw(
                ArgumentError(
                    "fixed predicate must return Bool for node=$node comp=$comp, got $(typeof(value)).",
                ),
            )
            return value
        end
    end
    allowed = Set{Tuple{NTuple{D,Int},Int}}()
    function register_fixed(entry)
        entry isa Tuple && length(entry) == 2 || throw(
            ArgumentError("fixed entries must be (node, comp) pairs, got $(repr(entry))."),
        )
        node, comp = entry
        node isa Tuple && length(node) == D && all(x -> x isa Integer, node) || throw(
            ArgumentError("fixed node must be a $D-tuple of integers, got $(repr(node))."),
        )
        node_t = ntuple(d -> Int(node[d]), Val(D))
        all(d -> 1 <= node_t[d] <= nodes[d], 1:D) ||
            throw(ArgumentError("fixed node $node_t is outside grid nodes 1:$nodes."))
        comp isa Integer ||
            throw(ArgumentError("fixed component must be an integer, got $(repr(comp))."))
        comp_t = Int(comp)
        1 <= comp_t <= ndof || throw(
            ArgumentError("fixed component $comp_t is outside 1:$ndof for node $node_t."),
        )
        push!(allowed, (node_t, comp_t))
        return nothing
    end
    if fixed isa AbstractDict
        for (key, value) in fixed
            value isa Real && iszero(value) || throw(
                ArgumentError(
                    "PETScDMDAProblem supports only homogeneous fixed DOFs (value 0), got $value for $(repr(key)).",
                ),
            )
            register_fixed(key)
        end
    else
        for entry in fixed
            register_fixed(entry)
        end
    end
    return (node, comp) -> (node, comp) in allowed
end

function _dmda_is_single_load_tuple(loads::Tuple, D::Int)
    return length(loads) == 3 &&
           loads[1] isa Tuple &&
           !(loads[1] isa NamedTuple) &&
           length(loads[1]) == D &&
           all(x -> x isa Integer, loads[1]) &&
           loads[2] isa Integer
end

function _dmda_raw_loads(loads, ndof::Int, nodes::NTuple{D,Int}) where {D}
    raw = Tuple{NTuple{D,Int},Int,Any}[]
    loads === nothing && return raw
    entries =
        if loads isa NamedTuple || (loads isa Tuple && _dmda_is_single_load_tuple(loads, D))
            (loads,)
        elseif loads isa AbstractDict
            [
                begin
                    key isa Tuple && length(key) == 2 && key[1] isa Tuple || throw(
                        ArgumentError(
                            "load dictionary keys must be (node, comp) pairs, got $(repr(key)).",
                        ),
                    )
                    (key[1], key[2], value)
                end for (key, value) in loads
            ]
        else
            loads
        end
    for entry in entries
        if entry isa NamedTuple
            haskey(entry, :node) && haskey(entry, :comp) && haskey(entry, :value) || throw(
                ArgumentError(
                    "named load entries require node, comp, and value fields, got $(keys(entry)).",
                ),
            )
            node, comp, value = entry.node, entry.comp, entry.value
        elseif entry isa Tuple && length(entry) == 3
            node, comp, value = entry
        else
            throw(
                ArgumentError(
                    "load entries must be (node, comp, value) tuples or named tuples, got $(repr(entry)).",
                ),
            )
        end
        node isa Tuple && length(node) == D && all(x -> x isa Integer, node) || throw(
            ArgumentError("load node must be a $D-tuple of integers, got $(repr(node))."),
        )
        node_t = ntuple(d -> Int(node[d]), Val(D))
        all(d -> 1 <= node_t[d] <= nodes[d], 1:D) ||
            throw(ArgumentError("load node $node_t is outside grid nodes 1:$nodes."))
        comp isa Integer ||
            throw(ArgumentError("load component must be an integer, got $(repr(comp))."))
        comp_t = Int(comp)
        1 <= comp_t <= ndof || throw(
            ArgumentError("load component $comp_t is outside 1:$ndof for node $node_t.")
        )
        value isa Real && isfinite(value) || throw(
            ArgumentError(
                "load value must be finite, got $(repr(value)) for node $node_t comp $comp_t.",
            ),
        )
        push!(raw, (node_t, comp_t, value))
    end
    return raw
end

"""
    PETScDMDAProblem(nels, sizes, E, nu; comm=MPI.COMM_WORLD, petsclib=nothing,
                     force=1.0, fixed=nothing, loads=nothing)

Distributed structured-grid Q1 problem using PETSc `DMDA`. With no `fixed` or
`loads` keywords this constructs the linear-elasticity cantilever: all
displacement components are fixed on the left face and a downward point force
`force` is applied at the right-face midpoint.

Pass `fixed` and/or `loads` to define a general elasticity problem. `fixed`
is either a predicate `(node, comp) -> Bool`, a collection of `(node, comp)`
pairs, or a dictionary mapping `(node, comp)` pairs to zero (homogeneous
Dirichlet BCs). `loads` is a collection of `(node, comp, value)` tuples, named
tuples with `node`, `comp`, and `value` fields, or a dictionary mapping
`(node, comp)` pairs to values. Nodes are grid coordinates `NTuple{D,Int}` in
`1:nels[d]+1`, and components are `1:D` for elasticity or `1` for heat.

    PETScDMDAHeatProblem(nels, sizes, k; comm=MPI.COMM_WORLD,
                         petsclib=nothing, fixed=nothing, loads=())

Distributed scalar heat-conduction problem on the same structured Q1 grid.
"""
struct PETScDMDAProblem{T,D,P}
    nels::NTuple{D,Int}
    sizes::NTuple{D,T}
    petsclib::Any
    comm::Any
    dm::Any
    dm_cells::Any
    nodes::NTuple{D,Int}
    dofs_per_node::Int
    owned_cells::Vector{CartesianIndex{D}}
    cell_dofs::Vector{Vector{Int}}
    cell_stencils::Vector{Vector{PETSc.MatStencil}}
    cell_masks::Vector{BitVector}
    fixed_dofs_owned::Vector{Int}
    fixed_stencils::Vector{PETSc.MatStencil}
    point_loads::Vector{Tuple{NTuple{D,Int},Int,T}}
    Ke0::Matrix{T}
    density::Vector{T}
end

function _build_petsc_dmda_problem(
    ::Type{P},
    nels_t::NTuple{D,Int},
    sizes_tt::NTuple{D,T},
    Ke0::Matrix{T},
    point_loads::Vector{Tuple{NTuple{D,Int},Int,T}},
    fixed_pred,
    comm,
    petsclib,
) where {P,D,T}
    pc = petsclib === nothing ? _petsc_lib(T) : petsclib
    _ensure_petsc_initialized!(pc)
    nodes = ntuple(d -> nels_t[d] + 1, Val(D))
    ndof = P === HeatTransfer ? 1 : D
    da = PETSc.DMDA(
        pc,
        comm,
        ntuple(_ -> PETSc.DM_BOUNDARY_NONE, Val(D)),
        nodes,
        ndof;
        stencil_width=1,
        stencil_type=:box,
    )
    da_cells = nothing
    try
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
        function _stencil(node::NTuple{D,Int}, comp::Int)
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
                for comp in 1:ndof
                    push!(dofs, point * ndof + (comp - 1))
                    push!(stencils, _stencil(node, comp))
                    push!(mask, fixed_pred(node, comp))
                end
            end
            cell_dofs[e] = dofs
            cell_stencils[e] = stencils
            cell_masks[e] = mask
        end
        fixed_dofs_owned = Int[]
        fixed_stencils = PETSc.MatStencil[]
        for node_index in CartesianIndices(ntuple(d -> own.lower[d]:own.upper[d], Val(D)))
            coords = ntuple(d -> Int(node_index[d]), Val(D))
            point = _global_point_index(coords, nodes)
            for comp in 1:ndof
                if fixed_pred(coords, comp)
                    push!(fixed_dofs_owned, point * ndof + (comp - 1))
                    push!(fixed_stencils, _stencil(coords, comp))
                end
            end
        end
        density = fill(convert(T, 0.5), length(owned_cells))
        return PETScDMDAProblem{T,D,P}(
            nels_t,
            sizes_tt,
            pc,
            comm,
            da,
            da_cells,
            nodes,
            ndof,
            owned_cells,
            cell_dofs,
            cell_stencils,
            cell_masks,
            fixed_dofs_owned,
            fixed_stencils,
            point_loads,
            Ke0,
            density,
        )
    catch
        PETSc.destroy!(da)
        da_cells === nothing || PETSc.destroy!(da_cells)
        rethrow()
    end
end

function PETScDMDAProblem(
    ::Type{LinearElasticity},
    nels::NTuple{D,<:Integer},
    sizes::NTuple{D,Real},
    E::Real,
    nu::Real;
    fixed=nothing,
    loads=(),
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
) where {D}
    nels_t, sizes_f = _dmda_grid_dims(nels, sizes)
    nodes = ntuple(d -> nels_t[d] + 1, Val(D))
    raw_loads = _dmda_raw_loads(loads, D, nodes)
    load_types = map(entry -> typeof(entry[3]), raw_loads)
    T = promote_type(typeof(E), typeof(nu), eltype(sizes_f), load_types..., Float64)
    sizes_tt = ntuple(d -> convert(T, sizes_f[d]), Val(D))
    fixed_pred = _dmda_fixed_predicate(fixed, D, nodes)
    point_loads = Tuple{NTuple{D,Int},Int,T}[
        (node, comp, convert(T, value)) for (node, comp, value) in raw_loads
    ]
    for (node, comp, _) in point_loads
        fixed_pred(node, comp) && throw(
            ArgumentError(
                "point load at fixed DOF node=$node comp=$comp; fixed DOFs are homogeneous.",
            ),
        )
    end
    Ke0 = _q1_elasticity_stiffness(T, Val(D), sizes_tt, convert(T, E), convert(T, nu))
    return _build_petsc_dmda_problem(
        LinearElasticity, nels_t, sizes_tt, Ke0, point_loads, fixed_pred, comm, petsclib
    )
end

function PETScDMDAProblem(
    ::Type{HeatTransfer},
    nels::NTuple{D,<:Integer},
    sizes::NTuple{D,Real},
    k::Real;
    fixed=nothing,
    loads=(),
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
) where {D}
    nels_t, sizes_f = _dmda_grid_dims(nels, sizes)
    nodes = ntuple(d -> nels_t[d] + 1, Val(D))
    raw_loads = _dmda_raw_loads(loads, 1, nodes)
    load_types = map(entry -> typeof(entry[3]), raw_loads)
    T = promote_type(typeof(k), eltype(sizes_f), load_types..., Float64)
    sizes_tt = ntuple(d -> convert(T, sizes_f[d]), Val(D))
    fixed_pred = _dmda_fixed_predicate(fixed, 1, nodes)
    point_loads = Tuple{NTuple{D,Int},Int,T}[
        (node, 1, convert(T, value)) for (node, _, value) in raw_loads
    ]
    for (node, comp, _) in point_loads
        fixed_pred(node, comp) && throw(
            ArgumentError(
                "point heat source at fixed temperature node=$node; fixed DOFs are homogeneous.",
            ),
        )
    end
    Ke0 = _q1_heat_stiffness(T, Val(D), sizes_tt, convert(T, k))
    return _build_petsc_dmda_problem(
        HeatTransfer, nels_t, sizes_tt, Ke0, point_loads, fixed_pred, comm, petsclib
    )
end

function PETScDMDAProblem(
    nels::NTuple{D,<:Integer},
    sizes::NTuple{D,Real},
    E::Real,
    nu::Real;
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
    force::Real=1.0,
    fixed=nothing,
    loads=nothing,
) where {D}
    if fixed === nothing && loads === nothing
        nels_t, sizes_f = _dmda_grid_dims(nels, sizes)
        nodes = ntuple(d -> nels_t[d] + 1, Val(D))
        load_node = ntuple(d -> if d == 1
            nodes[1]
        elseif d == 2
            nels_t[2] ÷ 2 + 1
        else
            nels_t[3] ÷ 2 + 1
        end, Val(D))
        fixed_pred = (node, comp) -> node[1] == 1
        loads_cantilever = [(load_node, 2, -force)]
        return PETScDMDAProblem(
            LinearElasticity,
            nels_t,
            sizes_f,
            E,
            nu;
            fixed=fixed_pred,
            loads=loads_cantilever,
            comm,
            petsclib,
        )
    end
    isone(force) || throw(
        ArgumentError(
            "force keyword cannot be combined with fixed/loads; specify the load in loads.",
        ),
    )
    return PETScDMDAProblem(
        LinearElasticity,
        nels,
        sizes,
        E,
        nu;
        fixed,
        loads=loads === nothing ? () : loads,
        comm,
        petsclib,
    )
end

function PETScDMDAHeatProblem(
    nels::NTuple{D,<:Integer},
    sizes::NTuple{D,Real},
    k::Real;
    fixed=nothing,
    loads=(),
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
) where {D}
    return PETScDMDAProblem(HeatTransfer, nels, sizes, k; fixed, loads, comm, petsclib)
end

function _dmda_owned_node(own, coords::NTuple{D,Int}) where {D}
    return all(d -> own.lower[d] <= coords[d] <= own.upper[d], 1:D)
end

function _dmda_build_rhs(prob::PETScDMDAProblem{T,D,P}) where {T,D,P}
    b = PETSc.global_vec(prob.dm)
    own = PETSc.corners(prob.dm)
    ndof = prob.dofs_per_node
    PETSc.with_local_array!(b; read=false) do barr
        fill!(barr, zero(T))
        arr = PETSc.reshape_local_array(barr, prob.dm, ndof)
        for (node, comp, value) in prob.point_loads
            if _dmda_owned_node(own, node)
                arr[comp, node...] += value
            end
        end
    end
    return b
end

function _dmda_assemble_matrix!(
    prob::PETScDMDAProblem{T,D,P},
    A;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
) where {T,D,P}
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
    prob::PETScDMDAProblem{T,D,P},
    u;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
) where {T,D,P}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    u_local = PETSc.global_to_local!(PETSc.local_vec(prob.dm), prob.dm, u)
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    ndof_per_node = prob.dofs_per_node
    ndof = nb * ndof_per_node
    local_obj = zero(T)
    grad = zeros(T, length(prob.owned_cells))
    PETSc.with_local_array!(u_local; write=false) do uarr
        u_ghost = PETSc.reshape_local_array(uarr, prob.dm, ndof_per_node)
        for (e, cell) in enumerate(prob.owned_cells)
            ue = Vector{T}(undef, ndof)
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell[d] + off[d], Val(D))
                for comp in 1:ndof_per_node
                    ue[(a - 1) * ndof_per_node + comp] = u_ghost[comp, node...]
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
    prob::PETScDMDAProblem{T,D,P};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
) where {T,D,P}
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
    petsc_dmda_forward(prob; density=prob.density, penalty=3.0, xmin=1e-3, ksp_opts=...)

Run one distributed PETSc DMDA forward solve on `prob` and return compliance,
local sensitivities, and volume fraction.
"""
function petsc_dmda_forward(prob::PETScDMDAProblem; kwargs...)
    return _dmda_forward(prob; kwargs...)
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
    prob::PETScDMDAProblem{T,D,P};
    rmin::Real,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-10),
) where {T,D,P}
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
    prob::PETScDMDAProblem{T,D,P};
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
) where {T,D,P}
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
