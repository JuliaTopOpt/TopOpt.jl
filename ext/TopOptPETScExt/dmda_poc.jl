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

function _dmda_fixed_spec(
    fixed, ndof::Int, nodes::NTuple{D,Int}, ::Type{T}; allow_nonzero::Bool=false
) where {D,T}
    if fixed === nothing
        return ((node, comp) -> false), Dict{Tuple{NTuple{D,Int},Int},T}()
    elseif fixed isa Function
        predicate =
            (node, comp) -> begin
                value = fixed(node, comp)
                value isa Bool || throw(
                    ArgumentError(
                        "fixed predicate must return Bool for node=$node comp=$comp, got $(typeof(value)).",
                    ),
                )
                return value
            end
        return predicate, Dict{Tuple{NTuple{D,Int},Int},T}()
    end
    allowed = Set{Tuple{NTuple{D,Int},Int}}()
    values = Dict{Tuple{NTuple{D,Int},Int},T}()
    function parse_fixed_key(entry)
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
        return (node_t, comp_t)
    end
    if fixed isa AbstractDict
        for (key, value) in fixed
            pair = parse_fixed_key(key)
            value isa Real && isfinite(value) || throw(
                ArgumentError(
                    "fixed value must be finite, got $(repr(value)) for $(repr(key))."
                ),
            )
            val = convert(T, value)
            if !iszero(val) && !allow_nonzero
                throw(
                    ArgumentError(
                        "PETScDMDAProblem supports only homogeneous fixed DOFs (value 0) for structural problems, got $value for $(repr(key)).",
                    ),
                )
            end
            push!(allowed, pair)
            values[pair] = val
        end
    else
        for entry in fixed
            push!(allowed, parse_fixed_key(entry))
        end
    end
    return ((node, comp) -> (node, comp) in allowed), values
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

function _dmda_raw_load_cases(loads, load_cases, ndof::Int, nodes::NTuple{D,Int}) where {D}
    loads !== nothing &&
        load_cases !== nothing &&
        throw(ArgumentError("Provide either loads or load_cases, not both."))
    if load_cases !== nothing
        isempty(load_cases) &&
            throw(ArgumentError("load_cases must contain at least one load case."))
        return [_dmda_raw_loads(case, ndof, nodes) for case in load_cases]
    elseif loads !== nothing
        return [_dmda_raw_loads(loads, ndof, nodes)]
    else
        return [_dmda_raw_loads(nothing, ndof, nodes)]
    end
end

function _dmda_convert_load_cases(
    ::Type{T}, raw_cases::Vector{Vector{Tuple{NTuple{D,Int},Int,Any}}}
) where {T,D}
    return [
        Tuple{NTuple{D,Int},Int,T}[
            (node, comp, convert(T, value)) for (node, comp, value) in case
        ] for case in raw_cases
    ]
end

function _dmda_load_types(raw_cases)
    types = Any[]
    for case in raw_cases, entry in case
        push!(types, typeof(entry[3]))
    end
    return types
end

function _petsc_load_weights(::Type{T}, ncases::Int, load_weights) where {T}
    ncases >= 1 || throw(ArgumentError("At least one load case is required."))
    if load_weights === nothing
        return ncases == 1 ? T[one(T)] : fill(one(T) / T(ncases), ncases)
    end
    length(load_weights) == ncases || throw(
        DimensionMismatch(
            "load_weights has $(length(load_weights)) entries; expected $ncases."
        ),
    )
    weights = T[convert(T, w) for w in load_weights]
    all(isfinite, weights) ||
        throw(ArgumentError("load_weights must be finite, got $load_weights."))
    all(w -> w >= zero(T), weights) ||
        throw(ArgumentError("load_weights must be nonnegative, got $load_weights."))
    any(w -> w > zero(T), weights) ||
        throw(ArgumentError("load_weights must contain at least one positive weight."))
    return weights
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
pairs, or a dictionary mapping `(node, comp)` pairs to prescribed values.
Structural problems require homogeneous Dirichlet values (zero); nonzero values
fail fast. `loads` is a collection of `(node, comp, value)` tuples, named
tuples with `node`, `comp`, and `value` fields, or a dictionary mapping
`(node, comp)` pairs to values. Nodes are grid coordinates `NTuple{D,Int}` in
`1:nels[d]+1`, and components are `1:D` for elasticity or `1` for heat.

    PETScDMDAHeatProblem(nels, sizes, k; comm=MPI.COMM_WORLD,
                         petsclib=nothing, fixed=nothing, loads=())

Distributed scalar heat-conduction problem on the same structured Q1 grid.
`fixed` dictionaries may contain nonzero prescribed temperatures for heat
problems; thermal compliance uses `Q^T T` and the adjoint gradient path.
"""
mutable struct PETScDMDAProblem{T,D,P}
    nels::NTuple{D,Int}
    sizes::NTuple{D,T}
    E::T
    nu::T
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
    fixed_values::Any
    fixed_pred::Any
    fixed_dofs_owned::Vector{Int}
    fixed_stencils::Vector{PETSc.MatStencil}
    load_cases::Vector{Vector{Tuple{NTuple{D,Int},Int,T}}}
    body_force::Any
    tractions::Any
    cell_body_loads::Vector{Vector{T}}
    cell_traction_loads::Vector{Vector{T}}
    Ke0::Matrix{T}
    density::Vector{T}
    active::Bool
end

function _build_petsc_dmda_problem(
    ::Type{P},
    nels_t::NTuple{D,Int},
    sizes_tt::NTuple{D,T},
    Ke0::Matrix{T},
    load_cases::Vector{Vector{Tuple{NTuple{D,Int},Int,T}}},
    fixed_pred,
    fixed_values,
    comm,
    petsclib;
    moduli=(zero(T), zero(T)),
    body_force=nothing,
    tractions=nothing,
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
        cell_body_loads, cell_traction_loads = _dmda_build_cell_loads(
            T,
            Val(D),
            nels_t,
            sizes_tt,
            owned_cells,
            ndof,
            body_force,
            tractions;
            structural=P === LinearElasticity,
        )
        return PETScDMDAProblem{T,D,P}(
            nels_t,
            sizes_tt,
            convert(T, moduli[1]),
            convert(T, moduli[2]),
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
            fixed_values,
            fixed_pred,
            fixed_dofs_owned,
            fixed_stencils,
            load_cases,
            body_force,
            tractions,
            cell_body_loads,
            cell_traction_loads,
            Ke0,
            density,
            true,
        )
    catch
        PETSc.destroy!(da)
        da_cells === nothing || PETSc.destroy!(da_cells)
        rethrow()
    end
end

function PETSc.destroy!(prob::PETScDMDAProblem)
    prob.active || return nothing
    PETSc.destroy!(prob.dm)
    PETSc.destroy!(prob.dm_cells)
    prob.active = false
    return nothing
end

function PETScDMDAProblem(
    ::Type{LinearElasticity},
    nels::NTuple{D,<:Integer},
    sizes::NTuple{D,Real},
    E::Real,
    nu::Real;
    fixed=nothing,
    loads=nothing,
    load_cases=nothing,
    body_force=nothing,
    tractions=nothing,
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
) where {D}
    nels_t, sizes_f = _dmda_grid_dims(nels, sizes)
    nodes = ntuple(d -> nels_t[d] + 1, Val(D))
    raw_cases = _dmda_raw_load_cases(loads, load_cases, D, nodes)
    load_types = _dmda_load_types(raw_cases)
    T = promote_type(typeof(E), typeof(nu), eltype(sizes_f), load_types..., Float64)
    sizes_tt = ntuple(d -> convert(T, sizes_f[d]), Val(D))
    fixed_pred, fixed_values = _dmda_fixed_spec(fixed, D, nodes, T; allow_nonzero=false)
    point_cases = _dmda_convert_load_cases(T, raw_cases)
    for load_case in point_cases, (node, comp, _) in load_case
        fixed_pred(node, comp) && throw(
            ArgumentError(
                "point load at fixed DOF node=$node comp=$comp; remove the load or move the constraint.",
            ),
        )
    end
    Ke0 = _q1_elasticity_stiffness(T, Val(D), sizes_tt, convert(T, E), convert(T, nu))
    return _build_petsc_dmda_problem(
        LinearElasticity,
        nels_t,
        sizes_tt,
        Ke0,
        point_cases,
        fixed_pred,
        fixed_values,
        comm,
        petsclib;
        moduli=(convert(T, E), convert(T, nu)),
        body_force,
        tractions,
    )
end

function PETScDMDAProblem(
    ::Type{HeatTransfer},
    nels::NTuple{D,<:Integer},
    sizes::NTuple{D,Real},
    k::Real;
    fixed=nothing,
    loads=nothing,
    load_cases=nothing,
    body_force=nothing,
    tractions=nothing,
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
) where {D}
    nels_t, sizes_f = _dmda_grid_dims(nels, sizes)
    nodes = ntuple(d -> nels_t[d] + 1, Val(D))
    raw_cases = _dmda_raw_load_cases(loads, load_cases, 1, nodes)
    load_types = _dmda_load_types(raw_cases)
    T = promote_type(typeof(k), eltype(sizes_f), load_types..., Float64)
    sizes_tt = ntuple(d -> convert(T, sizes_f[d]), Val(D))
    fixed_pred, fixed_values = _dmda_fixed_spec(fixed, 1, nodes, T; allow_nonzero=true)
    point_cases = [
        Tuple{NTuple{D,Int},Int,T}[
            (node, 1, convert(T, value)) for (node, _, value) in case
        ] for case in raw_cases
    ]
    for load_case in point_cases, (node, comp, _) in load_case
        fixed_pred(node, comp) && throw(
            ArgumentError(
                "point heat source at fixed temperature node=$node; remove the source or move the constraint.",
            ),
        )
    end
    Ke0 = _q1_heat_stiffness(T, Val(D), sizes_tt, convert(T, k))
    return _build_petsc_dmda_problem(
        HeatTransfer,
        nels_t,
        sizes_tt,
        Ke0,
        point_cases,
        fixed_pred,
        fixed_values,
        comm,
        petsclib;
        body_force,
        tractions,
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
    load_cases=nothing,
    body_force=nothing,
    tractions=nothing,
) where {D}
    if fixed === nothing &&
        loads === nothing &&
        load_cases === nothing &&
        body_force === nothing &&
        tractions === nothing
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
            body_force,
            tractions,
            comm,
            petsclib,
        )
    end
    isone(force) || throw(
        ArgumentError(
            "force keyword cannot be combined with fixed/loads/load_cases/body_force/tractions; specify the load in loads, load_cases, body_force, or tractions.",
        ),
    )
    return PETScDMDAProblem(
        LinearElasticity,
        nels,
        sizes,
        E,
        nu;
        fixed,
        loads,
        load_cases,
        body_force,
        tractions,
        comm,
        petsclib,
    )
end

function PETScDMDAHeatProblem(
    nels::NTuple{D,<:Integer},
    sizes::NTuple{D,Real},
    k::Real;
    fixed=nothing,
    loads=nothing,
    load_cases=nothing,
    body_force=nothing,
    tractions=nothing,
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
) where {D}
    return PETScDMDAProblem(
        HeatTransfer,
        nels,
        sizes,
        k;
        fixed,
        loads,
        load_cases,
        body_force,
        tractions,
        comm,
        petsclib,
    )
end

function _dmda_owned_node(own, coords::NTuple{D,Int}) where {D}
    return all(d -> own.lower[d] <= coords[d] <= own.upper[d], 1:D)
end

_dmda_has_inhomogeneous(prob::PETScDMDAProblem) = any(!iszero, values(prob.fixed_values))

function _dmda_fill_rhs!(
    b,
    prob::PETScDMDAProblem{T,D,P},
    case_index::Int=1;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    stiffness_factors=nothing,
) where {T,D,P}
    1 <= case_index <= length(prob.load_cases) || throw(
        ArgumentError(
            "load case index $case_index is outside 1:$(length(prob.load_cases))."
        ),
    )
    fill!(b, zero(T))
    own = PETSc.corners(prob.dm)
    ndof = prob.dofs_per_node
    load_case = prob.load_cases[case_index]
    lvec = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do barr
            fill!(barr, zero(T))
            arr = PETSc.reshape_local_array(barr, prob.dm, ndof)
            for (node, comp, value) in load_case
                if _dmda_owned_node(own, node) && !prob.fixed_pred(node, comp)
                    arr[comp, node...] += value
                end
            end
            _dmda_add_distributed_loads!(
                arr, prob; density, penalty, xmin, stiffness_factors
            )
            _dmda_add_lifting!(arr, prob; density, penalty, xmin)
            if _dmda_has_inhomogeneous(prob)
                for ((node, comp), v) in prob.fixed_values
                    iszero(v) && continue
                    _dmda_owned_node(own, node) || continue
                    arr[comp, node...] = v
                end
            end
        end
        PETSc.local_to_global!(b, prob.dm, lvec; mode=PETSc.ADD_VALUES)
        return b
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmda_build_rhs(
    prob::PETScDMDAProblem{T,D,P},
    case_index::Int=1;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    stiffness_factors=nothing,
) where {T,D,P}
    b = PETSc.global_vec(prob.dm)
    try
        _dmda_fill_rhs!(b, prob, case_index; density, penalty, xmin, stiffness_factors)
        return b
    catch
        PETSc.destroy!(b)
        rethrow()
    end
end

function _dmda_assemble_matrix!(
    prob::PETScDMDAProblem{T,D,P},
    A;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    stiffness_factors=nothing,
) where {T,D,P}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    PETSc.fill!(A, zero(T))
    for (e, stencils) in enumerate(prob.cell_stencils)
        rho = convert(T, density[e])
        px = if stiffness_factors === nothing
            xm + (one(T) - xm) * rho^p
        else
            stiffness_factors[e]
        end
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
    stiffness_factors=nothing,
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
            px = if stiffness_factors === nothing
                xm + (one(T) - xm) * rho_safe^p
            else
                stiffness_factors[e]
            end
            dpx = if stiffness_factors === nothing
                p * (one(T) - xm) * rho_safe^(p - one(T))
            else
                one(T)
            end
            local_obj += px * energy
            body_term = if P === LinearElasticity
                T(2) * dpx * dot(ue, prob.cell_body_loads[e])
            else
                zero(T)
            end
            grad[e] = -dpx * energy + body_term
        end
    end
    PETSc.destroy!(u_local)
    return local_obj, grad
end

function _dmda_owned_nodes(prob::PETScDMDAProblem{T,D,P}) where {T,D,P}
    own = PETSc.corners(prob.dm)
    owned = NTuple{D,Int}[]
    if all(d -> own.lower[d] <= own.upper[d], 1:D)
        ranges = ntuple(d -> own.lower[d]:own.upper[d], Val(D))
        for node in CartesianIndices(ranges)
            push!(owned, ntuple(d -> Int(node[d]), Val(D)))
        end
    end
    return owned
end

function _dmda_local_solution(prob::PETScDMDAProblem{T,D,P}, u, u_local) where {T,D,P}
    PETSc.global_to_local!(u_local, prob.dm, u)
    ndof = prob.dofs_per_node
    owned = _dmda_owned_nodes(prob)
    values = Vector{T}(undef, ndof * length(owned))
    pos = 0
    PETSc.with_local_array!(u_local; read=true) do uarr
        u_ghost = PETSc.reshape_local_array(uarr, prob.dm, ndof)
        for node in owned, comp in 1:ndof
            pos += 1
            values[pos] = u_ghost[comp, node...]
        end
    end
    return values
end

function _dmda_heat_objective(
    prob::PETScDMDAProblem{T,D,P}, u_local, case_index::Int
) where {T,D,P}
    own = PETSc.corners(prob.dm)
    corners = _corner_offsets(Val(D))
    ndof = prob.dofs_per_node
    local_obj = zero(T)
    PETSc.with_local_array!(u_local; read=true, write=false) do uarr
        arr = PETSc.reshape_local_array(uarr, prob.dm, ndof)
        for (node, comp, value) in prob.load_cases[case_index]
            _dmda_owned_node(own, node) || continue
            prob.fixed_pred(node, comp) && continue
            local_obj += value * arr[comp, node...]
        end
        for (e, cell) in enumerate(prob.owned_cells)
            body = prob.cell_body_loads[e]
            traction = prob.cell_traction_loads[e]
            for (a, off) in enumerate(corners)
                node = ntuple(d -> cell[d] + off[d], Val(D))
                for comp in 1:ndof
                    prob.fixed_pred(node, comp) && continue
                    idx = (a - 1) * ndof + comp
                    local_obj += (body[idx] + traction[idx]) * arr[comp, node...]
                end
            end
        end
    end
    return local_obj
end

function _dmda_fill_adjoint_rhs!(
    f, prob::PETScDMDAProblem{T,D,P}, case_index::Int
) where {T,D,P}
    fill!(f, zero(T))
    own = PETSc.corners(prob.dm)
    corners = _corner_offsets(Val(D))
    ndof = prob.dofs_per_node
    lvec = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do barr
            fill!(barr, zero(T))
            arr = PETSc.reshape_local_array(barr, prob.dm, ndof)
            for (node, comp, value) in prob.load_cases[case_index]
                if _dmda_owned_node(own, node) && !prob.fixed_pred(node, comp)
                    arr[comp, node...] -= value
                end
            end
            for (e, cell) in enumerate(prob.owned_cells)
                body = prob.cell_body_loads[e]
                traction = prob.cell_traction_loads[e]
                for (a, off) in enumerate(corners)
                    node = ntuple(d -> cell[d] + off[d], Val(D))
                    for comp in 1:ndof
                        prob.fixed_pred(node, comp) && continue
                        idx = (a - 1) * ndof + comp
                        value = body[idx] + traction[idx]
                        iszero(value) || (arr[comp, node...] -= value)
                    end
                end
            end
        end
        PETSc.local_to_global!(f, prob.dm, lvec; mode=PETSc.ADD_VALUES)
        return f
    finally
        PETSc.destroy!(lvec)
    end
end

function _dmda_heat_inhomogeneous_gradient!(
    prob::PETScDMDAProblem{T,D,P},
    u_local,
    λ_local;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
) where {T,D,P}
    p = convert(T, penalty)
    xm = convert(T, xmin)
    corners = _corner_offsets(Val(D))
    ndof_per_node = prob.dofs_per_node
    ndof = length(corners) * ndof_per_node
    grad = zeros(T, length(prob.owned_cells))
    PETSc.with_local_array!(u_local; read=true) do uarr
        PETSc.with_local_array!(λ_local; read=true) do λarr
            u_ghost = PETSc.reshape_local_array(uarr, prob.dm, ndof_per_node)
            λ_ghost = PETSc.reshape_local_array(λarr, prob.dm, ndof_per_node)
            for (e, cell) in enumerate(prob.owned_cells)
                ue = Vector{T}(undef, ndof)
                λe = Vector{T}(undef, ndof)
                for (a, off) in enumerate(corners)
                    node = ntuple(d -> cell[d] + off[d], Val(D))
                    for comp in 1:ndof_per_node
                        idx = (a - 1) * ndof_per_node + comp
                        ue[idx] = u_ghost[comp, node...]
                        λe[idx] = λ_ghost[comp, node...]
                    end
                end
                energy = dot(λe, prob.Ke0 * ue)
                rho = convert(T, density[e])
                rho_safe = max(rho, xm)
                dpx = p * (one(T) - xm) * rho_safe^(p - one(T))
                grad[e] = dpx * energy
            end
        end
    end
    return grad
end

function _dmda_case_sensitivity!(
    prob::PETScDMDAProblem{T,D,P},
    b,
    u,
    u_local,
    ksp,
    adjoint_rhs,
    adjoint_solution,
    adjoint_local;
    case_index::Int=1,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    inhomogeneous::Bool=false,
    stiffness_factors=nothing,
) where {T,D,P}
    PETSc.solve!(u, ksp, b)
    if !inhomogeneous
        return _dmda_compliance_sensitivity!(
            prob, u; density, penalty, xmin, stiffness_factors
        )
    end
    PETSc.global_to_local!(u_local, prob.dm, u)
    obj = _dmda_heat_objective(prob, u_local, case_index)
    _dmda_fill_adjoint_rhs!(adjoint_rhs, prob, case_index)
    PETSc.solve!(adjoint_solution, ksp, adjoint_rhs)
    PETSc.global_to_local!(adjoint_local, prob.dm, adjoint_solution)
    grad = _dmda_heat_inhomogeneous_gradient!(
        prob, u_local, adjoint_local; density, penalty, xmin
    )
    return obj, grad
end

function _dmda_forward(
    prob::PETScDMDAProblem{T,D,P};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    load_weights=nothing,
    stiffness_factors=nothing,
    petsc_prefix::AbstractString="",
) where {T,D,P}
    prob.active || throw(
        ArgumentError("PETScDMDAProblem has been destroyed; rebuild it before solving.")
    )
    weights = _petsc_load_weights(T, length(prob.load_cases), load_weights)
    if stiffness_factors !== nothing
        length(stiffness_factors) == length(prob.density) || throw(
            DimensionMismatch(
                "stiffness_factors must have $(length(prob.density)) local entries on this rank, got $(length(stiffness_factors)).",
            ),
        )
        all(x -> isfinite(x) && x >= zero(T), stiffness_factors) ||
            throw(ArgumentError("stiffness_factors must be finite and nonnegative."))
    end
    inhomogeneous = _dmda_has_inhomogeneous(prob)
    A = PETSc.PetscMat(prob.dm)
    b_cases = [
        _dmda_build_rhs(prob, c; density, penalty, xmin, stiffness_factors) for
        c in eachindex(prob.load_cases)
    ]
    u = similar(b_cases[1])
    u_local = PETSc.local_vec(prob.dm)
    adjoint_rhs = nothing
    adjoint_solution = nothing
    adjoint_local = nothing
    ksp = nothing
    try
        _dmda_assemble_matrix!(prob, A; density, penalty, xmin, stiffness_factors)
        ksp = PETSc.KSP(A; prefix=String(petsc_prefix), ksp_opts...)
        if inhomogeneous
            adjoint_rhs = similar(b_cases[1])
            adjoint_solution = similar(b_cases[1])
            adjoint_local = PETSc.local_vec(prob.dm)
        end
        local_obj = zero(T)
        local_cases = zeros(T, length(b_cases))
        grad = zeros(T, length(prob.density))
        solutions = Vector{Vector{T}}()
        for (c, b) in enumerate(b_cases)
            case_obj, case_grad = _dmda_case_sensitivity!(
                prob,
                b,
                u,
                u_local,
                ksp,
                adjoint_rhs,
                adjoint_solution,
                adjoint_local;
                case_index=c,
                density,
                penalty,
                xmin,
                inhomogeneous,
                stiffness_factors=stiffness_factors,
            )
            local_cases[c] = case_obj
            local_obj += weights[c] * case_obj
            grad .+= weights[c] .* case_grad
            push!(solutions, _dmda_local_solution(prob, u, u_local))
        end
        g_obj = MPI.Allreduce(local_obj, +, prob.comm)
        g_cases = [MPI.Allreduce(value, +, prob.comm) for value in local_cases]
        g_vol = MPI.Allreduce(sum(density), +, prob.comm) / prod(prob.nels)
        return (;
            compliance=g_obj,
            compliance_by_case=g_cases,
            gradient=grad,
            volume_fraction=g_vol,
            load_weights=weights,
            solution=solutions[1],
            solutions=solutions,
        )
    finally
        adjoint_local === nothing || PETSc.destroy!(adjoint_local)
        adjoint_solution === nothing || PETSc.destroy!(adjoint_solution)
        adjoint_rhs === nothing || PETSc.destroy!(adjoint_rhs)
        PETSc.destroy!(u_local)
        PETSc.destroy!(u)
        ksp === nothing || PETSc.destroy!(ksp)
        for b in b_cases
            PETSc.destroy!(b)
        end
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
    petsc_prefix::AbstractString="",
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
        return _dmda_forward(
            prob; density=prob.density, penalty, xmin, ksp_opts, petsc_prefix
        )
    finally
        PETSc.destroy!(prob)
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
    prob.active ||
        throw(ArgumentError("PETScDMDAProblem has been destroyed; cannot build a filter."))
    rmin_t = convert(T, rmin)
    rmin_t > zero(T) ||
        throw(ArgumentError("PETScDMDAFilter: rmin must be positive, got $rmin."))
    dm = prob.dm_cells
    A = PETSc.PetscMat(dm)
    PETSc.fill!(A, zero(T))
    γ = ntuple(d -> (rmin_t / convert(T, prob.sizes[d]))^2, Val(D))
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

struct _PETScVolumeRegion{T}
    mask::BitVector
    fraction::T
    cell_count::Int
end

function _dmda_region_mask(prob::PETScDMDAProblem{T,D,P}, spec) where {T,D,P}
    mask = falses(length(prob.owned_cells))
    if spec isa Function
        for (e, cell) in enumerate(prob.owned_cells)
            value = spec(cell)
            value isa Bool || throw(
                ArgumentError(
                    "constraint mask predicate must return Bool for cell $cell, got $(typeof(value)).",
                ),
            )
            mask[e] = value
        end
        return mask
    end
    allowed = Set{CartesianIndex{D}}()
    for entry in spec
        if entry isa CartesianIndex{D}
            push!(allowed, entry)
        elseif entry isa Tuple && length(entry) == D && all(x -> x isa Integer, entry)
            coords = ntuple(d -> Int(entry[d]), Val(D))
            all(d -> 1 <= coords[d] <= prob.nels[d], 1:D) || throw(
                ArgumentError(
                    "constraint cell $coords is outside the grid 1:$(prob.nels)."
                ),
            )
            push!(allowed, CartesianIndex(coords))
        else
            throw(
                ArgumentError(
                    "constraint mask must be a predicate or a collection of cell indices, got $(repr(entry)).",
                ),
            )
        end
    end
    for (e, cell) in enumerate(prob.owned_cells)
        mask[e] = cell in allowed
    end
    return mask
end

function _petsc_region_constraints(prob, constraints, mask_fn)
    T = eltype(prob.density)
    regions = _PETScVolumeRegion{T}[]
    membership = zeros(Int, length(prob.density))
    local_overlap = 0
    for spec in constraints
        if spec isa NamedTuple
            haskey(spec, :mask) && haskey(spec, :volume_fraction) || throw(
                ArgumentError(
                    "region constraint named tuples require mask and volume_fraction fields.",
                ),
            )
            mask_spec = spec.mask
            fraction = spec.volume_fraction
        elseif spec isa Tuple && length(spec) == 2
            mask_spec, fraction = spec
        else
            throw(
                ArgumentError(
                    "region constraints must be (mask, volume_fraction) tuples or named tuples with mask and volume_fraction fields.",
                ),
            )
        end
        fraction isa Real &&
        isfinite(fraction) &&
        zero(fraction) < fraction <= one(fraction) || throw(
            ArgumentError(
                "region volume_fraction must be finite and in (0, 1], got $fraction."
            ),
        )
        mask = mask_fn(prob, mask_spec)
        cell_count = MPI.Allreduce(sum(mask), +, prob.comm)
        cell_count > 0 || throw(
            ArgumentError(
                "region volume constraint $(length(regions) + 1) selected no cells."
            ),
        )
        for e in eachindex(membership)
            if mask[e]
                membership[e] += 1
                local_overlap = max(local_overlap, membership[e])
            end
        end
        push!(regions, _PETScVolumeRegion{T}(mask, convert(T, fraction), cell_count))
    end
    global_overlap = MPI.Allreduce(local_overlap, max, prob.comm)
    global_overlap <= 1 || throw(
        ArgumentError(
            "region volume constraints must select disjoint cells; some cells belong to $global_overlap constraints.",
        ),
    )
    region_index = zeros(Int, length(prob.density))
    for (k, region) in enumerate(regions)
        for e in eachindex(region_index)
            region.mask[e] && (region_index[e] = k)
        end
    end
    return regions, region_index
end

function _dmda_region_constraints(prob::PETScDMDAProblem, constraints)
    return _petsc_region_constraints(prob, constraints, _dmda_region_mask)
end

@inline function _petsc_oc_candidate(rho::T, sens::T, lower::T, upper::T, lam::T) where {T}
    cand = if sens > zero(T)
        lam > zero(T) ? rho * sqrt(sens / lam) : T(Inf)
    else
        zero(T)
    end
    return clamp(cand, lower, upper)
end

function _petsc_region_sum(
    comm, rho, sens, lower, upper, mask, global_lambda::T, trial_lambda::T
) where {T}
    local_sum = zero(T)
    total_lambda = global_lambda + trial_lambda
    for e in eachindex(rho)
        mask[e] || continue
        local_sum += _petsc_oc_candidate(rho[e], sens[e], lower[e], upper[e], total_lambda)
    end
    return MPI.Allreduce(local_sum, +, comm)
end

function _petsc_solve_region_lambda(
    comm,
    rho,
    sens,
    lower,
    upper,
    region::_PETScVolumeRegion{T},
    global_lambda::T,
    sens_scale::T,
) where {T}
    target = region.fraction * T(region.cell_count)
    fzero = _petsc_region_sum(
        comm, rho, sens, lower, upper, region.mask, global_lambda, zero(T)
    )
    fzero <= target && return zero(T)
    hi = max(one(T), sens_scale)
    fhi = _petsc_region_sum(comm, rho, sens, lower, upper, region.mask, global_lambda, hi)
    doublings = 0
    while fhi > target
        hi *= T(2)
        doublings += 1
        doublings > 120 && throw(
            ArgumentError(
                "region volume constraint with fraction $(region.fraction) is infeasible with the current density bounds.",
            ),
        )
        fhi = _petsc_region_sum(
            comm, rho, sens, lower, upper, region.mask, global_lambda, hi
        )
    end
    lo = zero(T)
    for _ in 1:50
        mid = (lo + hi) / T(2)
        fmid = _petsc_region_sum(
            comm, rho, sens, lower, upper, region.mask, global_lambda, mid
        )
        if fmid > target
            lo = mid
        else
            hi = mid
        end
    end
    return hi
end

function _petsc_total_sum(
    comm, rho, sens, lower, upper, region_index, region_lambdas, global_lambda::T
) where {T}
    local_sum = zero(T)
    for e in eachindex(rho)
        ridx = region_index[e]
        lam = global_lambda + (ridx == 0 ? zero(T) : region_lambdas[ridx])
        local_sum += _petsc_oc_candidate(rho[e], sens[e], lower[e], upper[e], lam)
    end
    return MPI.Allreduce(local_sum, +, comm)
end

function _petsc_solve_global_lambda(
    comm, total_cells::Integer, rho, sens, lower, upper, regions, region_index, vf::T
) where {T}
    target = vf * T(total_cells)
    sens_scale = MPI.Allreduce(maximum(sens; init=zero(T)), max, comm)
    function evaluate(lambda0::T)
        region_lambdas = zeros(T, length(regions))
        for (k, region) in enumerate(regions)
            region_lambdas[k] = _petsc_solve_region_lambda(
                comm, rho, sens, lower, upper, region, lambda0, sens_scale
            )
        end
        total = _petsc_total_sum(
            comm, rho, sens, lower, upper, region_index, region_lambdas, lambda0
        )
        return total, region_lambdas
    end
    total0, region_lambdas0 = evaluate(zero(T))
    total0 <= target && return zero(T), region_lambdas0
    hi = max(one(T), sens_scale)
    total_hi, region_lambdas_hi = evaluate(hi)
    doublings = 0
    while total_hi > target
        hi *= T(2)
        doublings += 1
        doublings > 120 && throw(
            ArgumentError(
                "volume_fraction=$vf is infeasible with the current density bounds and regional constraints.",
            ),
        )
        total_hi, region_lambdas_hi = evaluate(hi)
    end
    lo = zero(T)
    for _ in 1:50
        mid = (lo + hi) / T(2)
        total_mid, region_lambdas_mid = evaluate(mid)
        if total_mid > target
            lo = mid
        else
            hi = mid
            region_lambdas_hi = region_lambdas_mid
        end
    end
    return hi, region_lambdas_hi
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
    load_weights=nothing,
    constraints=(),
    petsc_prefix::AbstractString="",
) where {T,D,P}
    prob.active || throw(
        ArgumentError("PETScDMDAProblem has been destroyed; rebuild it before optimizing."),
    )
    total_cells = prod(prob.nels)
    vf = convert(T, volume_fraction)
    (isfinite(vf) && zero(T) < vf <= one(T)) || throw(
        ArgumentError(
            "volume_fraction must be finite and in (0, 1], got $volume_fraction."
        ),
    )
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
    weights = _petsc_load_weights(T, length(prob.load_cases), load_weights)
    regions, region_index = _dmda_region_constraints(prob, constraints)
    fill!(prob.density, vf)
    history = T[]
    compliance = zero(T)
    case_compliances = zeros(T, length(prob.load_cases))
    changed = zero(T)
    inhomogeneous = _dmda_has_inhomogeneous(prob)
    b_cases = [
        _dmda_build_rhs(prob, c; density=prob.density, penalty=p, xmin=xm) for
        c in eachindex(prob.load_cases)
    ]
    A = PETSc.PetscMat(prob.dm)
    u = similar(b_cases[1])
    u_local = nothing
    adjoint_rhs = nothing
    adjoint_solution = nothing
    adjoint_local = nothing
    ksp = nothing
    filtered_density = similar(prob.density)
    filtered_grad = similar(prob.density)
    try
        if inhomogeneous
            u_local = PETSc.local_vec(prob.dm)
            adjoint_rhs = similar(b_cases[1])
            adjoint_solution = similar(b_cases[1])
            adjoint_local = PETSc.local_vec(prob.dm)
        end
        for iter in 1:max_iter
            local_obj = zero(T)
            local_cases = zeros(T, length(b_cases))
            forward_density = if filter === nothing
                prob.density
            else
                apply!(filtered_density, filter, prob.density)
            end
            grad = zeros(T, length(prob.density))
            _dmda_assemble_matrix!(prob, A; density=forward_density, penalty=p, xmin=xm)
            ksp === nothing &&
                (ksp = PETSc.KSP(A; prefix=String(petsc_prefix), ksp_opts...))
            for (c, b) in enumerate(b_cases)
                _dmda_fill_rhs!(b, prob, c; density=forward_density, penalty=p, xmin=xm)
                case_obj, case_grad = _dmda_case_sensitivity!(
                    prob,
                    b,
                    u,
                    u_local,
                    ksp,
                    adjoint_rhs,
                    adjoint_solution,
                    adjoint_local;
                    case_index=c,
                    density=forward_density,
                    penalty=p,
                    xmin=xm,
                    inhomogeneous,
                )
                local_cases[c] = case_obj
                local_obj += weights[c] * case_obj
                grad .+= weights[c] .* case_grad
            end
            if filter !== nothing
                apply!(filtered_grad, filter, grad)
                grad = filtered_grad
            end
            compliance = MPI.Allreduce(local_obj, +, prob.comm)
            case_compliances .= [MPI.Allreduce(v, +, prob.comm) for v in local_cases]
            push!(history, compliance)
            iter == max_iter && break
            new_density = similar(prob.density)
            lower = similar(prob.density)
            upper = similar(prob.density)
            sens = similar(prob.density)
            for e in eachindex(prob.density)
                rho = prob.density[e]
                lower[e] = max(xm, rho - move)
                upper[e] = min(one(T), rho + move)
                sens[e] = max(-grad[e], zero(T))
            end
            global_lambda, region_lambdas = _petsc_solve_global_lambda(
                prob.comm,
                prod(prob.nels),
                prob.density,
                sens,
                lower,
                upper,
                regions,
                region_index,
                vf,
            )
            for e in eachindex(prob.density)
                ridx = region_index[e]
                lam = global_lambda + (ridx == 0 ? zero(T) : region_lambdas[ridx])
                new_density[e] = _petsc_oc_candidate(
                    prob.density[e], sens[e], lower[e], upper[e], lam
                )
            end
            local_change =
                isempty(new_density) ? zero(T) : maximum(abs.(new_density .- prob.density))
            changed = MPI.Allreduce(local_change, max, prob.comm)
            copyto!(prob.density, new_density)
            changed < tol && break
        end
    finally
        adjoint_local === nothing || PETSc.destroy!(adjoint_local)
        adjoint_solution === nothing || PETSc.destroy!(adjoint_solution)
        adjoint_rhs === nothing || PETSc.destroy!(adjoint_rhs)
        u_local === nothing || PETSc.destroy!(u_local)
        ksp === nothing || PETSc.destroy!(ksp)
        PETSc.destroy!(u)
        for b in b_cases
            PETSc.destroy!(b)
        end
        PETSc.destroy!(A)
        own_filter && filter !== nothing && PETSc.destroy!(filter)
    end
    vol = MPI.Allreduce(sum(prob.density), +, prob.comm) / total_cells
    region_volumes = T[]
    for region in regions
        local_sum = zero(T)
        for e in eachindex(prob.density)
            region.mask[e] && (local_sum += prob.density[e])
        end
        push!(region_volumes, MPI.Allreduce(local_sum, +, prob.comm) / T(region.cell_count))
    end
    return (;
        compliance,
        case_compliances,
        load_weights=weights,
        volume_fraction=vol,
        region_volume_fractions=region_volumes,
        iterations=length(history),
        history,
        density=copy(prob.density),
        local_density=prob.density,
    )
end
