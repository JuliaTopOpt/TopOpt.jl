mutable struct PETScDMDAThermoElasticProblem{T,D}
    nels::NTuple{D,Int}
    sizes::NTuple{D,T}
    E::T
    nu::T
    alpha::T
    Tref::T
    petsclib::Any
    comm::Any
    dm::Any
    nodes::NTuple{D,Int}
    owned_cells::Vector{CartesianIndex{D}}
    Ke_u0::Matrix{T}
    Ke_T0::Matrix{T}
    fixed_u_pred::Any
    fixed_T_pred::Any
    fixed_T_values::Any
    load_cases::Any
    heat_loads::Any
    density::Vector{T}
    active::Bool
end

function _q1_thermoelastic_B(
    ::Type{T}, ::Val{D}, dims::NTuple{D,T}, E::T, nu::T, alpha::T
) where {T,D}
    lambd = E * nu / ((one(T) + nu) * (one(T) - T(2) * nu))
    mu = E / (T(2) * (one(T) + nu))
    beta = alpha * (T(3) * lambd + T(2) * mu)
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    B = zeros(T, nb * D, nb)
    bref = zeros(T, nb * D)
    gp = -one(T) / sqrt(T(3))
    signs = [corners[a][d] == 1 ? one(T) : -one(T) for a in 1:nb, d in 1:D]
    for qbits in 0:(2 ^ D - 1)
        ξ = ntuple(d -> (qbits >> (d - 1)) & 1 == 1 ? gp : -gp, Val(D))
        N = [prod((one(T) + signs[a, d] * ξ[d]) / T(2) for d in 1:D) for a in 1:nb]
        grads = [zeros(T, D) for _ in 1:nb]
        for a in 1:nb, k in 1:D
            val = signs[a, k] / T(2)
            for d in 1:D
                d == k && continue
                val *= (one(T) + signs[a, d] * ξ[d]) / T(2)
            end
            grads[a][k] = (T(2) / dims[k]) * val
        end
        detJ = prod(dims) / T(2)^D
        for a in 1:nb, comp in 1:D
            i = (a - 1) * D + comp
            tr_eps = grads[a][comp]
            bref[i] += detJ * beta * tr_eps
            for b in 1:nb
                B[i, b] += detJ * beta * tr_eps * N[b]
            end
        end
    end
    return B, bref
end

function _build_thermoelastic_dmda(
    nels_t::NTuple{D,Int},
    sizes_t::NTuple{D,T},
    E::T,
    nu::T,
    k::T,
    alpha::T,
    Tref::T,
    fixed_u_pred,
    fixed_T_pred,
    fixed_T_values,
    load_cases,
    heat_loads,
    comm,
    pc,
) where {T,D}
    nodes = ntuple(d -> nels_t[d] + 1, Val(D))
    ndof = D + 1
    da = PETSc.DMDA(
        pc,
        comm,
        ntuple(_ -> PETSc.DM_BOUNDARY_NONE, Val(D)),
        nodes,
        ndof;
        stencil_width=1,
        stencil_type=:box,
    )
    own = PETSc.corners(da)
    owned_cells = CartesianIndex{D}[]
    if all(d -> own.lower[d] <= min(own.upper[d], nels_t[d]), 1:D)
        ranges = ntuple(d -> own.lower[d]:min(own.upper[d], nels_t[d]), Val(D))
        for cell in CartesianIndices(ranges)
            push!(owned_cells, cell)
        end
    end
    density = fill(convert(T, 0.5), length(owned_cells))
    Ke_u0 = _q1_elasticity_stiffness(T, Val(D), sizes_t, E, nu)
    Ke_T0 = _q1_heat_stiffness(T, Val(D), sizes_t, k)
    return PETScDMDAThermoElasticProblem{T,D}(
        nels_t,
        sizes_t,
        E,
        nu,
        alpha,
        Tref,
        pc,
        comm,
        da,
        nodes,
        owned_cells,
        Ke_u0,
        Ke_T0,
        fixed_u_pred,
        fixed_T_pred,
        fixed_T_values,
        load_cases,
        heat_loads,
        density,
        true,
    )
end

function PETSc.destroy!(prob::PETScDMDAThermoElasticProblem)
    prob.active || return nothing
    PETSc.destroy!(prob.dm)
    prob.active = false
    return nothing
end

"""
    PETScDMDAThermoElasticProblem(nels, sizes, E, nu, k; alpha=1e-5, Tref=0.0,
                                  fixed_u=nothing, fixed_T=nothing,
                                  loads=nothing, heat_loads=nothing,
                                  comm=MPI.COMM_WORLD, petsclib=nothing)

Build a monolithic linear thermoelastic Q1 DMDA problem with `D` displacement
components and one temperature component per node. The mechanical equation is
`K_u u - B (T - Tref) = f` and the thermal equation is `K_T T = q`; the
monolithic matrix includes both fields and the one-way thermoelastic coupling.
`fixed_u` follows the structural fixed-DOF specification (homogeneous values);
`fixed_T` follows the heat fixed-DOF specification (nonzero values allowed).
`loads` are mechanical point loads; `heat_loads` are point heat sources.
"""
function PETScDMDAThermoElasticProblem(
    nels::NTuple{D,<:Integer},
    sizes::NTuple{D,Real},
    E::Real,
    nu::Real,
    k::Real;
    alpha::Real=1.0e-5,
    Tref::Real=0.0,
    fixed_u=nothing,
    fixed_T=nothing,
    loads=nothing,
    heat_loads=nothing,
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
) where {D}
    nels_t, sizes_f = _dmda_grid_dims(nels, sizes)
    nodes = ntuple(d -> nels_t[d] + 1, Val(D))
    raw_loads = _dmda_raw_load_cases(loads, nothing, D, nodes)
    raw_heat = _dmda_raw_load_cases(heat_loads, nothing, D, nodes)
    T = promote_type(
        typeof(E),
        typeof(nu),
        typeof(k),
        typeof(alpha),
        typeof(Tref),
        eltype(sizes_f),
        Float64,
    )
    sizes_t = ntuple(d -> convert(T, sizes_f[d]), Val(D))
    fixed_u_pred, _ = _dmda_fixed_spec(fixed_u, D, nodes, T; allow_nonzero=false)
    fixed_T_pred, fixed_T_vals = _dmda_fixed_spec(fixed_T, 1, nodes, T; allow_nonzero=true)
    point_loads = [Tuple{NTuple{D,Int},Int,T}[] for _ in eachindex(raw_loads)]
    for (c, case) in enumerate(raw_loads)
        for (node, comp, value) in _dmda_convert_load_cases(T, [case])[1]
            fixed_u_pred(node, comp) &&
                throw(ArgumentError("mechanical load at fixed DOF node=$node comp=$comp."))
            push!(point_loads[c], (node, comp, value))
        end
    end
    heat_cases = [Tuple{NTuple{D,Int},Int,T}[] for _ in eachindex(raw_heat)]
    for (c, case) in enumerate(raw_heat)
        for (node, _, value) in _dmda_convert_load_cases(T, [case])[1]
            fixed_T_pred(node, 1) &&
                throw(ArgumentError("heat source at fixed temperature node=$node."))
            push!(heat_cases[c], (node, 1, value))
        end
    end
    isempty(point_loads) && (push!(point_loads, Tuple{NTuple{D,Int},Int,T}[]))
    isempty(heat_cases) && (push!(heat_cases, Tuple{NTuple{D,Int},Int,T}[]))
    pc = petsclib === nothing ? _petsc_lib(T) : petsclib
    _ensure_petsc_initialized!(pc)
    return _build_thermoelastic_dmda(
        nels_t,
        sizes_t,
        convert(T, E),
        convert(T, nu),
        convert(T, k),
        convert(T, alpha),
        convert(T, Tref),
        fixed_u_pred,
        fixed_T_pred,
        fixed_T_vals,
        point_loads,
        heat_cases,
        comm,
        pc,
    )
end

function _dmda_thermo_cell_stencils(prob::PETScDMDAThermoElasticProblem{T,D}) where {T,D}
    corners = _corner_offsets(Val(D))
    ndof = D + 1
    stencils = Vector{Vector{PETSc.MatStencil}}(undef, length(prob.owned_cells))
    masks = Vector{BitVector}(undef, length(prob.owned_cells))
    for (e, cell) in enumerate(prob.owned_cells)
        st = PETSc.MatStencil[]
        mask = falses(length(corners) * ndof)
        for (a, off) in enumerate(corners)
            node = ntuple(d -> cell[d] + off[d], Val(D))
            for comp in 1:ndof
                push!(st, _dmda_state_stencil(node, comp))
                idx = (a - 1) * ndof + comp
                mask[idx] =
                    comp <= D ? prob.fixed_u_pred(node, comp) : prob.fixed_T_pred(node, 1)
            end
        end
        stencils[e] = st
        masks[e] = mask
    end
    fixed_stencils = PETSc.MatStencil[]
    for node in _dmda_owned_nodes_thermo(prob), comp in 1:ndof
        fixed = comp <= D ? prob.fixed_u_pred(node, comp) : prob.fixed_T_pred(node, 1)
        fixed && push!(fixed_stencils, _dmda_state_stencil(node, comp))
    end
    return stencils, masks, fixed_stencils
end

function _dmda_owned_nodes_thermo(prob::PETScDMDAThermoElasticProblem{T,D}) where {T,D}
    own = PETSc.corners(prob.dm)
    out = NTuple{D,Int}[]
    all(d -> own.lower[d] <= own.upper[d], 1:D) || return out
    for idx in CartesianIndices(ntuple(d -> own.lower[d]:own.upper[d], Val(D)))
        push!(out, ntuple(d -> Int(idx[d]), Val(D)))
    end
    return out
end

function _dmda_thermo_assemble!(
    prob::PETScDMDAThermoElasticProblem{T,D},
    A,
    B,
    bref,
    stencils,
    masks,
    fixed_stencils;
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
) where {T,D}
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    ndof = D + 1
    p = convert(T, penalty)
    xm = convert(T, xmin)
    PETSc.fill!(A, zero(T))
    for (e, cell) in enumerate(prob.owned_cells)
        rho = convert(T, density[e])
        px = xm + (one(T) - xm) * rho^p
        n = nb * ndof
        Te = zeros(T, n, n)
        # Map elasticity local ordering (corner x D) into mixed (corner x (D+1)).
        for a in 1:nb, b in 1:nb, α in 1:D, β in 1:D
            ia = (a - 1) * ndof + α
            ib = (b - 1) * ndof + β
            Te[ia, ib] += px * prob.Ke_u0[(a - 1) * D + α, (b - 1) * D + β]
        end
        # Thermal block and thermoelastic coupling (T - Tref).
        for a in 1:nb, b in 1:nb
            Te[(a - 1) * ndof + D + 1, (b - 1) * ndof + D + 1] += px * prob.Ke_T0[a, b]
        end
        for a in 1:nb, b in 1:nb, α in 1:D
            ia = (a - 1) * ndof + α
            ib = (b - 1) * ndof + D + 1
            Te[ia, ib] -= px * B[(a - 1) * D + α, b]
        end
        mask = masks[e]
        for i in 1:n
            mask[i] || continue
            for j in 1:n
                Te[i, j] = zero(T)
            end
        end
        PETSc.set_values!(A, stencils[e], stencils[e], Te; mode=PETSc.ADD_VALUES)
    end
    for st in fixed_stencils
        PETSc.set_values!(A, [st], [st], fill(one(T), 1, 1); mode=PETSc.ADD_VALUES)
    end
    PETSc.assemble!(A)
    return A
end

"""
    petsc_dmda_thermoelastic_forward(prob; density=prob.density, penalty=3.0,
                                     xmin=1e-3, load_case=1,
                                     field_split=false, ksp_opts=nothing)

Solve the monolithic DMDA thermoelastic system and return local
`displacement`, `temperature`, and combined `solution` fields, plus `residual`,
`iterations`, and `converged_reason`. With `field_split=true`, the cached KSP is
configured with a multiplicative PETSc field split separating temperature and
displacement blocks.
"""
function petsc_dmda_thermoelastic_forward(
    prob::PETScDMDAThermoElasticProblem{T,D};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
    field_split::Bool=false,
    ksp_opts=nothing,
) where {T,D}
    prob.active || throw(ArgumentError("PETScDMDAThermoElasticProblem has been destroyed."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density has length $(length(density)); expected $(length(prob.density))."
        ),
    )
    lc = clamp(load_case, 1, max(length(prob.load_cases), length(prob.heat_loads)))
    pc = prob.petsclib
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    ndof = D + 1
    stencils, masks, fixed_stencils = _dmda_thermo_cell_stencils(prob)
    Bmat, bref = _q1_thermoelastic_B(T, Val(D), prob.sizes, prob.E, prob.nu, prob.alpha)
    A = PETSc.PetscMat(prob.dm)
    rhs = PETSc.global_vec(prob.dm)
    u = nothing
    lvec = nothing
    ksp = nothing
    split_config = nothing
    try
        fill!(rhs, zero(T))
        own = PETSc.corners(prob.dm)
        # Mechanical reference temperature load (-Tref * b_ref) plus point loads.
        lvec = PETSc.local_vec(prob.dm)
        PETSc.with_local_array!(lvec; read=false, write=true) do larr
            fill!(larr, zero(T))
            lg = PETSc.reshape_local_array(larr, prob.dm, ndof)
            for (e, cell) in enumerate(prob.owned_cells)
                rho = convert(T, density[e])
                p = convert(T, penalty)
                xm = convert(T, xmin)
                px = xm + (one(T) - xm) * rho^p
                for (a, off) in enumerate(corners)
                    node = ntuple(d -> cell[d] + off[d], Val(D))
                    for comp in 1:D
                        lg[comp, node...] -= px * prob.Tref * bref[(a - 1) * D + comp]
                    end
                end
            end
        end
        PETSc.local_to_global!(rhs, prob.dm, lvec; mode=PETSc.ADD_VALUES)
        PETSc.assemble!(rhs)
        PETSc.with_local_array!(rhs; read=false, write=true) do rarr
            rg = PETSc.reshape_local_array(rarr, prob.dm, ndof)
            if lc <= length(prob.load_cases)
                for (node, comp, value) in prob.load_cases[lc]
                    _dmda_owned_node(own, node) && (rg[comp, node...] += value)
                end
            end
            if lc <= length(prob.heat_loads)
                for (node, comp, value) in prob.heat_loads[lc]
                    _dmda_owned_node(own, node) && (rg[D + 1, node...] += value)
                end
            end
            for node in _dmda_owned_nodes_thermo(prob)
                for comp in 1:D
                    if prob.fixed_u_pred(node, comp)
                        rg[comp, node...] = zero(T)
                    end
                end
                if prob.fixed_T_pred(node, 1)
                    rg[D + 1, node...] = convert(
                        T, get(prob.fixed_T_values, (node, 1), zero(T))
                    )
                end
            end
        end
        _dmda_thermo_assemble!(
            prob, A, Bmat, bref, stencils, masks, fixed_stencils; density, penalty, xmin
        )
        opts = if ksp_opts === nothing
            if field_split
                (; ksp_type="gmres", pc_type="fieldsplit", ksp_rtol=1.0e-10)
            else
                (; ksp_type="preonly", pc_type="lu", ksp_rtol=1.0e-10)
            end
        else
            ksp_opts
        end
        ksp = PETSc.KSP(A; opts...)
        if field_split
            nnodes = prod(prob.nodes)
            total_dofs = nnodes * ndof
            T_dofs = Int[]
            u_dofs = Int[]
            for point in 0:(nnodes - 1)
                push!(T_dofs, point * ndof + D + 1)
                for comp in 1:D
                    push!(u_dofs, point * ndof + comp)
                end
            end
            if MPI.Comm_size(prob.comm) == 1
                sub_ksp_type = :preonly
                sub_pc_type = :lu
            else
                sub_ksp_type = :gmres
                sub_pc_type = :jacobi
            end
            split_config = _petsc_setup_thermo_fieldsplit!(
                ksp, [T_dofs, u_dofs]; names=["T", "u"], sub_ksp_type, sub_pc_type
            )
        end
        u = similar(rhs)
        PETSc.solve!(u, ksp, rhs)
        uloc = PETSc.local_vec(prob.dm)
        try
            PETSc.global_to_local!(uloc, prob.dm, u)
            owned = _dmda_owned_nodes_thermo(prob)
            displacement = Vector{T}(undef, D * length(owned))
            temperature = Vector{T}(undef, length(owned))
            solution = Vector{T}(undef, ndof * length(owned))
            PETSc.with_local_array!(uloc; read=true, write=false) do arr
                ug = PETSc.reshape_local_array(arr, prob.dm, ndof)
                pos = 0
                tpos = 0
                for node in owned
                    for comp in 1:D
                        pos += 1
                        displacement[pos] = ug[comp, node...]
                        solution[(tpos) * ndof + comp] = ug[comp, node...]
                    end
                    tpos += 1
                    temperature[tpos] = ug[D + 1, node...]
                    solution[(tpos - 1) * ndof + D + 1] = ug[D + 1, node...]
                end
            end
            return (;
                solution,
                displacement,
                temperature,
                iterations=Int(PETSc.LibPETSc.KSPGetIterationNumber(pc, ksp)),
                converged_reason=PETSc.converged_reason(ksp),
            )
        finally
            PETSc.destroy!(uloc)
        end
    finally
        ksp === nothing || PETSc.destroy!(ksp)
        split_config === nothing || PETSc.destroy!(split_config)
        u === nothing || PETSc.destroy!(u)
        lvec === nothing || PETSc.destroy!(lvec)
        PETSc.destroy!(rhs)
        PETSc.destroy!(A)
    end
end

# Install a field split on a raw KSP using the extension's config helper while
# preserving its index sets for the lifetime of the local solve.
function _petsc_setup_thermo_fieldsplit!(
    ksp, splits; names, sub_ksp_type=:preonly, sub_pc_type=:lu
)
    config = petsc_field_split!(
        ksp, splits; names, split_type=:multiplicative, sub_ksp_type, sub_pc_type
    )
    return config
end
