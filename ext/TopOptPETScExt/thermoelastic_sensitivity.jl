function _thermo_local_solution(
    prob::PETScDMDAThermoElasticProblem{T,D}, u, u_local
) where {T,D}
    PETSc.global_to_local!(u_local, prob.dm, u)
    ndof = D + 1
    owned = _dmda_owned_nodes_thermo(prob)
    values = Vector{T}(undef, ndof * length(owned))
    PETSc.with_local_array!(u_local; read=true, write=false) do arr
        ug = PETSc.reshape_local_array(arr, prob.dm, ndof)
        pos = 0
        for node in owned
            for comp in 1:ndof
                pos += 1
                values[pos] = ug[comp, node...]
            end
        end
    end
    return values
end

function _thermo_initialize_solution!(
    u, prob::PETScDMDAThermoElasticProblem{T,D}, values
) where {T,D}
    ndof = D + 1
    owned = _dmda_owned_nodes_thermo(prob)
    expected = ndof * length(owned)
    length(values) == expected || throw(
        DimensionMismatch("expected $expected local mixed entries, got $(length(values))."),
    )
    lvec = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do arr
            fill!(arr, zero(T))
            ug = PETSc.reshape_local_array(arr, prob.dm, ndof)
            pos = 0
            for node in owned, comp in 1:ndof
                pos += 1
                ug[comp, node...] = convert(T, values[pos])
            end
        end
        PETSc.local_to_global!(u, prob.dm, lvec; mode=PETSc.INSERT_VALUES)
        PETSc.assemble!(u)
    finally
        PETSc.destroy!(lvec)
    end
    return u
end

function petsc_dmda_thermoelastic_sensitivity(
    prob::PETScDMDAThermoElasticProblem{T,D};
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    load_case::Int=1,
    objective::Symbol=:total,
    objective_vector=nothing,
    field_split::Bool=false,
    ksp_opts=nothing,
) where {T,D}
    prob.active || throw(ArgumentError("PETScDMDAThermoElasticProblem has been destroyed."))
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density has length $(length(density)); expected $(length(prob.density))."
        ),
    )
    objective in (:mechanical, :thermal, :total, :custom, :coupled) || throw(
        ArgumentError(
            "thermoelastic objective must be :mechanical, :thermal, :total, :custom, or :coupled, got $(repr(objective)).",
        ),
    )
    objective == :custom &&
        objective_vector === nothing &&
        throw(ArgumentError("objective=:custom requires objective_vector."))
    objective_vector !== nothing &&
        objective != :custom &&
        throw(ArgumentError("objective_vector is only valid with objective=:custom."))
    lc = clamp(load_case, 1, max(length(prob.load_cases), length(prob.heat_loads)))
    pc = prob.petsclib
    corners = _corner_offsets(Val(D))
    ndof = D + 1
    stencils, masks, fixed_stencils = _dmda_thermo_cell_stencils(prob)
    Bmat, bref = _q1_thermoelastic_B(T, Val(D), prob.sizes, prob.E, prob.nu, prob.alpha)
    A = PETSc.PetscMat(prob.dm)
    rhs = PETSc.global_vec(prob.dm)
    cvec = PETSc.global_vec(prob.dm)
    u = PETSc.global_vec(prob.dm)
    lambda = PETSc.global_vec(prob.dm)
    u_local = PETSc.local_vec(prob.dm)
    lambda_local = PETSc.local_vec(prob.dm)
    ksp = nothing
    split_config = nothing
    try
        PETSc.fill!(rhs, zero(T))
        PETSc.fill!(cvec, zero(T))
        own = PETSc.corners(prob.dm)
        p = convert(T, penalty)
        xm = convert(T, xmin)
        # Build the monolithic forward RHS, including Tref and Dirichlet lift.
        lvec = PETSc.local_vec(prob.dm)
        try
            PETSc.with_local_array!(lvec; read=false, write=true) do larr
                fill!(larr, zero(T))
                lg = PETSc.reshape_local_array(larr, prob.dm, ndof)
                for (e, cell) in enumerate(prob.owned_cells)
                    rho = convert(T, density[e])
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
        finally
            PETSc.destroy!(lvec)
        end
        PETSc.with_local_array!(rhs; read=false, write=true) do rarr
            rg = PETSc.reshape_local_array(rarr, prob.dm, ndof)
            if lc <= length(prob.load_cases)
                for (node, comp, value) in prob.load_cases[lc]
                    _dmda_owned_node(own, node) && (rg[comp, node...] += value)
                end
            end
            if lc <= length(prob.heat_loads)
                for (node, comp, value) in prob.heat_loads[lc]
                    _dmda_owned_node(own, node) && (rg[ndof, node...] += value)
                end
            end
            for node in _dmda_owned_nodes_thermo(prob)
                for comp in 1:D
                    if prob.fixed_u_pred(node, comp)
                        rg[comp, node...] = zero(T)
                    end
                end
                if prob.fixed_T_pred(node, 1)
                    rg[ndof, node...] = convert(
                        T, get(prob.fixed_T_values, (node, 1), zero(T))
                    )
                end
            end
        end
        # Build the objective functional c^T x using external load vectors.
        if objective == :custom
            expected = ndof * length(_dmda_owned_nodes_thermo(prob))
            length(objective_vector) == expected || throw(
                DimensionMismatch(
                    "objective_vector has length $(length(objective_vector)); expected $expected local mixed entries.",
                ),
            )
            _thermo_initialize_solution!(cvec, prob, objective_vector)
        else
            PETSc.with_local_array!(cvec; read=false, write=true) do carr
                cg = PETSc.reshape_local_array(carr, prob.dm, ndof)
                if objective in (:mechanical, :total)
                    if lc <= length(prob.load_cases)
                        for (node, comp, value) in prob.load_cases[lc]
                            _dmda_owned_node(own, node) && (cg[comp, node...] += value)
                        end
                    end
                end
                if objective in (:thermal, :total)
                    if lc <= length(prob.heat_loads)
                        for (node, comp, value) in prob.heat_loads[lc]
                            _dmda_owned_node(own, node) && (cg[ndof, node...] += value)
                        end
                    end
                end
                # :coupled uses the mechanical point load response, including
                # the displacement induced by thermal expansion.
                if objective === :coupled
                    if lc <= length(prob.load_cases)
                        for (node, comp, value) in prob.load_cases[lc]
                            _dmda_owned_node(own, node) && (cg[comp, node...] += value)
                        end
                    end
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
            T_dofs = Int[]
            u_dofs = Int[]
            for point in 0:(nnodes - 1)
                push!(T_dofs, point * ndof + D + 1)
                for comp in 1:D
                    push!(u_dofs, point * ndof + comp)
                end
            end
            if MPI.Comm_size(prob.comm) == 1
                sub_ksp_type, sub_pc_type = :preonly, :lu
            else
                sub_ksp_type, sub_pc_type = :gmres, :jacobi
            end
            split_config = _petsc_setup_thermo_fieldsplit!(
                ksp, [T_dofs, u_dofs]; names=["T", "u"], sub_ksp_type, sub_pc_type
            )
        end
        PETSc.solve!(u, ksp, rhs)
        PETSc.LibPETSc.KSPSolveTranspose(pc, ksp, cvec, lambda)
        PETSc.global_to_local!(u_local, prob.dm, u)
        PETSc.global_to_local!(lambda_local, prob.dm, lambda)
        solution = _thermo_local_solution(prob, u, u_local)
        objective_value = Float64(PETSc.dot(cvec, u))
        p_conv = convert(T, penalty)
        xm_conv = convert(T, xmin)
        grad = zeros(T, length(prob.density))
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, ndof)
            PETSc.with_local_array!(lambda_local; read=true, write=false) do larr
                lg = PETSc.reshape_local_array(larr, prob.dm, ndof)
                for (e, cell) in enumerate(prob.owned_cells)
                    rho = convert(T, density[e])
                    rho_safe = max(rho, xm_conv)
                    px = xm_conv + (one(T) - xm_conv) * rho_safe^p_conv
                    dpx = p_conv * (one(T) - xm_conv) * rho_safe^(p_conv - one(T))
                    xe = zeros(T, length(corners) * ndof)
                    λe = zeros(T, length(corners) * ndof)
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:D
                            xe[(a - 1) * ndof + comp] = ug[comp, node...]
                        end
                        xe[(a - 1) * ndof + ndof] = ug[ndof, node...]
                    end
                    for (a, off) in enumerate(corners)
                        node = ntuple(d -> cell[d] + off[d], Val(D))
                        for comp in 1:ndof
                            λe[(a - 1) * ndof + comp] = lg[comp, node...]
                        end
                    end
                    mask = masks[e]
                    bx = zeros(T, length(xe))
                    bref_vec = zeros(T, length(xe))
                    for (a, _) in enumerate(corners)
                        for comp in 1:D
                            ia = (a - 1) * ndof + comp
                            for (b, _) in enumerate(corners)
                                ibb = (b - 1) * ndof + ndof
                                bx[ia] -= Bmat[(a - 1) * D + comp, b] * xe[ibb]
                            end
                            if !mask[ia]
                                bref_vec[ia] = -prob.Tref * bref[(a - 1) * D + comp]
                            end
                        end
                    end
                    # Elastic block of dA/dpx applied to x_e.
                    for (a, _) in enumerate(corners), (b, _) in enumerate(corners)
                        for α in 1:D, β in 1:D
                            ia = (a - 1) * ndof + α
                            ib = (b - 1) * ndof + β
                            mask[ia] && continue
                            bx[ia] += prob.Ke_u0[(a - 1) * D + α, (b - 1) * D + β] * xe[ib]
                        end
                    end
                    # Thermal block.
                    for (a, _) in enumerate(corners), (b, _) in enumerate(corners)
                        ia = (a - 1) * ndof + ndof
                        ib = (b - 1) * ndof + ndof
                        mask[ia] && continue
                        bx[ia] += prob.Ke_T0[a, b] * xe[ib]
                    end
                    # For fixed rows the residual is x_i - prescribed_value, so
                    # dA/dpx contributions on masked rows vanish.
                    for i in eachindex(bx)
                        mask[i] && (bx[i] = zero(T))
                    end
                    grad[e] = dpx * (dot(λe, bref_vec) - dot(λe, bx))
                end
            end
        end
        return (;
            solution,
            objective=objective_value,
            gradient=grad,
            iterations=Int(PETSc.LibPETSc.KSPGetIterationNumber(pc, ksp)),
            converged_reason=PETSc.converged_reason(ksp),
        )
    finally
        split_config === nothing || PETSc.destroy!(split_config)
        ksp === nothing || PETSc.destroy!(ksp)
        PETSc.destroy!(lambda_local)
        PETSc.destroy!(u_local)
        PETSc.destroy!(lambda)
        PETSc.destroy!(u)
        PETSc.destroy!(cvec)
        PETSc.destroy!(rhs)
        PETSc.destroy!(A)
    end
end
