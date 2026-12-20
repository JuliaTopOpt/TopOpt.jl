function _q1_elasticity_stress_average(
    ::Type{T}, ::Val{D}, dims::NTuple{D,T}, E::T, nu::T, ue::AbstractVector
) where {T,D}
    λ = E * nu / ((one(T) + nu) * (one(T) - T(2) * nu))
    μ = E / (T(2) * (one(T) + nu))
    corners = _corner_offsets(Val(D))
    nb = length(corners)
    signs = [corners[a][d] == 1 ? one(T) : -one(T) for a in 1:nb, d in 1:D]
    gp = -one(T) / sqrt(T(3))
    avg = zeros(T, D, D)
    nqp = 2^D
    for qbits in 0:(nqp - 1)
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
        ε = zeros(T, D, D)
        for a in 1:nb, α in 1:D
            ua = ue[(a - 1) * D + α]
            for i in 1:D, j in 1:D
                ε[i, j] +=
                    T(0.5) *
                    ((i == α ? grads[a][j] : zero(T)) + (j == α ? grads[a][i] : zero(T))) *
                    ua
            end
        end
        tr = sum(ε[i, i] for i in 1:D)
        for i in 1:D, j in 1:D
            avg[i, j] +=
                (λ * tr * (i == j ? one(T) : zero(T)) + T(2) * μ * ε[i, j]) / T(nqp)
        end
    end
    return avg
end

function _petsc_von_mises(stress::AbstractMatrix{T}) where {T}
    D = size(stress, 1)
    if D == 2
        return sqrt(
            stress[1, 1]^2 - stress[1, 1] * stress[2, 2] +
            stress[2, 2]^2 +
            T(3) * stress[1, 2]^2,
        )
    end
    sx, sy, sz = stress[1, 1], stress[2, 2], stress[3, 3]
    return sqrt(
        T(0.5) * ((sx - sy)^2 + (sy - sz)^2 + (sz - sx)^2) +
        T(3) * (stress[1, 2]^2 + stress[2, 3]^2 + stress[3, 1]^2),
    )
end

function _petsc_voigt(stress::AbstractMatrix{T}) where {T}
    D = size(stress, 1)
    if D == 2
        return T[stress[1, 1], stress[2, 2], stress[1, 2]]
    end
    return T[
        stress[1, 1], stress[2, 2], stress[3, 3], stress[1, 2], stress[2, 3], stress[3, 1]
    ]
end

"""
    petsc_dmda_stress(prob; solution=nothing, density=prob.density,
                      penalty=3.0, xmin=1e-3, ksp_opts=...)

Recover the local owned-cell average Cauchy stress and von Mises stress for a
`PETScDMDAProblem` structural solve. If `solution` is omitted, a forward solve
is run with the supplied `density`, `penalty`, `xmin`, and `ksp_opts`. The
returned named tuple contains local-cell `stress` matrices, `stress_voigt`
vectors, `von_mises`, physical cell `centroids`, and the local `solution` used
for recovery.
"""
function petsc_dmda_stress(
    prob::PETScDMDAProblem{T,D,P};
    solution=nothing,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
) where {T,D,P}
    prob.active ||
        throw(ArgumentError("PETScDMDAProblem has been destroyed; rebuild it first."))
    P === LinearElasticity || throw(
        ArgumentError(
            "petsc_dmda_stress requires a structural PETScDMDAProblem, got physics $P."
        ),
    )
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    local_solution = if solution === nothing
        petsc_dmda_forward(prob; density, penalty, xmin, ksp_opts).solution
    else
        solution
    end
    expected = prob.dofs_per_node * length(_dmda_owned_nodes(prob))
    length(local_solution) == expected || throw(
        DimensionMismatch(
            "solution has length $(length(local_solution)); expected $expected local nodal entries.",
        ),
    )
    u = PETSc.global_vec(prob.dm)
    u_local = PETSc.local_vec(prob.dm)
    try
        _dmda_initialize_transient_solution!(u, prob, local_solution)
        PETSc.global_to_local!(u_local, prob.dm, u)
        corners = _corner_offsets(Val(D))
        nb = length(corners)
        ndof = prob.dofs_per_node
        p = convert(T, penalty)
        xm = convert(T, xmin)
        E = prob.E
        nu = prob.nu
        nlocal = length(prob.owned_cells)
        stress = Vector{Matrix{T}}(undef, nlocal)
        voigt = Vector{Vector{T}}(undef, nlocal)
        vm = Vector{T}(undef, nlocal)
        centroids = Vector{NTuple{D,T}}(undef, nlocal)
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            ug = PETSc.reshape_local_array(uarr, prob.dm, ndof)
            for (e, cell) in enumerate(prob.owned_cells)
                ue = Vector{T}(undef, nb * ndof)
                for (a, off) in enumerate(corners)
                    node = ntuple(d -> cell[d] + off[d], Val(D))
                    for comp in 1:ndof
                        ue[(a - 1) * ndof + comp] = ug[comp, node...]
                    end
                end
                rho = convert(T, density[e])
                px = xm + (one(T) - xm) * rho^p
                σ = px .* _q1_elasticity_stress_average(T, Val(D), prob.sizes, E, nu, ue)
                stress[e] = σ
                voigt[e] = _petsc_voigt(σ)
                vm[e] = _petsc_von_mises(σ)
                centroids[e] = ntuple(
                    d -> (convert(T, cell[d]) - one(T) / T(2)) * prob.sizes[d], Val(D)
                )
            end
        end
        return (;
            stress, stress_voigt=voigt, von_mises=vm, centroids, solution=local_solution
        )
    finally
        PETSc.destroy!(u_local)
        PETSc.destroy!(u)
    end
end

function _dmplex_solution_to_ghosted_vec(
    prob::PETScDMPlexProblem{T,D}, solution::AbstractVector
) where {T,D}
    metadata = prob.elementinfo.metadata
    ndof_node = size(metadata.node_dofs, 1)
    owned_nodes = _dmplex_owned_node_ids(prob)
    expected = ndof_node * length(owned_nodes)
    length(solution) == expected || throw(
        DimensionMismatch(
            "solution has length $(length(solution)); expected $expected local nodal entries.",
        ),
    )
    u = PETSc.global_vec(prob.dm)
    lvec = PETSc.local_vec(prob.dm)
    try
        PETSc.with_local_array!(lvec; read=false, write=true) do barr
            return fill!(barr, zero(T))
        end
        pos = 0
        PETSc.with_local_array!(lvec; read=false, write=true) do barr
            for node in owned_nodes, comp in 1:ndof_node
                pos += 1
                sdof = Int(metadata.node_dofs[comp, node])
                lidx = prob.serial_to_local[sdof]
                lidx >= 0 || throw(
                    ArgumentError(
                        "Serial DOF $sdof of node $node is not mapped to the DMPlex local section.",
                    ),
                )
                barr[lidx + 1] = convert(T, solution[pos])
            end
        end
        PETSc.local_to_global!(u, prob.dm, lvec; mode=PETSc.INSERT_VALUES)
        PETSc.assemble!(u)
        PETSc.global_to_local!(lvec, prob.dm, u)
        return u, lvec
    catch
        PETSc.destroy!(lvec)
        PETSc.destroy!(u)
        rethrow()
    end
end

"""
    petsc_dmplex_stress(prob; solution=nothing, density=prob.density,
                        penalty=3.0, xmin=1e-3, ksp_opts=...)

Recover local owned-cell average Cauchy stress and von Mises stress on a
structural `PETScDMPlexProblem` using the Ferrite cell shape gradients.
"""
function petsc_dmplex_stress(
    prob::PETScDMPlexProblem{T,D};
    solution=nothing,
    density=prob.density,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
) where {T,D}
    prob.active ||
        throw(ArgumentError("PETScDMPlexProblem has been destroyed; rebuild it first."))
    prob.penalize_load || throw(
        ArgumentError("petsc_dmplex_stress requires a structural PETScDMPlexProblem.")
    )
    length(density) == length(prob.density) || throw(
        DimensionMismatch(
            "density must have $(length(prob.density)) local entries on this rank, got $(length(density)).",
        ),
    )
    local_solution = if solution === nothing
        petsc_dmplex_forward(prob; density, penalty, xmin, ksp_opts).solution
    else
        solution
    end
    u, u_local = _dmplex_solution_to_ghosted_vec(prob, local_solution)
    grid = prob.problem.ch.dh.grid
    problem = prob.problem
    E = TopOpt.TopOptProblems.getE(problem)
    nu = TopOpt.TopOptProblems.getν(problem)
    λ = E * nu / ((one(T) + nu) * (one(T) - T(2) * nu))
    μ = E / (T(2) * (one(T) + nu))
    metadata = prob.elementinfo.metadata
    ndof_node = size(metadata.node_dofs, 1)
    p = convert(T, penalty)
    xm = convert(T, xmin)
    cv = deepcopy(prob.elementinfo.cellvalues)
    nlocal = length(prob.local_cell_ids)
    stress = Vector{Matrix{T}}(undef, nlocal)
    voigt = Vector{Vector{T}}(undef, nlocal)
    vm = Vector{T}(undef, nlocal)
    centroids = Vector{NTuple{D,T}}(undef, nlocal)
    try
        PETSc.with_local_array!(u_local; read=true, write=false) do uarr
            for (k, cellid) in enumerate(prob.local_cell_ids)
                cell = Ferrite.getcells(grid, cellid)
                coords = zeros(Ferrite.Vec{D,T}, length(cell.nodes))
                Ferrite.getcoordinates!(coords, grid, cellid)
                Ferrite.reinit!(cv, coords)
                sdofs = metadata.cell_dofs[:, cellid]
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
                nqp = Ferrite.getnquadpoints(cv)
                σ = zeros(T, D, D)
                for qp in 1:nqp
                    ε = zeros(T, D, D)
                    for a in 1:Ferrite.getnbasefunctions(cv)
                        ∇N = Ferrite.shape_gradient(cv, qp, a)
                        for comp in 1:ndof_node
                            ucomp = ue[(a - 1) * ndof_node + comp]
                            for j in 1:D
                                ε[comp, j] += T(0.5) * ∇N[j] * ucomp
                                ε[j, comp] += T(0.5) * ∇N[j] * ucomp
                            end
                        end
                    end
                    tr = sum(ε[i, i] for i in 1:D)
                    for i in 1:D, j in 1:D
                        σ[i, j] +=
                            (λ * tr * (i == j ? one(T) : zero(T)) + T(2) * μ * ε[i, j]) /
                            T(nqp)
                    end
                end
                rho = convert(T, density[k])
                px = xm + (one(T) - xm) * rho^p
                σ .*= px
                stress[k] = σ
                voigt[k] = _petsc_voigt(σ)
                vm[k] = _petsc_von_mises(σ)
                c = zeros(T, D)
                for node in cell.nodes
                    x = Ferrite.getnodes(grid, node).x
                    for d in 1:D
                        c[d] += convert(T, x[d])
                    end
                end
                c ./= T(length(cell.nodes))
                centroids[k] = ntuple(d -> c[d], Val(D))
            end
        end
        return (;
            stress,
            stress_voigt=voigt,
            von_mises=vm,
            centroids,
            cell_ids=copy(prob.local_cell_ids),
            solution=local_solution,
        )
    finally
        PETSc.destroy!(u_local)
        PETSc.destroy!(u)
    end
end
