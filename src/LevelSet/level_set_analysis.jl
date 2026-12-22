# Gauss-point compliance/stress sensitivities and boundary least-squares
# projection for the shared-FEA level-set driver.
#
# The level-set geometric primitives come from TopOpt.OpenLSTO, while the
# structural response and element data come from TopOpt's shared
# StiffnessTopOptProblem/FEASolver. The plane-stress quadratic forms below are
# algebraically identical to OpenLSTO's 4x4 C/V representation.

function _level_set_material_constants(E, ν)
    T = promote_type(typeof(float(E)), typeof(float(ν)))
    Et = convert(T, E)
    νt = convert(T, ν)
    Cps =
        Et / (one(T) - νt^2) * T[
            one(T) νt zero(T)
            νt one(T) zero(T)
            zero(T) zero(T) (one(T) - νt) / 2
        ]
    V3 = T[
        one(T) -one(T) / 2 zero(T)
        -one(T) / 2 one(T) zero(T)
        zero(T) zero(T) T(3)
    ]
    return Et, νt, Cps, V3
end

# B matrices (4 x 8) at OpenLSTO's four 2x2 Gauss points in the element DOF
# order [u1x, u1y, ..., u4x, u4y] with nodes ordered bottom-left, bottom-right,
# top-right, top-left.
function _level_set_B_matrices(problem::StiffnessTopOptProblem)
    dim = TopOptProblems.getdim(problem)
    dim == 2 || throw(
        ArgumentError(
            "level_set sensitivity analysis only supports 2D problems, got $dim."
        ),
    )
    T = TopOptProblems.floattype(problem)::Type
    rect_grid = _require_rect_grid(problem)
    sx = T(rect_grid.sizes[1])
    sy = T(rect_grid.sizes[2])
    gp = inv(sqrt(T(3)))
    gauss_points = ((-gp, -gp), (gp, -gp), (-gp, gp), (gp, gp))
    natural = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    Bs = Vector{Matrix{T}}(undef, 4)
    B_int = zeros(T, 4, 8)
    detJ = sx * sy / 4
    for (q, (xi, eta)) in enumerate(gauss_points)
        B = zeros(T, 4, 8)
        for (a, (xi_a, eta_a)) in enumerate(natural)
            dN_dxi = T(0.25) * T(xi_a) * (1 + T(eta_a) * eta)
            dN_deta = T(0.25) * T(eta_a) * (1 + T(xi_a) * xi)
            gx = dN_dxi * 2 / sx
            gy = dN_deta * 2 / sy
            B[1, 2a - 1] = gx
            B[2, 2a - 1] = gy
            B[3, 2a] = gx
            B[4, 2a] = gy
        end
        Bs[q] = B
        B_int .+= B .* detJ
    end
    return Bs, B_int
end

function _level_set_cell_geometry(problem::StiffnessTopOptProblem)
    T = TopOptProblems.floattype(problem)
    rect_grid = _require_rect_grid(problem)
    nels = rect_grid.nels
    nelx, nely = nels[1], nels[2]
    sx = T(rect_grid.sizes[1])
    sy = T(rect_grid.sizes[2])
    gp = inv(sqrt(T(3)))
    gauss_points = ((-gp, -gp), (gp, -gp), (-gp, gp), (gp, gp))
    n = nelx * nely
    gauss_coords = Vector{NTuple{4,NTuple{2,T}}}(undef, n)
    centroids = Vector{NTuple{2,T}}(undef, n)
    for e in 1:n
        ix = (e - 1) % nelx
        iy = (e - 1) ÷ nelx
        x0 = T(ix) * sx
        y0 = T(iy) * sy
        coords = ntuple(4) do q
            xi, eta = gauss_points[q]
            return (x0 + (T(0.5) * (xi + 1)) * sx, y0 + (T(0.5) * (eta + 1)) * sy)
        end
        gauss_coords[e] = coords
        centroids[e] = (x0 + sx / 2, y0 + sy / 2)
    end
    return gauss_coords, centroids
end

function _level_set_cell_dofs(problem::StiffnessTopOptProblem)
    dim = TopOptProblems.getdim(problem)
    dim == 2 ||
        throw(ArgumentError("level_set cell dofs only support 2D problems, got $dim."))
    cell_nodes = _level_set_cell_nodes(problem)
    node_perm = level_set_node_permutation(problem)
    ls_to_ferrite_node = invperm(node_perm)
    node_dofs = problem.metadata.node_dofs
    ncell = size(cell_nodes, 2)
    dofs = zeros(Int, 8, ncell)
    for e in 1:ncell
        for a in 1:4
            node_ls = cell_nodes[a, e]
            node_f = ls_to_ferrite_node[node_ls]
            dofs[2a - 1, e] = node_dofs[1, node_f]
            dofs[2a, e] = node_dofs[2, node_f]
        end
    end
    return dofs
end

"""
    LevelSetSensitivityAnalysis(problem, solver)

Compute element-area-fraction shape sensitivities at the four 2×2 Gauss points
of each level-set cell, using the shared `StiffnessTopOptProblem` solution in
`solver`. The analyzer also stores exact element-density sensitivities in
`element_sensitivities` for the local-perturbation boundary mapping and
provides `compute_gauss_point_stress_sensitivities!` for the Gauss-point
p-norm stress variant. Used by the level-set drivers in `TopOpt.LevelSet`.
"""
mutable struct LevelSetSensitivityAnalysis{T,TProb,TSolver}
    problem::TProb
    solver::TSolver
    Cps::Matrix{T}
    V3::Matrix{T}
    Bs::Vector{Matrix{T}}
    B_int::Matrix{T}
    M_int::Matrix{T}
    gauss_coords::Vector{NTuple{4,NTuple{2,T}}}
    centroids::Vector{NTuple{2,T}}
    gauss_detJ::T
    cell_dofs::Matrix{Int}
    nels::NTuple{2,Int}
    alpha::Vector{T}
    sensitivities::Vector{Vector{T}}
    sensitivity_component1::Vector{Vector{T}}
    sensitivity_component2::Vector{Vector{T}}
    von_mises::Vector{Vector{T}}
    von_mises_max::T
    objective::T
    element_sensitivities::Vector{T}
    ls_normal::Matrix{T}
    ls_rhs::Matrix{T}
    f_adj::Vector{T}
    u_adj::Vector{T}
    ue::Vector{T}
    ue_adj::Vector{T}
    Bu::Vector{T}
    Bu_adj::Vector{T}
    evec::Vector{T}
    evec_adj::Vector{T}
    tmp3::Vector{T}
    lambda_i::Vector{T}
end

function LevelSetSensitivityAnalysis(
    problem::StiffnessTopOptProblem, solver::AbstractFEASolver
)
    T = TopOptProblems.floattype(problem)
    T === Float64 || throw(
        ArgumentError("LevelSetSensitivityAnalysis requires a Float64 problem, got $T.")
    )
    TopOptProblems.getplanestress(problem) || throw(
        ArgumentError(
            "LevelSetSensitivityAnalysis assumes the 2D plane-stress constitutive law; set planestress=true on the problem.",
        ),
    )
    E, ν, Cps, V3 = _level_set_material_constants(
        TopOptProblems.getE(problem), TopOptProblems.getν(problem)
    )
    Bs, B_int = _level_set_B_matrices(problem)
    P = T[1 0 0 0; 0 0 0 1; 0 1 1 0]
    M_int = P * B_int
    gauss_coords, centroids = _level_set_cell_geometry(problem)
    rect_grid = _require_rect_grid(problem)
    gauss_detJ = T(rect_grid.sizes[1]) * T(rect_grid.sizes[2]) / T(4)
    cell_dofs = _level_set_cell_dofs(problem)
    ncell = size(cell_dofs, 2)
    ndof = length(solver.u)
    return LevelSetSensitivityAnalysis{T,typeof(problem),typeof(solver)}(
        problem,
        solver,
        Cps,
        V3,
        Bs,
        B_int,
        M_int,
        gauss_coords,
        centroids,
        gauss_detJ,
        cell_dofs,
        rect_grid.nels,
        zeros(T, ncell),
        [zeros(T, 4) for _ in 1:ncell],
        [zeros(T, 4) for _ in 1:ncell],
        [zeros(T, 4) for _ in 1:ncell],
        [zeros(T, 4) for _ in 1:ncell],
        zero(T),
        zero(T),
        zeros(T, ncell),
        zeros(T, 6, 6),
        zeros(T, 6, 2),
        zeros(T, ndof),
        zeros(T, ndof),
        zeros(T, 8),
        zeros(T, 8),
        zeros(T, 4),
        zeros(T, 4),
        zeros(T, 3),
        zeros(T, 3),
        zeros(T, 3),
        zeros(T, 8),
    )
end

function set_area_fractions!(
    sens::LevelSetSensitivityAnalysis, area_fractions_ls::AbstractVector
)
    length(area_fractions_ls) == length(sens.alpha) || throw(
        DimensionMismatch(
            "set_area_fractions!: expected $(length(sens.alpha)) level-set cells, got $(length(area_fractions_ls)).",
        ),
    )
    copyto!(sens.alpha, area_fractions_ls)
    sens.solver.vars .= to_ferrite_cells(sens.problem, area_fractions_ls)
    return sens
end

function _solve_forward!(sens::LevelSetSensitivityAnalysis)
    sens.solver()
    return sens.solver.u
end

function _solve_adjoint!(sens::LevelSetSensitivityAnalysis)
    for d in sens.problem.ch.prescribed_dofs
        sens.f_adj[d] = zero(eltype(sens.f_adj))
    end
    sens.solver(
        true;
        assemble_K=false,
        assemble_f=false,
        rhs=sens.f_adj,
        lhs=sens.u_adj,
        apply_inhomogeneous=false,
    )
    return sens.u_adj
end

"""
    compute_compliance_sensitivities!(sens)

Compute the compliance shape sensitivity at each Gauss point: the
strain-energy density times the area fraction. Sets `sens.objective` to the
compliance.
"""
function compute_compliance_sensitivities!(sens::LevelSetSensitivityAnalysis{T}) where {T}
    u = sens.solver.u
    ncell = length(sens.alpha)
    detJ = sens.gauss_detJ
    for e in 1:ncell
        fill!(sens.sensitivities[e], zero(T))
        fill!(sens.sensitivity_component1[e], zero(T))
        fill!(sens.sensitivity_component2[e], zero(T))
        for i in 1:8
            sens.ue[i] = u[sens.cell_dofs[i, e]]
        end
        energy = zero(T)
        af = sens.alpha[e]
        for j in 1:4
            mul!(sens.Bu, sens.Bs[j], sens.ue)
            sens.evec[1] = sens.Bu[1]
            sens.evec[2] = sens.Bu[4]
            sens.evec[3] = sens.Bu[2] + sens.Bu[3]
            mul!(sens.tmp3, sens.Cps, sens.evec)
            stress_strain = dot(sens.evec, sens.tmp3)
            energy += detJ * stress_strain
            if af > T(0.1)
                sens.sensitivities[e][j] = -stress_strain * af
            end
        end
        sens.element_sensitivities[e] = -energy
    end
    sens.objective = dot(sens.solver.globalinfo.f, u)
    return sens.objective
end

function _von_mises_from_stress(σ, V3)
    return sqrt(dot(σ, V3 * σ))
end

"""
    compute_stress_sensitivities!(sens, p_norm)

Compute the p-norm von Mises stress objective `(Σ (ρ_e σ_vm)^p)^(1/p)` and
its adjoint-based sensitivity at each Gauss point. Sets `sens.objective` and
`sens.von_mises_max`.
"""
function compute_stress_sensitivities!(
    sens::LevelSetSensitivityAnalysis{T}, p_norm::Real
) where {T}
    p = T(p_norm)
    u = sens.solver.u
    ncell = length(sens.alpha)
    V3 = sens.V3
    Cps = sens.Cps
    sens.objective = zero(T)
    sens.von_mises_max = zero(T)
    fill!(sens.f_adj, zero(T))

    for e in 1:ncell
        af = sens.alpha[e]
        af <= T(0.1) && continue
        for i in 1:8
            sens.ue[i] = u[sens.cell_dofs[i, e]]
        end
        mul!(sens.evec, sens.M_int, sens.ue)
        mul!(sens.tmp3, Cps, sens.evec)
        Tvm = _von_mises_from_stress(sens.tmp3, V3)
        af_Tvm = af * Tvm
        sens.objective += af_Tvm^p
        if af_Tvm > sens.von_mises_max
            sens.von_mises_max = af_Tvm
        end
        # lambda_i = M_int' * Cps * V3 * Cps * eint
        mul!(sens.evec, V3, sens.tmp3)
        mul!(sens.evec_adj, Cps, sens.evec)
        mul!(sens.lambda_i, transpose(sens.M_int), sens.evec_adj)
        factor = -p * Tvm^(p - 2)
        for i in 1:8
            sens.f_adj[sens.cell_dofs[i, e]] += factor * sens.lambda_i[i]
        end
    end
    sens.objective = sens.objective^(1 / p)

    _solve_adjoint!(sens)
    u_adj = sens.u_adj
    for e in 1:ncell
        af = sens.alpha[e]
        if af <= T(0.1)
            for j in 1:4
                sens.sensitivities[e][j] = zero(T)
                sens.sensitivity_component1[e][j] = zero(T)
                sens.sensitivity_component2[e][j] = zero(T)
            end
            continue
        end
        for i in 1:8
            sens.ue[i] = u[sens.cell_dofs[i, e]]
            sens.ue_adj[i] = u_adj[sens.cell_dofs[i, e]]
        end
        for j in 1:4
            mul!(sens.Bu, sens.Bs[j], sens.ue)
            mul!(sens.Bu_adj, sens.Bs[j], sens.ue_adj)
            sens.evec[1] = sens.Bu[1]
            sens.evec[2] = sens.Bu[4]
            sens.evec[3] = sens.Bu[2] + sens.Bu[3]
            sens.evec_adj[1] = sens.Bu_adj[1]
            sens.evec_adj[2] = sens.Bu_adj[4]
            sens.evec_adj[3] = sens.Bu_adj[2] + sens.Bu_adj[3]
            mul!(sens.tmp3, Cps, sens.evec)
            stress_strain_adj = dot(sens.evec, Cps * sens.evec_adj)
            von_mises = _von_mises_from_stress(sens.tmp3, V3)
            sens.von_mises[e][j] = von_mises
            sens.sensitivities[e][j] =
                sens.objective^(1 - p) * (von_mises^p + stress_strain_adj) / p
            sens.sensitivity_component1[e][j] = von_mises * af
            sens.sensitivity_component2[e][j] = stress_strain_adj * af
        end
    end

    # Exact element-density sensitivities of the same thresholded
    # element-average objective, for the local-perturbation mapping.
    fill!(sens.f_adj, zero(T))
    J = sens.objective
    Jpow = J^(one(T) - p)
    detJ = sens.gauss_detJ
    for e in 1:ncell
        af = sens.alpha[e]
        af <= T(0.1) && continue
        for i in 1:8
            sens.ue[i] = u[sens.cell_dofs[i, e]]
        end
        mul!(sens.evec, sens.M_int, sens.ue)
        mul!(sens.tmp3, Cps, sens.evec)
        Tvm = _von_mises_from_stress(sens.tmp3, V3)
        mul!(sens.evec, V3, sens.tmp3)
        mul!(sens.evec_adj, Cps, sens.evec)
        mul!(sens.lambda_i, transpose(sens.M_int), sens.evec_adj)
        coeff = Jpow * af^p * Tvm^(p - 2)
        for i in 1:8
            sens.f_adj[sens.cell_dofs[i, e]] += coeff * sens.lambda_i[i]
        end
    end
    _solve_adjoint!(sens)
    u_adj = sens.u_adj
    for e in 1:ncell
        af = sens.alpha[e]
        direct = zero(T)
        if af > T(0.1)
            for i in 1:8
                sens.ue[i] = u[sens.cell_dofs[i, e]]
            end
            mul!(sens.evec, sens.M_int, sens.ue)
            mul!(sens.tmp3, Cps, sens.evec)
            Tvm = _von_mises_from_stress(sens.tmp3, V3)
            direct = Jpow * af^(p - 1) * Tvm^p
        end
        for i in 1:8
            sens.ue[i] = u[sens.cell_dofs[i, e]]
            sens.ue_adj[i] = u_adj[sens.cell_dofs[i, e]]
        end
        adjoint_term = zero(T)
        for j in 1:4
            mul!(sens.Bu, sens.Bs[j], sens.ue)
            mul!(sens.Bu_adj, sens.Bs[j], sens.ue_adj)
            sens.evec[1] = sens.Bu[1]
            sens.evec[2] = sens.Bu[4]
            sens.evec[3] = sens.Bu[2] + sens.Bu[3]
            sens.evec_adj[1] = sens.Bu_adj[1]
            sens.evec_adj[2] = sens.Bu_adj[4]
            sens.evec_adj[3] = sens.Bu_adj[2] + sens.Bu_adj[3]
            mul!(sens.tmp3, Cps, sens.evec)
            adjoint_term += detJ * dot(sens.evec_adj, sens.tmp3)
        end
        sens.element_sensitivities[e] = direct - adjoint_term
    end
    return sens.objective
end

"""
    compute_gauss_point_stress_sensitivities!(sens, p_norm;
        weight_exponent=1.0, area_threshold=0.0)

Compute the Gauss-point p-norm von Mises stress

    J = (Σ_e Σ_g w_g detJ (α_e^weight_exponent σ_vm,eg)^p)^(1/p)

and the exact element-density sensitivities `dJ/dα_e` stored in
`sens.element_sensitivities`. The von Mises stress `σ_vm,eg` is the microscopic
element stress (Young's modulus times strain) at Gauss point `g`; the density
weight is applied explicitly as in the ParaLeSTO/VDB-LSTO Gauss-point stress
formulation. With `weight_exponent=1` and `area_threshold=0` this is the
density-dependent stress integral of the thesis; with
`weight_exponent=2/p_norm` the density power inside the p-norm is two, matching
the ParaLeSTO C++ stress relaxation. The adjoint gradient differentiates
through the shared `FEASolver` equilibrium and includes the explicit density
weight derivative.
"""
function compute_gauss_point_stress_sensitivities!(
    sens::LevelSetSensitivityAnalysis{T},
    p_norm::Real;
    weight_exponent::Real=1.0,
    area_threshold::Real=0.0,
) where {T}
    p = T(p_norm)
    q = T(weight_exponent)
    threshold = T(area_threshold)
    p > zero(T) || throw(ArgumentError("p_norm must be positive, got $p_norm."))
    q >= zero(T) ||
        throw(ArgumentError("weight_exponent must be nonnegative, got $weight_exponent."))
    threshold >= zero(T) ||
        throw(ArgumentError("area_threshold must be nonnegative, got $area_threshold."))

    u = sens.solver.u
    ncell = length(sens.alpha)
    detJ = sens.gauss_detJ
    Cps = sens.Cps
    V3 = sens.V3
    sens.objective = zero(T)
    sens.von_mises_max = zero(T)
    fill!(sens.f_adj, zero(T))
    fill!(sens.element_sensitivities, zero(T))

    S = zero(T)
    for e in 1:ncell
        fill!(sens.von_mises[e], zero(T))
        fill!(sens.sensitivities[e], zero(T))
        fill!(sens.sensitivity_component1[e], zero(T))
        fill!(sens.sensitivity_component2[e], zero(T))
        af = sens.alpha[e]
        af <= threshold && continue
        for i in 1:8
            sens.ue[i] = u[sens.cell_dofs[i, e]]
        end
        stress_weight = q == one(T) ? af : af^q
        for j in 1:4
            mul!(sens.Bu, sens.Bs[j], sens.ue)
            sens.evec[1] = sens.Bu[1]
            sens.evec[2] = sens.Bu[4]
            sens.evec[3] = sens.Bu[2] + sens.Bu[3]
            mul!(sens.tmp3, Cps, sens.evec)
            vm = _von_mises_from_stress(sens.tmp3, V3)
            sens.von_mises[e][j] = vm
            weighted_stress = stress_weight * vm
            sens.sensitivity_component1[e][j] = weighted_stress
            if weighted_stress > sens.von_mises_max
                sens.von_mises_max = weighted_stress
            end
            S += detJ * weighted_stress^p
        end
    end

    sens.objective = iszero(S) ? zero(T) : S^(inv(p))
    iszero(S) && return sens.objective
    J = sens.objective
    Jpow = J^(one(T) - p)

    # Adjoint load g_u = ∂J/∂u, then K λ = g_u.
    for e in 1:ncell
        af = sens.alpha[e]
        af <= threshold && continue
        for i in 1:8
            sens.ue[i] = u[sens.cell_dofs[i, e]]
        end
        stress_weight = q == one(T) ? af : af^q
        weight_p = stress_weight^p
        for j in 1:4
            vm = sens.von_mises[e][j]
            iszero(vm) && continue
            B = sens.Bs[j]
            mul!(sens.Bu, B, sens.ue)
            sens.evec[1] = sens.Bu[1]
            sens.evec[2] = sens.Bu[4]
            sens.evec[3] = sens.Bu[2] + sens.Bu[3]
            mul!(sens.tmp3, Cps, sens.evec)
            mul!(sens.evec, V3, sens.tmp3)
            mul!(sens.evec_adj, Cps, sens.evec)
            pvec1 = sens.evec_adj[1]
            pvec2 = sens.evec_adj[3]
            pvec3 = sens.evec_adj[3]
            pvec4 = sens.evec_adj[2]
            coeff = Jpow * detJ * weight_p * vm^(p - T(2))
            for i in 1:8
                lambda_i =
                    B[1, i] * pvec1 + B[2, i] * pvec2 + B[3, i] * pvec3 + B[4, i] * pvec4
                sens.f_adj[sens.cell_dofs[i, e]] += coeff * lambda_i
            end
        end
    end
    _solve_adjoint!(sens)
    u_adj = sens.u_adj

    for e in 1:ncell
        af = sens.alpha[e]
        sp = zero(T)
        if af > threshold
            for j in 1:4
                sp += detJ * sens.von_mises[e][j]^p
            end
        end
        direct = zero(T)
        if af > threshold && !iszero(q)
            direct = Jpow * q * af^(q * p - one(T)) * sp
        end
        for i in 1:8
            sens.ue[i] = u[sens.cell_dofs[i, e]]
            sens.ue_adj[i] = u_adj[sens.cell_dofs[i, e]]
        end
        adjoint_term = zero(T)
        for j in 1:4
            mul!(sens.Bu, sens.Bs[j], sens.ue)
            mul!(sens.Bu_adj, sens.Bs[j], sens.ue_adj)
            sens.evec[1] = sens.Bu[1]
            sens.evec[2] = sens.Bu[4]
            sens.evec[3] = sens.Bu[2] + sens.Bu[3]
            sens.evec_adj[1] = sens.Bu_adj[1]
            sens.evec_adj[2] = sens.Bu_adj[4]
            sens.evec_adj[3] = sens.Bu_adj[2] + sens.Bu_adj[3]
            mul!(sens.tmp3, Cps, sens.evec)
            adjoint_term += detJ * dot(sens.evec_adj, sens.tmp3)
        end
        sens.element_sensitivities[e] = direct - adjoint_term
    end
    return sens.objective
end

function _accumulate_boundary_sensitivities!(
    sens::LevelSetSensitivityAnalysis{T},
    px::T,
    py::T,
    field1::Vector{Vector{T}},
    field2::Union{Nothing,Vector{Vector{T}}},
    radius::T,
) where {T}
    nelx, nely = sens.nels
    M = sens.ls_normal
    rhs = sens.ls_rhs
    fill!(M, zero(T))
    fill!(rhs, zero(T))
    r2 = radius * radius
    rfar = T(1.5) * radius
    exmin = max(0, floor(Int, px - rfar - T(0.5)))
    exmax = min(nelx - 1, ceil(Int, px + rfar - T(0.5)))
    eymin = max(0, floor(Int, py - rfar - T(0.5)))
    eymax = min(nely - 1, ceil(Int, py + rfar - T(0.5)))
    npts = 0
    for ey in eymin:eymax
        row_base = ey * nelx
        for ex in exmin:exmax
            e = row_base + ex + 1
            centroid = sens.centroids[e]
            if abs(centroid[1] - px) > rfar || abs(centroid[2] - py) > rfar
                continue
            end
            af = sens.alpha[e]
            gps = sens.gauss_coords[e]
            f1 = field1[e]
            f2 = field2 === nothing ? nothing : field2[e]
            for j in 1:4
                gp = gps[j]
                xb = gp[1] - px
                yb = gp[2] - py
                d2 = xb * xb + yb * yb
                if d2 < r2
                    distance = sqrt(d2)
                    w = af / distance
                    row = (w, xb * w, yb * w, xb * yb * w, xb * xb * w, yb * yb * w)
                    b1 = f1[j] * w
                    b2 = f2 === nothing ? zero(T) : f2[j] * w
                    for a in 1:6
                        ra = row[a]
                        for b in 1:6
                            M[a, b] += ra * row[b]
                        end
                        rhs[a, 1] += ra * b1
                        if f2 !== nothing
                            rhs[a, 2] += ra * b2
                        end
                    end
                    npts += 1
                end
            end
        end
    end
    return npts
end

function _solve_normal_equations!(M::Matrix{T}, rhs::Matrix{T}, nrhs::Int) where {T}
    n = size(M, 1)
    for k in 1:n
        piv = k
        maxabs = abs(M[k, k])
        for i in (k + 1):n
            a = abs(M[i, k])
            if a > maxabs
                maxabs = a
                piv = i
            end
        end
        (isfinite(maxabs) && maxabs > zero(T)) || throw(SingularException(k))
        if piv != k
            for j in k:n
                tmp = M[k, j]
                M[k, j] = M[piv, j]
                M[piv, j] = tmp
            end
            for col in 1:nrhs
                tmp = rhs[k, col]
                rhs[k, col] = rhs[piv, col]
                rhs[piv, col] = tmp
            end
        end
        pivot = M[k, k]
        for i in (k + 1):n
            factor = M[i, k] / pivot
            M[i, k] = zero(T)
            for j in (k + 1):n
                M[i, j] -= factor * M[k, j]
            end
            for col in 1:nrhs
                rhs[i, col] -= factor * rhs[k, col]
            end
        end
    end
    for col in 1:nrhs
        for i in n:-1:1
            s = rhs[i, col]
            for j in (i + 1):n
                s -= M[i, j] * rhs[j, col]
            end
            rhs[i, col] = s / M[i, i]
        end
    end
    return rhs
end

function compute_boundary_sensitivity(
    sens::LevelSetSensitivityAnalysis{T},
    x::Real,
    y::Real;
    radius::Real=2.0,
    indicator::Integer=0,
    p_norm::Real=6.0,
) where {T}
    px = T(x)
    py = T(y)
    r = T(radius)
    if indicator == 0
        npts = _accumulate_boundary_sensitivities!(
            sens, px, py, sens.sensitivities, nothing, r
        )
        npts < 10 && return zero(T)
        _solve_normal_equations!(sens.ls_normal, sens.ls_rhs, 1)
        return sens.ls_rhs[1, 1]
    else
        npts = _accumulate_boundary_sensitivities!(
            sens, px, py, sens.sensitivity_component1, sens.sensitivity_component2, r
        )
        npts < 10 && return zero(T)
        _solve_normal_equations!(sens.ls_normal, sens.ls_rhs, 2)
        b1 = sens.ls_rhs[1, 1]
        b2 = sens.ls_rhs[1, 2]
        p = T(p_norm)
        return sens.objective^(1 - p) * (b1^p + b2) / p
    end
end

function compute_boundary_sensitivity(
    sens::LevelSetSensitivityAnalysis, boundary_point::AbstractVector{<:Real}; kwargs...
)
    length(boundary_point) == 2 || throw(
        DimensionMismatch(
            "compute_boundary_sensitivity: boundary point must have 2 coordinates, got $(length(boundary_point)).",
        ),
    )
    return compute_boundary_sensitivity(
        sens, boundary_point[1], boundary_point[2]; kwargs...
    )
end

function compute_boundary_sensitivity(
    sens::LevelSetSensitivityAnalysis, boundary_point; kwargs...
)
    return compute_boundary_sensitivity(sens, boundary_point.x, boundary_point.y; kwargs...)
end
