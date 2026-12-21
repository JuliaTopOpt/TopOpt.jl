# Shared-FEA 3D compliance sensitivities and boundary least-squares
# projection for the 3D level-set driver.

const _LS3D_GAUSS_1D = (-sqrt(3 / 5), 0.0, sqrt(3 / 5))
const _LS3D_GAUSS_W1D = (5 / 9, 8 / 9, 5 / 9)
const _LS3D_GAUSS_PTS = Tuple(
    (xi, eta, zeta) for xi in _LS3D_GAUSS_1D for eta in _LS3D_GAUSS_1D for
    zeta in _LS3D_GAUSS_1D
)
const _LS3D_GAUSS_WS = Tuple(
    wx * wy * wz for wx in _LS3D_GAUSS_W1D for wy in _LS3D_GAUSS_W1D for
    wz in _LS3D_GAUSS_W1D
)
const _LS3D_GAUSS_LOCAL_MIN = (1.0 - sqrt(3 / 5)) / 2
const _LS3D_GAUSS_LOCAL_MAX = (1.0 + sqrt(3 / 5)) / 2
const _LS3D_NATURAL = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)

function _level_set_hex_B_matrices(problem::StiffnessTopOptProblem)
    TopOptProblems.getdim(problem) == 3 || throw(
        ArgumentError(
            "3D level-set sensitivity analysis requires a 3D problem, got dimension $(TopOptProblems.getdim(problem)).",
        ),
    )
    T = TopOptProblems.floattype(problem)
    Bs = Vector{Matrix{T}}(undef, length(_LS3D_GAUSS_PTS))
    for (q, (xi, eta, zeta)) in enumerate(_LS3D_GAUSS_PTS)
        B = zeros(T, 6, 24)
        for (a, (xi_a, eta_a, zeta_a)) in enumerate(_LS3D_NATURAL)
            gx = T(0.25) * T(xi_a) * (1 + T(eta_a) * eta) * (1 + T(zeta_a) * zeta)
            gy = T(0.25) * T(eta_a) * (1 + T(xi_a) * xi) * (1 + T(zeta_a) * zeta)
            gz = T(0.25) * T(zeta_a) * (1 + T(xi_a) * xi) * (1 + T(eta_a) * eta)
            c = 3a - 2
            B[1, c] = gx
            B[2, c + 1] = gy
            B[3, c + 2] = gz
            B[4, c] = gy
            B[4, c + 1] = gx
            B[5, c + 1] = gz
            B[5, c + 2] = gy
            B[6, c] = gz
            B[6, c + 2] = gx
        end
        Bs[q] = B
    end
    return Bs
end

function _level_set_3d_constitutive(E, ν)
    T = promote_type(typeof(float(E)), typeof(float(ν)))
    Et = convert(T, E)
    νt = convert(T, ν)
    λ = Et * νt / ((one(T) + νt) * (one(T) - 2 * νt))
    μ = Et / (2 * (one(T) + νt))
    C = zeros(T, 6, 6)
    C[1, 1] = λ + 2μ
    C[1, 2] = λ
    C[1, 3] = λ
    C[2, 1] = λ
    C[2, 2] = λ + 2μ
    C[2, 3] = λ
    C[3, 1] = λ
    C[3, 2] = λ
    C[3, 3] = λ + 2μ
    C[4, 4] = μ
    C[5, 5] = μ
    C[6, 6] = μ
    return C
end

function _level_set_cell_geometry_3d(problem::StiffnessTopOptProblem)
    T = TopOptProblems.floattype(problem)
    rect_grid = _require_rect_grid(problem)
    nels = rect_grid.nels
    TopOptProblems.getdim(problem) == 3 ||
        throw(ArgumentError("3D level-set geometry requires a 3D problem."))
    nelx, nely, nelz = nels
    ncell = prod(nels)
    ngauss = length(_LS3D_GAUSS_PTS)
    gauss_coords = Vector{Matrix{T}}(undef, ncell)
    for k in 0:(nelz - 1), j in 0:(nely - 1), i in 0:(nelx - 1)
        e = i + nelx * j + nelx * nely * k + 1
        coords = zeros(T, 3, ngauss)
        for (g, (xi, eta, zeta)) in enumerate(_LS3D_GAUSS_PTS)
            coords[1, g] = i + (T(xi) + 1) / 2
            coords[2, g] = j + (T(eta) + 1) / 2
            coords[3, g] = k + (T(zeta) + 1) / 2
        end
        gauss_coords[e] = coords
    end
    return gauss_coords
end

function _level_set_cell_dofs_3d(problem::StiffnessTopOptProblem)
    TopOptProblems.getdim(problem) == 3 ||
        throw(ArgumentError("3D level-set cell dofs require a 3D problem."))
    cell_nodes = _level_set_cell_nodes(problem)
    node_perm = level_set_node_permutation(problem)
    ls_to_ferrite_node = invperm(node_perm)
    node_dofs = problem.metadata.node_dofs
    ncell = size(cell_nodes, 2)
    dofs = zeros(Int, 24, ncell)
    for e in 1:ncell
        for a in 1:8
            node_ls = cell_nodes[a, e]
            node_f = ls_to_ferrite_node[node_ls]
            dofs[3a - 2, e] = node_dofs[1, node_f]
            dofs[3a - 1, e] = node_dofs[2, node_f]
            dofs[3a, e] = node_dofs[3, node_f]
        end
    end
    return dofs
end

"""
    LevelSetSensitivityAnalysis3D(problem, solver)

Compute element-area-fraction compliance sensitivities at the 27 Gauss points
of each hexahedral level-set cell using the shared 3D problem solution.
"""
mutable struct LevelSetSensitivityAnalysis3D{T,TProb,TSolver}
    problem::TProb
    solver::TSolver
    C::Matrix{T}
    Bs::Vector{Matrix{T}}
    gauss_coords::Vector{Matrix{T}}
    gauss_weights::Vector{T}
    gauss_detJ::T
    cell_dofs::Matrix{Int}
    nels::NTuple{3,Int}
    alpha::Vector{T}
    sensitivities::Matrix{T}
    objective::T
    element_sensitivities::Vector{T}
    ls_normal::Matrix{T}
    ls_rhs::Matrix{T}
    ue::Vector{T}
    Bu::Vector{T}
    CBu::Vector{T}
end

function LevelSetSensitivityAnalysis3D(
    problem::StiffnessTopOptProblem, solver::AbstractFEASolver
)
    T = TopOptProblems.floattype(problem)
    T === Float64 || throw(
        ArgumentError("LevelSetSensitivityAnalysis3D requires a Float64 problem, got $T."),
    )
    TopOptProblems.getdim(problem) == 3 || throw(
        ArgumentError(
            "LevelSetSensitivityAnalysis3D requires a 3D problem, got dimension $(TopOptProblems.getdim(problem)).",
        ),
    )
    rect_grid = _require_rect_grid(problem)
    C = _level_set_3d_constitutive(
        TopOptProblems.getE(problem), TopOptProblems.getν(problem)
    )
    Bs = _level_set_hex_B_matrices(problem)
    gauss_coords = _level_set_cell_geometry_3d(problem)
    gauss_weights = collect(T.(_LS3D_GAUSS_WS))
    gauss_detJ = prod(T.(rect_grid.sizes)) / T(8)
    cell_dofs = _level_set_cell_dofs_3d(problem)
    ncell = size(cell_dofs, 2)
    ngauss = length(Bs)
    return LevelSetSensitivityAnalysis3D{T,typeof(problem),typeof(solver)}(
        problem,
        solver,
        C,
        Bs,
        gauss_coords,
        gauss_weights,
        gauss_detJ,
        cell_dofs,
        rect_grid.nels,
        zeros(T, ncell),
        zeros(T, ncell, ngauss),
        zero(T),
        zeros(T, ncell),
        zeros(T, 10, 10),
        zeros(T, 10, 2),
        zeros(T, 24),
        zeros(T, 6),
        zeros(T, 6),
    )
end

function set_area_fractions!(
    sens::LevelSetSensitivityAnalysis3D, area_fractions_ls::AbstractVector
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

function _solve_forward!(sens::LevelSetSensitivityAnalysis3D)
    sens.solver()
    return sens.solver.u
end

function compute_compliance_sensitivities!(sens::LevelSetSensitivityAnalysis3D{T}) where {T}
    u = sens.solver.u
    ngauss = length(sens.Bs)
    detJ = sens.gauss_detJ
    for e in axes(sens.sensitivities, 1)
        for g in 1:ngauss
            sens.sensitivities[e, g] = zero(T)
        end
        for i in 1:24
            sens.ue[i] = u[sens.cell_dofs[i, e]]
        end
        af = sens.alpha[e]
        energy = zero(T)
        for g in 1:ngauss
            mul!(sens.Bu, sens.Bs[g], sens.ue)
            mul!(sens.CBu, sens.C, sens.Bu)
            stress_strain = dot(sens.Bu, sens.CBu)
            weight = sens.gauss_weights[g] * detJ
            energy += weight * stress_strain
            if af > T(0.1)
                sens.sensitivities[e, g] = -stress_strain * af
            end
        end
        sens.element_sensitivities[e] = -energy
    end
    sens.objective = dot(sens.solver.globalinfo.f, u)
    return sens.objective
end

function hex_boundary_sensitivity(
    sens::LevelSetSensitivityAnalysis3D{T}, x::Real, y::Real, z::Real; radius::Real=2.0
) where {T}
    px = T(x)
    py = T(y)
    pz = T(z)
    r = T(radius)
    r2 = r * r
    rfar = T(1.5) * r
    M = sens.ls_normal
    rhs = sens.ls_rhs
    fill!(M, zero(T))
    fill!(rhs, zero(T))
    nelx, nely, nelz = sens.nels
    ixmin = max(0, floor(Int, px - rfar - T(_LS3D_GAUSS_LOCAL_MAX)))
    ixmax = min(nelx - 1, ceil(Int, px + rfar - T(_LS3D_GAUSS_LOCAL_MIN)))
    iymin = max(0, floor(Int, py - rfar - T(_LS3D_GAUSS_LOCAL_MAX)))
    iymax = min(nely - 1, ceil(Int, py + rfar - T(_LS3D_GAUSS_LOCAL_MIN)))
    izmin = max(0, floor(Int, pz - rfar - T(_LS3D_GAUSS_LOCAL_MAX)))
    izmax = min(nelz - 1, ceil(Int, pz + rfar - T(_LS3D_GAUSS_LOCAL_MIN)))
    ngauss = length(_LS3D_GAUSS_PTS)
    npts = 0
    for k in izmin:izmax
        for j in iymin:iymax
            for i in ixmin:ixmax
                e = i + nelx * j + nelx * nely * k + 1
                af = sens.alpha[e]
                coords = sens.gauss_coords[e]
                for g in 1:ngauss
                    xb = coords[1, g] - px
                    yb = coords[2, g] - py
                    zb = coords[3, g] - pz
                    if abs(xb) > rfar || abs(yb) > rfar || abs(zb) > rfar
                        continue
                    end
                    d2 = xb * xb + yb * yb + zb * zb
                    if d2 < r2
                        distance = sqrt(d2)
                        w = af / distance
                        row = (
                            w,
                            xb * w,
                            yb * w,
                            zb * w,
                            xb * yb * w,
                            xb * zb * w,
                            yb * zb * w,
                            xb * xb * w,
                            yb * yb * w,
                            zb * zb * w,
                        )
                        bval = sens.sensitivities[e, g] * w
                        for a in 1:10
                            ra = row[a]
                            for b in 1:10
                                M[a, b] += ra * row[b]
                            end
                            rhs[a, 1] += ra * bval
                        end
                        npts += 1
                    end
                end
            end
        end
    end
    npts < 10 && return zero(T)
    _solve_normal_equations!(M, rhs, 1)
    return rhs[1, 1]
end

function hex_boundary_sensitivity(
    sens::LevelSetSensitivityAnalysis3D, boundary_point::AbstractVector{<:Real}; kwargs...
)
    length(boundary_point) == 3 || throw(
        DimensionMismatch(
            "hex_boundary_sensitivity: boundary point must have 3 coordinates, got $(length(boundary_point)).",
        ),
    )
    return hex_boundary_sensitivity(
        sens, boundary_point[1], boundary_point[2], boundary_point[3]; kwargs...
    )
end
