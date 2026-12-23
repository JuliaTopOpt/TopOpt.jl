# 3D hexahedral finite element analysis for the 3D level-set compliance
# driver (a port of the spacedim = 3 branch of M2DO_FEA). Standard trilinear
# Q8 elements with 3x3x3 Gauss integration (the 3-point rule that
# `projects/3d/comp_min.cpp` selects with `element_order = 3`). Nodes and
# elements are ordered x-fastest (then y, then z) to match the level-set
# volume-fraction vector.

# Node index (1-based) of grid point (x, y, z).
_hex_node(nelx, nely, x, y, z) = x + (nelx + 1) * y + (nelx + 1) * (nely + 1) * z + 1

# The 8 corner nodes of element (i, j, k), in standard trilinear ordering.
function _hex_element_nodes(nelx, nely, i, j, k)
    return (
        _hex_node(nelx, nely, i, j, k),
        _hex_node(nelx, nely, i + 1, j, k),
        _hex_node(nelx, nely, i + 1, j + 1, k),
        _hex_node(nelx, nely, i, j + 1, k),
        _hex_node(nelx, nely, i, j, k + 1),
        _hex_node(nelx, nely, i + 1, j, k + 1),
        _hex_node(nelx, nely, i + 1, j + 1, k + 1),
        _hex_node(nelx, nely, i, j + 1, k + 1),
    )
end

# Natural coordinates of the 8 trilinear nodes.
const _HEX_NATURAL = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)

# 3-point Gauss-Legendre rule per direction (27 points and weights for the
# cube), mirroring `GaussianQuadrature(spacedim=3, order=3)` in OpenLSTO:
# points +-sqrt(3/5), 0 with weights 5/9, 8/9, 5/9.
const _HEX_GAUSS_1D = (-sqrt(3 / 5), 0.0, sqrt(3 / 5))
const _HEX_GAUSS_W1D = (5 / 9, 8 / 9, 5 / 9)
const _HEX_GAUSS_LOCAL_MIN = (1.0 - sqrt(3 / 5)) / 2
const _HEX_GAUSS_LOCAL_MAX = (1.0 + sqrt(3 / 5)) / 2

const _HEX_GAUSS_PTS = Tuple(
    (xi, eta, zeta) for xi in _HEX_GAUSS_1D for eta in _HEX_GAUSS_1D for
    zeta in _HEX_GAUSS_1D
)
const _HEX_GAUSS_WS = Tuple(
    wx * wy * wz for wx in _HEX_GAUSS_W1D for wy in _HEX_GAUSS_W1D for wz in _HEX_GAUSS_W1D
)

# Shape function gradients (∂N/∂x, ∂N/∂y, ∂N/∂z) at a natural point. The unit
# cube has Jacobian diag(1/2, 1/2, 1/2), so ∂N/∂x = 2 ∂N/∂ξ.
function _hex_shape_gradients(xi, eta, zeta)
    grads = Vector{NTuple{3,Float64}}(undef, 8)
    for a in 1:8
        xia, etaa, zetaa = _HEX_NATURAL[a]
        dndx = 2.0 * 0.125 * xia * (1 + etaa * eta) * (1 + zetaa * zeta)
        dndy = 2.0 * 0.125 * etaa * (1 + xia * xi) * (1 + zetaa * zeta)
        dndz = 2.0 * 0.125 * zetaa * (1 + xia * xi) * (1 + etaa * eta)
        grads[a] = (dndx, dndy, dndz)
    end
    return grads
end

# Strain-displacement matrix (6 x 24) at a natural point, standard Voigt
# ordering [εxx, εyy, εzz, γxy, γyz, γzx].
function _hex_B_matrix(xi, eta, zeta)
    grads = _hex_shape_gradients(xi, eta, zeta)
    B = zeros(6, 24)
    for a in 1:8
        gx, gy, gz = grads[a]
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
    return B
end

"""
    HexMaterial(E, ν, ρ)

Isotropic 3D material with Young's modulus `E`, Poisson's ratio `ν`, and
density `ρ`. Stores the 6x6 Voigt constitutive matrix `C`.
"""
struct HexMaterial
    E::Float64
    nu::Float64
    rho::Float64
    C::Matrix{Float64}
end

function HexMaterial(E::Real, nu::Real, rho::Real=1.0)
    E = Float64(E)
    nu = Float64(nu)
    lambda = E * nu / ((1 + nu) * (1 - 2nu))
    mu = E / (2 * (1 + nu))
    C = [
        lambda + 2mu lambda lambda 0.0 0.0 0.0
        lambda lambda + 2mu lambda 0.0 0.0 0.0
        lambda lambda lambda + 2mu 0.0 0.0 0.0
        0.0 0.0 0.0 mu 0.0 0.0
        0.0 0.0 0.0 0.0 mu 0.0
        0.0 0.0 0.0 0.0 0.0 mu
    ]
    return HexMaterial(E, nu, Float64(rho), C)
end

"""
    HexStudy(nelx, nely, nz, material, fixed_dofs)

A structured `nelx x nely x nelz` hex mesh with a `K u = f` stationary study,
assembled with element area fractions and solved by conjugate gradient.
"""
mutable struct HexStudy
    nelx::Int
    nely::Int
    nelz::Int
    material::HexMaterial
    fixed_dofs::Vector{Int}
    n_dof::Int
    area_fractions::Vector{Float64}
    K::SparseMatrixCSC{Float64,Int}
    f::Vector{Float64}
    u::Vector{Float64}
    gauss_coords::Vector{Float64}   # flat x,y,z triples per element and Gauss point
    sensitivities::Matrix{Float64}  # n_elements × n_gauss
    Bs::Vector{Matrix{Float64}}
    Ke::Matrix{Float64}
    element_dofs::Matrix{Int}
    element_nz::Matrix{Int32}
    fixed_diag_nz::Vector{Int}
    cg_ws::CGWorkspace
    ue::Vector{Float64}
    Bu::Vector{Float64}
    CBu::Vector{Float64}
    ls_normal::Matrix{Float64}
    ls_rhs::Matrix{Float64}
end

function HexStudy(
    nelx::Integer,
    nely::Integer,
    nelz::Integer,
    material::HexMaterial,
    fixed_dofs::Vector{Int},
)
    nelx = Int(nelx)
    nely = Int(nely)
    nelz = Int(nelz)
    n_nodes = (nelx + 1) * (nely + 1) * (nelz + 1)
    n_dof = 3 * n_nodes
    n_elements = nelx * nely * nelz
    n_gauss = length(_HEX_GAUSS_PTS)

    Bs = [_hex_B_matrix(p...) for p in _HEX_GAUSS_PTS]
    ws = collect(_HEX_GAUSS_WS)
    Ke = _hex_element_stiffness(material, Bs, ws)

    gauss_coords = Vector{Float64}(undef, 3 * n_elements * n_gauss)
    element_dofs = zeros(Int, 24, n_elements)
    for k in 0:(nelz - 1)
        for j in 0:(nely - 1)
            for i in 0:(nelx - 1)
                e = i + nelx * j + nelx * nely * k + 1
                base_point = (e - 1) * n_gauss * 3
                for g in 1:n_gauss
                    xi, eta, zeta = _HEX_GAUSS_PTS[g]
                    lx = (xi + 1) / 2
                    ly = (eta + 1) / 2
                    lz = (zeta + 1) / 2
                    off = base_point + (g - 1) * 3
                    gauss_coords[off + 1] = i + lx
                    gauss_coords[off + 2] = j + ly
                    gauss_coords[off + 3] = k + lz
                end
                nodes = _hex_element_nodes(nelx, nely, i, j, k)
                col = 0
                for n in nodes
                    element_dofs[col + 1, e] = 3n - 2
                    element_dofs[col + 2, e] = 3n - 1
                    element_dofs[col + 3, e] = 3n
                    col += 3
                end
            end
        end
    end

    is_fixed = fill(false, n_dof)
    for d in fixed_dofs
        is_fixed[d] = true
    end
    nnz_entries = length(fixed_dofs)
    for e in 1:n_elements
        free_count = 0
        for i in 1:24
            is_fixed[element_dofs[i, e]] || (free_count += 1)
        end
        nnz_entries += free_count * free_count
    end
    I = Int[]
    J = Int[]
    sizehint!(I, nnz_entries)
    sizehint!(J, nnz_entries)
    for e in 1:n_elements
        for jj in 1:24
            dj = element_dofs[jj, e]
            is_fixed[dj] && continue
            for ii in 1:24
                di = element_dofs[ii, e]
                is_fixed[di] && continue
                push!(I, di)
                push!(J, dj)
            end
        end
    end
    for d in fixed_dofs
        push!(I, d)
        push!(J, d)
    end
    K = sparse(I, J, ones(Float64, length(I)), n_dof, n_dof)

    element_nz = zeros(Int32, 576, n_elements)
    for e in 1:n_elements
        kk = 0
        for jj in 1:24
            dj = element_dofs[jj, e]
            for ii in 1:24
                kk += 1
                di = element_dofs[ii, e]
                if is_fixed[di] || is_fixed[dj]
                    element_nz[kk, e] = 0
                else
                    nz = _find_csc_nz(K, di, dj)
                    nz != 0 || throw(
                        ErrorException(
                            "HexStudy: stiffness pattern is missing entry ($di, $dj)"
                        ),
                    )
                    nz <= typemax(Int32) || throw(
                        ErrorException(
                            "HexStudy: stiffness nz index $nz exceeds Int32 capacity"
                        ),
                    )
                    element_nz[kk, e] = Int32(nz)
                end
            end
        end
    end
    fixed_diag_nz = Vector{Int}(undef, length(fixed_dofs))
    for (k, d) in enumerate(fixed_dofs)
        nz = _find_csc_nz(K, d, d)
        nz != 0 || throw(
            ErrorException("HexStudy: stiffness pattern is missing diagonal ($d, $d)")
        )
        fixed_diag_nz[k] = nz
    end

    return HexStudy(
        nelx,
        nely,
        nelz,
        material,
        fixed_dofs,
        n_dof,
        ones(n_elements),
        K,
        zeros(n_dof),
        zeros(n_dof),
        gauss_coords,
        zeros(n_elements, n_gauss),
        Bs,
        Ke,
        element_dofs,
        element_nz,
        fixed_diag_nz,
        CGWorkspace(n_dof),
        zeros(24),
        zeros(6),
        zeros(6),
        zeros(10, 10),
        zeros(10, 1),
    )
end

function _hex_element_stiffness(
    material::HexMaterial, Bs::Vector{Matrix{Float64}}, ws::Vector{Float64}
)
    K = zeros(24, 24)
    for (B, w) in zip(Bs, ws)
        # detJ = 1/8 for the unit cube.
        K .+= (w / 8) .* (B' * material.C * B)
    end
    return K
end

# Assemble the area-fraction-weighted stiffness matrix, zeroing the rows and
# columns of the fixed dofs and setting their diagonal to one.
function assemble_hex_K!(study::HexStudy)
    K = study.K
    fill!(K.nzval, 0.0)
    Ke = study.Ke
    element_nz = study.element_nz
    for e in 1:(study.nelx * study.nely * study.nelz)
        af = study.area_fractions[e]
        k = 0
        for j in 1:24
            for i in 1:24
                k += 1
                nz = element_nz[k, e]
                nz == 0 && continue
                K.nzval[Int(nz)] += af * Ke[i, j]
            end
        end
    end
    for (k, _) in enumerate(study.fixed_dofs)
        K.nzval[study.fixed_diag_nz[k]] += 1.0
    end
    return K
end

function assemble_hex_f!(
    study::HexStudy, load_dofs::Vector{Int}, load_values::Vector{Float64}
)
    length(load_dofs) == length(load_values) || throw(
        DimensionMismatch(
            "assemble_hex_f!: load_dofs has length $(length(load_dofs)); " *
            "load_values has length $(length(load_values))",
        ),
    )
    f = study.f
    fill!(f, 0.0)
    for (d, v) in zip(load_dofs, load_values)
        f[d] += v
    end
    for d in study.fixed_dofs
        f[d] = 0.0
    end
    return f
end

function solve_hex!(study::HexStudy)
    cg_solve!(study.cg_ws, study.K, study.f, study.u; throw_on_nonconvergence=false)
    return study.u
end

# Compliance sensitivity at each Gauss point (strain-energy density times the
# area fraction). Returns the compliance.
function compute_hex_compliance_sensitivities!(study::HexStudy)
    nelx, nely, nelz = study.nelx, study.nely, study.nelz
    C = study.material.C
    objective = dot(study.f, study.u)
    ue = study.ue
    Bu = study.Bu
    CBu = study.CBu
    Bs = study.Bs
    n_gauss = length(Bs)
    for k in 0:(nelz - 1)
        for j in 0:(nely - 1)
            for i in 0:(nelx - 1)
                e = i + nelx * j + nelx * nely * k + 1
                for g in 1:n_gauss
                    study.sensitivities[e, g] = 0.0
                end
                study.area_fractions[e] <= 0.1 && continue
                for ii in 1:24
                    ue[ii] = study.u[study.element_dofs[ii, e]]
                end
                af = study.area_fractions[e]
                for g in 1:n_gauss
                    B = Bs[g]
                    mul!(Bu, B, ue)
                    mul!(CBu, C, Bu)
                    stress_strain = dot(Bu, CBu)
                    study.sensitivities[e, g] = -stress_strain * af
                end
            end
        end
    end
    return objective
end

# Interpolate Gauss-point compliance sensitivities to a boundary point by
# weighted least squares (3D, ten basis functions).
function hex_boundary_sensitivity(
    study::HexStudy, boundary_point::AbstractVector{<:Real}; radius::Real=2.0
)
    length(boundary_point) == 3 || throw(
        DimensionMismatch(
            "hex_boundary_sensitivity: boundary point must have 3 coordinates; " *
            "got $(length(boundary_point))",
        ),
    )
    return hex_boundary_sensitivity(
        study,
        Float64(boundary_point[1]),
        Float64(boundary_point[2]),
        Float64(boundary_point[3]);
        radius,
    )
end

function hex_boundary_sensitivity(
    study::HexStudy, x::Real, y::Real, z::Real; radius::Real=2.0
)
    px = Float64(x)
    py = Float64(y)
    pz = Float64(z)
    r = Float64(radius)
    r2 = r * r
    rfar = 1.5 * r
    M = study.ls_normal
    rhs = study.ls_rhs
    fill!(M, 0.0)
    fill!(rhs, 0.0)
    nelx, nely, nelz = study.nelx, study.nely, study.nelz
    ixmin = max(0, floor(Int, px - rfar - _HEX_GAUSS_LOCAL_MAX))
    ixmax = min(nelx - 1, ceil(Int, px + rfar - _HEX_GAUSS_LOCAL_MIN))
    iymin = max(0, floor(Int, py - rfar - _HEX_GAUSS_LOCAL_MAX))
    iymax = min(nely - 1, ceil(Int, py + rfar - _HEX_GAUSS_LOCAL_MIN))
    izmin = max(0, floor(Int, pz - rfar - _HEX_GAUSS_LOCAL_MAX))
    izmax = min(nelz - 1, ceil(Int, pz + rfar - _HEX_GAUSS_LOCAL_MIN))
    n_gauss = length(_HEX_GAUSS_PTS)
    coords = study.gauss_coords
    npts = 0
    for k in izmin:izmax
        for j in iymin:iymax
            for i in ixmin:ixmax
                e = i + nelx * j + nelx * nely * k + 1
                af = study.area_fractions[e]
                base = (e - 1) * n_gauss * 3
                for g in 1:n_gauss
                    off = base + (g - 1) * 3
                    xb = coords[off + 1] - px
                    yb = coords[off + 2] - py
                    zb = coords[off + 3] - pz
                    if abs(xb) > rfar || abs(yb) > rfar || abs(zb) > rfar
                        continue
                    end
                    d2 = xb * xb + yb * yb + zb * zb
                    if d2 < r2
                        distance = sqrt(d2)
                        w = af / distance
                        r1 = w
                        r2v = xb * w
                        r3 = yb * w
                        r4 = zb * w
                        r5 = xb * yb * w
                        r6 = xb * zb * w
                        r7 = yb * zb * w
                        r8 = xb * xb * w
                        r9 = yb * yb * w
                        r10 = zb * zb * w
                        row = (r1, r2v, r3, r4, r5, r6, r7, r8, r9, r10)
                        bval = study.sensitivities[e, g] * w
                        for a in 1:10
                            ra = row[a]
                            for bb in 1:10
                                M[a, bb] += ra * row[bb]
                            end
                            rhs[a, 1] += ra * bval
                        end
                        npts += 1
                    end
                end
            end
        end
    end
    npts < 10 && return 0.0
    _solve_normal_equations!(M, rhs, 1)
    return rhs[1, 1]
end
