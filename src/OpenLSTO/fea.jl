# Area-fraction finite element analysis for the level-set compliance problem
# (a port of the `M2DO_FEA` classes used by `projects/compliance/main.cpp`).
#
# A structured grid of 2D plane-stress Q4 elements is solved with a conjugate
# gradient method, then the compliance shape sensitivity is computed at each
# Gauss point and interpolated to the boundary points by weighted least
# squares.
#
# Equivalent machinery already exists elsewhere in TopOpt.jl: the FEA solve is
# `GenericFEASolver`/`DirectSolver`/`CGAssemblySolver`/`CGMatrixFreeSolver`
# (src/FEA/solvers_api.jl), global stiffness assembly is `AssembleKFun`
# (src/Functions/assemble_K.jl), and the compliance objective is
# `ComplianceFun` (src/Functions/compliance.jl). The self-contained solver
# here reproduces OpenLSTO's linear (ersatz) area-fraction weighting, which
# those SIMP-based paths do not.

"""
    SolidElement

A single 4-node (Q4) plane-stress finite element: its node indices, global
dofs, material area fraction, and centroid.
"""
mutable struct SolidElement
    node_ids::NTuple{4,Int}
    dof::NTuple{8,Int}
    area_fraction::Float64
    centroid::NTuple{2,Float64}
end

function SolidElement(
    node_ids::AbstractVector{<:Integer},
    dof::AbstractVector{<:Integer},
    area_fraction::Real,
    centroid::AbstractVector{<:Real},
)
    length(node_ids) == 4 || throw(
        DimensionMismatch(
            "SolidElement: node_ids must have 4 entries; got $(length(node_ids))"
        ),
    )
    length(dof) == 8 || throw(
        DimensionMismatch("SolidElement: dof must have 8 entries; got $(length(dof))")
    )
    length(centroid) == 2 || throw(
        DimensionMismatch(
            "SolidElement: centroid must have 2 entries; got $(length(centroid))"
        ),
    )
    return SolidElement(
        (Int(node_ids[1]), Int(node_ids[2]), Int(node_ids[3]), Int(node_ids[4])),
        (
            Int(dof[1]),
            Int(dof[2]),
            Int(dof[3]),
            Int(dof[4]),
            Int(dof[5]),
            Int(dof[6]),
            Int(dof[7]),
            Int(dof[8]),
        ),
        Float64(area_fraction),
        (Float64(centroid[1]), Float64(centroid[2])),
    )
end

"""
    FEMesh(nelx, nely)

The structured `nelx × nely` finite element mesh (unit-square Q4 cells) used
for the level-set compliance solve. Independent of the level-set [`LevelSetMesh`](@ref)
but with matching cell ordering.
"""
mutable struct FEMesh
    nelx::Int
    nely::Int
    n_nodes::Int
    n_elements::Int
    n_dof::Int
    coords::Matrix{Float64}      # n_nodes × 2
    elements::Vector{SolidElement}
end

"""
    SolidMaterial(E, ν, ρ; h=1.0)

Plane-stress material with Young's modulus `E`, Poisson's ratio `ν`, density
`ρ`, and thickness `h`. Stores the 4×4 constitutive matrix `C` and the 4×4
Voigt matrix `V` used for von Mises stress
(`σᵀ V σ = σ_vm²` in the strain ordering of `C`).
"""
mutable struct SolidMaterial
    E::Float64
    nu::Float64
    rho::Float64
    h::Float64
    C::Matrix{Float64}
    V::Matrix{Float64}
end

function FEMesh(nelx::Integer, nely::Integer)
    nelx = Int(nelx)
    nely = Int(nely)
    n_nodes = (nelx + 1) * (nely + 1)
    n_elements = nelx * nely
    coords = zeros(n_nodes, 2)
    for i in 1:n_nodes
        coords[i, 1] = (i - 1) % (nelx + 1)
        coords[i, 2] = (i - 1) ÷ (nelx + 1)
    end
    elements = SolidElement[]
    w = nelx + 1
    for e in 1:n_elements
        ex = (e - 1) % nelx
        ey = (e - 1) ÷ nelx
        n1 = ex + ey * w + 1
        n2 = n1 + 1
        n3 = n1 + w + 1
        n4 = n1 + w
        node_ids = (n1, n2, n3, n4)
        dof = (2n1 - 1, 2n1, 2n2 - 1, 2n2, 2n3 - 1, 2n3, 2n4 - 1, 2n4)
        cx = (coords[n1, 1] + coords[n2, 1] + coords[n3, 1] + coords[n4, 1]) / 4
        cy = (coords[n1, 2] + coords[n2, 2] + coords[n3, 2] + coords[n4, 2]) / 4
        push!(elements, SolidElement(node_ids, dof, 1.0, (cx, cy)))
    end
    return FEMesh(nelx, nely, n_nodes, n_elements, 2 * n_nodes, coords, elements)
end

# Plane-stress 4×4 constitutive matrix mapping the strain vector
# [εxx, ∂u_x/∂y, ∂u_y/∂x, εyy] to stress (see `SolidMaterial::SolidMaterial`).
function SolidMaterial(E::Real, nu::Real, rho::Real=1.0; h::Real=1.0)
    E = Float64(E)
    nu = Float64(nu)
    A = [
        1.0 0.0 0.0 0.0
        0.0 0.5 0.5 0.0
        0.0 0.5 0.5 0.0
        0.0 0.0 0.0 1.0
    ]
    D = [
        1.0 0.0 0.0 nu
        0.0 (1 - nu) / 2 (1 - nu) / 2 0.0
        0.0 (1 - nu) / 2 (1 - nu) / 2 0.0
        nu 0.0 0.0 1.0
    ]
    D .*= E / (1 - nu^2)
    C = Float64(h) * D * A
    V = [
        1.0 0.0 0.0 -0.5
        0.0 1.5 0.0 0.0
        0.0 0.0 1.5 0.0
        -0.5 0.0 0.0 1.0
    ]
    return SolidMaterial(E, nu, Float64(rho), Float64(h), C, V)
end

# 2×2 Gauss points for the Q4 element (order 2 in each direction).
const GAUSS_POINTS = (
    (-1 / sqrt(3), -1 / sqrt(3)),
    (1 / sqrt(3), -1 / sqrt(3)),
    (-1 / sqrt(3), 1 / sqrt(3)),
    (1 / sqrt(3), 1 / sqrt(3)),
)

# Bilinear shape function values and natural-coordinate gradients.
function shape_values(xi::Float64, eta::Float64)
    return (
        0.25 * (1 - xi) * (1 - eta),
        0.25 * (1 + xi) * (1 - eta),
        0.25 * (1 + xi) * (1 + eta),
        0.25 * (1 - xi) * (1 + eta),
    )
end

function shape_gradients(xi::Float64, eta::Float64)
    return (
        (-0.25 * (1 - eta), -0.25 * (1 - xi)),
        (0.25 * (1 - eta), -0.25 * (1 + xi)),
        (0.25 * (1 + eta), 0.25 * (1 + xi)),
        (-0.25 * (1 + eta), 0.25 * (1 - xi)),
    )
end

# Strain-displacement matrix (4 × 8) and Jacobian determinant at a natural
# point. Column ordering follows the element dof ordering (u_x, u_y per node).
function B_matrix(xs::Vector{Float64}, ys::Vector{Float64}, xi::Float64, eta::Float64)
    dN = shape_gradients(xi, eta)
    J11 = sum(dN[a][1] * xs[a] for a in 1:4)
    J12 = sum(dN[a][1] * ys[a] for a in 1:4)
    J21 = sum(dN[a][2] * xs[a] for a in 1:4)
    J22 = sum(dN[a][2] * ys[a] for a in 1:4)
    detJ = J11 * J22 - J12 * J21
    B = zeros(4, 8)
    for a in 1:4
        gx = (J22 * dN[a][1] - J12 * dN[a][2]) / detJ
        gy = (-J21 * dN[a][1] + J11 * dN[a][2]) / detJ
        B[1, 2a - 1] = gx
        B[2, 2a - 1] = gy
        B[3, 2a] = gx
        B[4, 2a] = gy
    end
    return B, detJ
end

function element_stiffness(mesh::FEMesh, element::SolidElement, C::Matrix{Float64})
    xs = [mesh.coords[n, 1] for n in element.node_ids]
    ys = [mesh.coords[n, 2] for n in element.node_ids]
    K = zeros(8, 8)
    for (xi, eta) in GAUSS_POINTS
        B, detJ = B_matrix(xs, ys, xi, eta)
        K .+= (detJ .* (B' * C * B))  # unit Gauss weights
    end
    return K
end

# Physical coordinates of the Gauss points in an element.
function gauss_point_coords(mesh::FEMesh, element::SolidElement)
    coords = Vector{Vector{Float64}}(undef, 4)
    xs = [mesh.coords[n, 1] for n in element.node_ids]
    ys = [mesh.coords[n, 2] for n in element.node_ids]
    for (j, (xi, eta)) in enumerate(GAUSS_POINTS)
        N = shape_values(xi, eta)
        coords[j] = [sum(N[a] * xs[a] for a in 1:4), sum(N[a] * ys[a] for a in 1:4)]
    end
    return coords
end

# Tuple-valued physical Gauss coordinates used by the cached sensitivity
# tables.
function _gauss_point_coords_tuple(mesh::FEMesh, element::SolidElement)
    n1, n2, n3, n4 = element.node_ids
    x1 = mesh.coords[n1, 1]
    x2 = mesh.coords[n2, 1]
    x3 = mesh.coords[n3, 1]
    x4 = mesh.coords[n4, 1]
    y1 = mesh.coords[n1, 2]
    y2 = mesh.coords[n2, 2]
    y3 = mesh.coords[n3, 2]
    y4 = mesh.coords[n4, 2]
    p1 = p2 = p3 = p4 = (0.0, 0.0)
    for (j, (xi, eta)) in enumerate(GAUSS_POINTS)
        N = shape_values(xi, eta)
        x = N[1] * x1 + N[2] * x2 + N[3] * x3 + N[4] * x4
        y = N[1] * y1 + N[2] * y2 + N[3] * y3 + N[4] * y4
        if j == 1
            p1 = (x, y)
        elseif j == 2
            p2 = (x, y)
        elseif j == 3
            p3 = (x, y)
        else
            p4 = (x, y)
        end
    end
    return (p1, p2, p3, p4)
end

# Reusable vectors for the conjugate gradient solver.
mutable struct CGWorkspace
    r::Vector{Float64}
    p::Vector{Float64}
    Ap::Vector{Float64}
end

function CGWorkspace(n::Integer)
    m = Int(n)
    return CGWorkspace(zeros(m), zeros(m), zeros(m))
end

# Locate the nzval index of (row, col) in a CSC matrix.
function _find_csc_nz(K::SparseMatrixCSC{Float64,Int}, row::Int, col::Int)
    lo = K.colptr[col]
    hi = K.colptr[col + 1] - 1
    rowval = K.rowval
    while lo <= hi
        mid = (lo + hi) >>> 1
        r = rowval[mid]
        if r == row
            return mid
        elseif r < row
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return 0
end

"""
    StationaryStudy(mesh, material, fixed_dofs)

A linear static study `K u = f` for the level-set FEA: assembles the
area-fraction-weighted stiffness matrix and solves it with a conjugate
gradient method. Holds `K`, `f`, and the solution `u`.
"""
mutable struct StationaryStudy
    mesh::FEMesh
    material::SolidMaterial
    fixed_dofs::Vector{Int}
    K::SparseMatrixCSC{Float64,Int}
    f::Vector{Float64}
    u::Vector{Float64}
    f_i::Vector{Float64}
    u_i::Vector{Float64}
    Ke::Matrix{Float64}
    Bs::Vector{Matrix{Float64}}
    B_int::Matrix{Float64}
    element_nz::Matrix{Int}
    fixed_diag_nz::Vector{Int}
    cg_ws::CGWorkspace
    cg_ws_adj::CGWorkspace
end

function StationaryStudy(mesh::FEMesh, material::SolidMaterial, fixed_dofs::Vector{Int})
    mesh.n_elements > 0 ||
        throw(ArgumentError("StationaryStudy requires a mesh with at least one element"))
    first_element = mesh.elements[1]
    xs = [mesh.coords[n, 1] for n in first_element.node_ids]
    ys = [mesh.coords[n, 2] for n in first_element.node_ids]
    Bs = Matrix{Float64}[]
    detJs = Float64[]
    B_int = zeros(4, 8)
    for (xi, eta) in GAUSS_POINTS
        B, detJ = B_matrix(xs, ys, xi, eta)
        push!(Bs, B)
        push!(detJs, detJ)
        B_int .+= B .* detJ
    end
    Ke = zeros(8, 8)
    for j in eachindex(Bs)
        B = Bs[j]
        Ke .+= (detJs[j] .* (B' * material.C * B))
    end

    n_dof = mesh.n_dof
    is_fixed = fill(false, n_dof)
    for d in fixed_dofs
        is_fixed[d] = true
    end
    I = Int[]
    J = Int[]
    sizehint!(I, 64 * mesh.n_elements + length(fixed_dofs))
    sizehint!(J, 64 * mesh.n_elements + length(fixed_dofs))
    for element in mesh.elements
        dofs = element.dof
        for j in 1:8
            dj = dofs[j]
            is_fixed[dj] && continue
            for i in 1:8
                di = dofs[i]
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

    element_nz = zeros(Int, 64, mesh.n_elements)
    for (e, element) in enumerate(mesh.elements)
        dofs = element.dof
        k = 0
        for j in 1:8
            dj = dofs[j]
            for i in 1:8
                k += 1
                di = dofs[i]
                if is_fixed[di] || is_fixed[dj]
                    element_nz[k, e] = 0
                else
                    nz = _find_csc_nz(K, di, dj)
                    nz != 0 || throw(
                        ErrorException(
                            "StationaryStudy: stiffness pattern is missing entry ($di, $dj)",
                        ),
                    )
                    element_nz[k, e] = nz
                end
            end
        end
    end
    fixed_diag_nz = Vector{Int}(undef, length(fixed_dofs))
    for (k, d) in enumerate(fixed_dofs)
        nz = _find_csc_nz(K, d, d)
        nz != 0 || throw(
            ErrorException(
                "StationaryStudy: stiffness pattern is missing diagonal ($d, $d)"
            ),
        )
        fixed_diag_nz[k] = nz
    end
    return StationaryStudy(
        mesh,
        material,
        fixed_dofs,
        K,
        zeros(n_dof),
        zeros(n_dof),
        zeros(n_dof),
        zeros(n_dof),
        Ke,
        Bs,
        B_int,
        element_nz,
        fixed_diag_nz,
        CGWorkspace(n_dof),
        CGWorkspace(n_dof),
    )
end

# Store the material area fraction on each element. Both the stiffness
# assembly and the compliance sensitivity read it from there, mirroring
# `fea_mesh.solid_elements[i].area_fraction` in OpenLSTO.
function set_area_fractions!(study::StationaryStudy, area_fractions::Vector{Float64})
    for (e, element) in enumerate(study.mesh.elements)
        element.area_fraction = area_fractions[e]
    end
    return study
end

# Assemble the area-fraction-weighted stiffness matrix, eliminating the
# constrained (fixed) dofs by zeroing their rows/columns and setting their
# diagonal to one.
function assemble_K_with_area_fractions!(study::StationaryStudy)
    mesh = study.mesh
    K = study.K
    fill!(K.nzval, 0.0)
    Ke = study.Ke
    element_nz = study.element_nz
    for e in 1:(mesh.n_elements)
        af = mesh.elements[e].area_fraction
        k = 0
        for j in 1:8
            for i in 1:8
                k += 1
                nz = element_nz[k, e]
                nz == 0 && continue
                K.nzval[nz] += af * Ke[i, j]
            end
        end
    end
    for (k, _) in enumerate(study.fixed_dofs)
        K.nzval[study.fixed_diag_nz[k]] += 1.0
    end
    return K
end

function assemble_f!(
    study::StationaryStudy, load_dofs::Vector{Int}, load_values::Vector{Float64}
)
    length(load_dofs) == length(load_values) || throw(
        DimensionMismatch(
            "assemble_f!: load_dofs has length $(length(load_dofs)); " *
            "load_values has length $(length(load_values))",
        ),
    )
    mesh = study.mesh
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

# Conjugate gradient solve. OpenLSTO's `SolveWithCG` uses Eigen's CG, which
# stops on the relative residual `‖r‖ < tol·‖b‖`; use the same criterion so
# results match upstream.
function cg_solve!(
    ws::CGWorkspace,
    K::SparseMatrixCSC{Float64,Int},
    b::Vector{Float64},
    x::Vector{Float64};
    tol::Float64=1e-6,
    maxiter::Int=10000,
    throw_on_nonconvergence::Bool=true,
)
    n = size(K, 1)
    length(b) == n || throw(
        DimensionMismatch("cg_solve: right-hand side has length $(length(b)); expected $n"),
    )
    length(x) == n ||
        throw(DimensionMismatch("cg_solve!: solution has length $(length(x)); expected $n"))
    length(ws.r) == n || throw(
        DimensionMismatch("cg_solve!: workspace has length $(length(ws.r)); expected $n"),
    )
    tol > 0.0 || throw(ArgumentError("cg_solve: tol must be positive; got $tol"))
    maxiter > 0 || throw(ArgumentError("cg_solve: maxiter must be positive; got $maxiter"))
    all(isfinite, b) ||
        throw(ArgumentError("cg_solve: right-hand side contains non-finite values"))
    fill!(x, 0.0)
    norm_b = sqrt(dot(b, b))
    norm_b == 0.0 && return x
    r = ws.r
    p = ws.p
    Ap = ws.Ap
    copyto!(r, b)
    copyto!(p, r)
    rsold = dot(r, r)
    stop_tol = tol * norm_b
    converged = false
    for iter in 1:maxiter
        mul!(Ap, K, p)
        denom = dot(p, Ap)
        (isfinite(denom) && denom > 0.0) || throw(
            ArgumentError(
                "cg_solve: search direction denominator is non-positive or non-finite " *
                "($denom) at iteration $iter; K must be symmetric positive definite",
            ),
        )
        alpha = rsold / denom
        for i in eachindex(x)
            x[i] += alpha * p[i]
            r[i] -= alpha * Ap[i]
        end
        rsnew = dot(r, r)
        if sqrt(rsnew) < stop_tol
            converged = true
            break
        end
        beta = rsnew / rsold
        for i in eachindex(p)
            p[i] = r[i] + beta * p[i]
        end
        rsold = rsnew
    end
    if !converged && throw_on_nonconvergence
        throw(
            ErrorException(
                "cg_solve did not converge within $maxiter iterations; relative residual " *
                "$(sqrt(dot(r, r)) / norm_b) (tol = $tol)",
            ),
        )
    end
    return x
end

function cg_solve(
    K::SparseMatrixCSC{Float64,Int},
    b::Vector{Float64};
    tol::Float64=1e-6,
    maxiter::Int=10000,
    throw_on_nonconvergence::Bool=true,
)
    x = zeros(length(b))
    ws = CGWorkspace(length(b))
    return cg_solve!(ws, K, b, x; tol, maxiter, throw_on_nonconvergence)
end

function solve!(study::StationaryStudy)
    # OpenLSTO's Eigen CG returns its best iterate at maxiter; retain that
    # behavior in the solver wrappers while direct callers fail fast.
    cg_solve!(study.cg_ws, study.K, study.f, study.u; throw_on_nonconvergence=false)
    return study.u
end

# Assemble the adjoint pseudo-load (a port of `StationaryStudy::AssembleF_i`).
# `lambda_i` is the per-element adjoint force; it is accumulated into `f_i`,
# whose constrained dofs are then zeroed.
function assemble_f_i!(study::StationaryStudy, lambda_i::AbstractVector{<:Real}, dof)
    length(lambda_i) == length(dof) || throw(
        DimensionMismatch(
            "assemble_f_i!: lambda_i has length $(length(lambda_i)); " *
            "dof has length $(length(dof))",
        ),
    )
    f_i = study.f_i
    fill!(f_i, 0.0)
    for i in eachindex(dof)
        f_i[dof[i]] += lambda_i[i]
    end
    for d in study.fixed_dofs
        f_i[d] = 0.0
    end
    return f_i
end

# Solve the adjoint system with the same stiffness matrix (a port of
# `StationaryStudy::SolveWithCG_f_i`).
function solve_adjoint!(study::StationaryStudy)
    cg_solve!(study.cg_ws_adj, study.K, study.f_i, study.u_i; throw_on_nonconvergence=false)
    return study.u_i
end

"""
    SensitivityAnalysis(study)

Computes the compliance or stress shape sensitivity at each Gauss point.
The sensitivities are interpolated to the boundary points by weighted least
squares ([`compute_boundary_sensitivity`](@ref)).
"""
mutable struct SensitivityAnalysis
    study::StationaryStudy
    Bs::Vector{Matrix{Float64}}                       # one B per Gauss point
    B_int::Matrix{Float64}                            # integrated B (sum over Gauss points)
    gauss_coords::Vector{NTuple{4,NTuple{2,Float64}}} # per element, four (x, y) pairs
    sensitivities::Vector{Vector{Float64}}            # per element, per Gauss point
    sensitivity_component1::Vector{Vector{Float64}}   # von Mises * area fraction
    sensitivity_component2::Vector{Vector{Float64}}   # adjoint stress-strain * area fraction
    von_mises::Vector{Vector{Float64}}                # per element, per Gauss point
    von_mises_max::Float64
    objective::Float64
    CBs::Vector{Matrix{Float64}}
    CB_int::Matrix{Float64}
    ue::Vector{Float64}
    ue_adj::Vector{Float64}
    Bu::Vector{Float64}
    Bu_adj::Vector{Float64}
    CBu::Vector{Float64}
    VCBu::Vector{Float64}
    lambda_i::Vector{Float64}
    ls_normal::Matrix{Float64}
    ls_rhs::Matrix{Float64}
end

function SensitivityAnalysis(study::StationaryStudy)
    mesh = study.mesh
    Bs = study.Bs
    B_int = study.B_int
    gauss_coords = Vector{NTuple{4,NTuple{2,Float64}}}(undef, mesh.n_elements)
    for (e, element) in enumerate(mesh.elements)
        gauss_coords[e] = _gauss_point_coords_tuple(mesh, element)
    end
    sensitivities = [zeros(4) for _ in mesh.elements]
    component1 = [zeros(4) for _ in mesh.elements]
    component2 = [zeros(4) for _ in mesh.elements]
    von_mises = [zeros(4) for _ in mesh.elements]
    C = study.material.C
    CBs = [C * B for B in Bs]
    CB_int = C * B_int
    return SensitivityAnalysis(
        study,
        Bs,
        B_int,
        gauss_coords,
        sensitivities,
        component1,
        component2,
        von_mises,
        0.0,
        0.0,
        CBs,
        CB_int,
        zeros(8),
        zeros(8),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(4),
        zeros(8),
        zeros(6, 6),
        zeros(6, 2),
    )
end

"""
    compute_compliance_sensitivities!(sens)

Compute the compliance shape sensitivity at each Gauss point: the
strain-energy density times the area fraction. Sets `sens.objective` to the
compliance.
"""
function compute_compliance_sensitivities!(sens::SensitivityAnalysis)
    study = sens.study
    mesh = study.mesh
    ue = sens.ue
    Bu = sens.Bu
    CBu = sens.CBu
    Bs = sens.Bs
    CBs = sens.CBs
    for e in eachindex(mesh.elements)
        element = mesh.elements[e]
        fill!(sens.sensitivities[e], 0.0)
        element.area_fraction <= 0.1 && continue
        dofs = element.dof
        for i in 1:8
            ue[i] = study.u[dofs[i]]
        end
        for j in 1:4
            mul!(Bu, Bs[j], ue)
            mul!(CBu, CBs[j], ue)
            stress_strain = dot(Bu, CBu)
            sens.sensitivities[e][j] = -stress_strain * element.area_fraction
        end
    end
    sens.objective = dot(study.f, study.u)
    return sens.objective
end

"""
    compute_boundary_sensitivity(sens, boundary_point; radius, indicator, p_norm)
    compute_boundary_sensitivity(sens, x, y; radius, indicator, p_norm)

Interpolate Gauss-point sensitivities to a boundary point by weighted least
squares. `indicator == 0` returns the compliance sensitivity;
`indicator == 1` combines the two stress sensitivity components into the
p-norm stress sensitivity.
"""
function compute_boundary_sensitivity(
    sens::SensitivityAnalysis,
    boundary_point::AbstractVector{<:Real};
    radius::Real=2.0,
    indicator::Integer=0,
    p_norm::Real=6.0,
)
    length(boundary_point) == 2 || throw(
        DimensionMismatch(
            "compute_boundary_sensitivity: boundary point must have 2 coordinates; " *
            "got $(length(boundary_point))",
        ),
    )
    return compute_boundary_sensitivity(
        sens,
        Float64(boundary_point[1]),
        Float64(boundary_point[2]);
        radius,
        indicator,
        p_norm,
    )
end

function compute_boundary_sensitivity(
    sens::SensitivityAnalysis,
    boundary_point::Coord;
    radius::Real=2.0,
    indicator::Integer=0,
    p_norm::Real=6.0,
)
    return compute_boundary_sensitivity(
        sens, boundary_point.x, boundary_point.y; radius, indicator, p_norm
    )
end

function compute_boundary_sensitivity(
    sens::SensitivityAnalysis,
    x::Real,
    y::Real;
    radius::Real=2.0,
    indicator::Integer=0,
    p_norm::Real=6.0,
)
    px = Float64(x)
    py = Float64(y)
    r = Float64(radius)
    if indicator == 0
        npts = _accumulate_boundary_sensitivities!(
            sens, px, py, sens.sensitivities, nothing, r
        )
        npts < 10 && return 0.0
        _solve_normal_equations!(sens.ls_normal, sens.ls_rhs, 1)
        return sens.ls_rhs[1, 1]
    else
        npts = _accumulate_boundary_sensitivities!(
            sens, px, py, sens.sensitivity_component1, sens.sensitivity_component2, r
        )
        if npts < 10
            b1 = 0.0
            b2 = 0.0
        else
            _solve_normal_equations!(sens.ls_normal, sens.ls_rhs, 2)
            b1 = sens.ls_rhs[1, 1]
            b2 = sens.ls_rhs[1, 2]
        end
        p = Float64(p_norm)
        return sens.objective^(1 - p) * (b1^p + b2) / p
    end
end

function _least_squares_boundary_sensitivity(
    sens::SensitivityAnalysis,
    boundary_point::AbstractVector{<:Real},
    field::Vector{Vector{Float64}},
    radius::Real,
)
    px = Float64(boundary_point[1])
    py = Float64(boundary_point[2])
    r = Float64(radius)
    npts = _accumulate_boundary_sensitivities!(sens, px, py, field, nothing, r)
    npts < 10 && return 0.0
    _solve_normal_equations!(sens.ls_normal, sens.ls_rhs, 1)
    return sens.ls_rhs[1, 1]
end

# Accumulate the weighted normal equations for the six quadratic basis
# functions over nearby Gauss points. Returns the number of contributing
# points. `field2` may be `nothing` to solve only the first field.
function _accumulate_boundary_sensitivities!(
    sens::SensitivityAnalysis,
    px::Float64,
    py::Float64,
    field1::Vector{Vector{Float64}},
    field2::Union{Nothing,Vector{Vector{Float64}}},
    radius::Float64,
)
    mesh = sens.study.mesh
    nelx = mesh.nelx
    nely = mesh.nely
    M = sens.ls_normal
    rhs = sens.ls_rhs
    fill!(M, 0.0)
    fill!(rhs, 0.0)
    r2 = radius * radius
    rfar = 1.5 * radius
    exmin = max(0, floor(Int, px - rfar - 0.5))
    exmax = min(nelx - 1, ceil(Int, px + rfar - 0.5))
    eymin = max(0, floor(Int, py - rfar - 0.5))
    eymax = min(nely - 1, ceil(Int, py + rfar - 0.5))
    npts = 0
    for ey in eymin:eymax
        row_base = ey * nelx
        for ex in exmin:exmax
            e = row_base + ex + 1
            element = mesh.elements[e]
            centroid = element.centroid
            if abs(centroid[1] - px) > rfar || abs(centroid[2] - py) > rfar
                continue
            end
            af = element.area_fraction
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
                    r1 = w
                    r2v = xb * w
                    r3 = yb * w
                    r4 = xb * yb * w
                    r5 = xb * xb * w
                    r6 = yb * yb * w
                    row = (r1, r2v, r3, r4, r5, r6)
                    b1 = f1[j] * w
                    b2 = f2 === nothing ? 0.0 : f2[j] * w
                    for a in 1:6
                        ra = row[a]
                        for bb in 1:6
                            M[a, bb] += ra * row[bb]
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

# In-place LU solve of the n×n normal-equation matrix for `nrhs` columns.
function _solve_normal_equations!(M::Matrix{Float64}, rhs::Matrix{Float64}, nrhs::Int)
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
        (isfinite(maxabs) && maxabs > 0.0) || throw(SingularException(k))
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
            M[i, k] = 0.0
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

"""
    compute_stress_sensitivities!(sens, p_norm)

Compute the p-norm von Mises stress objective `(Σ (ρ_e σ_vm)^p)^(1/p)` and
its adjoint-based sensitivity at each Gauss point. Sets `sens.objective` and
`sens.von_mises_max`.
"""
function compute_stress_sensitivities!(sens::SensitivityAnalysis, p_norm::Real)
    study = sens.study
    mesh = study.mesh
    V = study.material.V
    B_int = sens.B_int
    CB_int = sens.CB_int
    p = Float64(p_norm)

    sens.objective = 0.0
    sens.von_mises_max = 0.0
    fill!(study.f_i, 0.0)

    ue = sens.ue
    CBu = sens.CBu
    VCBu = sens.VCBu
    lambda_i = sens.lambda_i
    for e in eachindex(mesh.elements)
        element = mesh.elements[e]
        element.area_fraction <= 0.1 && continue
        dofs = element.dof
        for i in 1:8
            ue[i] = study.u[dofs[i]]
        end
        mul!(CBu, CB_int, ue)
        mul!(VCBu, V, CBu)
        Tvm = sqrt(dot(CBu, VCBu))
        af_Tvm = element.area_fraction * Tvm
        sens.objective += af_Tvm^p
        if af_Tvm > sens.von_mises_max
            sens.von_mises_max = af_Tvm
        end
        for i in 1:8
            s = 0.0
            for j in 1:4
                s += CB_int[j, i] * VCBu[j]
            end
            lambda_i[i] = s
        end
        factor = -p * Tvm^(p - 2)
        for i in 1:8
            study.f_i[dofs[i]] += factor * lambda_i[i]
        end
    end

    sens.objective = sens.objective^(1 / p)

    for d in study.fixed_dofs
        study.f_i[d] = 0.0
    end
    solve_adjoint!(study)

    ue_adj = sens.ue_adj
    Bu = sens.Bu
    Bu_adj = sens.Bu_adj
    Bs = sens.Bs
    CBs = sens.CBs
    for e in eachindex(mesh.elements)
        element = mesh.elements[e]
        if element.area_fraction <= 0.1
            for j in 1:4
                sens.sensitivities[e][j] = 0.0
                sens.sensitivity_component1[e][j] = 0.0
                sens.sensitivity_component2[e][j] = 0.0
            end
        else
            dofs = element.dof
            for i in 1:8
                ue[i] = study.u[dofs[i]]
                ue_adj[i] = study.u_i[dofs[i]]
            end
            for j in 1:4
                mul!(Bu, Bs[j], ue)
                mul!(CBu, CBs[j], ue)
                mul!(Bu_adj, Bs[j], ue_adj)
                stress_strain_adj = dot(CBu, Bu_adj)
                mul!(VCBu, V, CBu)
                von_mises = sqrt(dot(CBu, VCBu))
                sens.von_mises[e][j] = von_mises
                sens.sensitivities[e][j] =
                    sens.objective^(1 - p) * (von_mises^p + stress_strain_adj) / p
                sens.sensitivity_component1[e][j] = von_mises * element.area_fraction
                sens.sensitivity_component2[e][j] =
                    stress_strain_adj * element.area_fraction
            end
        end
    end
    return sens.objective
end
