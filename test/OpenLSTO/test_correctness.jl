# Unit tests for the OpenLSTO port-correctness fixes:
#  - `B_int` must accumulate `B * w * detJ` over the Gauss points (a uniform
#    strain field then gives the exact uniform stress).
#  - The Swiss-cheese seeding rounds half away from zero like `std::round`.
#  - The L-beam tip load is split over the two right-edge nodes nearest
#    (nelx, 2/5 nely), matching `lbeam.cpp`.
#  - The 3D Gauss rule is the 27-point (3x3x3) rule of `comp_min.cpp` and
#    integrates the hexahedron stiffness exactly.

using Test
using LinearAlgebra, SparseArrays, Random
using TopOpt

const L = TopOpt.OpenLSTO

@testset "OpenLSTO B_int uniform-strain stress" begin
    mesh = L.FEMesh(3, 3)
    material = L.SolidMaterial(1.0, 0.3, 1.0)
    study = L.StationaryStudy(mesh, material, Int[])
    sens = L.SensitivityAnalysis(study)

    # A uniform strain field u = (eps*x, eps*y) has strain [eps, 0, 0, eps]
    # in every element, so the B_int-based stress C * B_int * u_e must equal
    # the exact stress C * [eps, 0, 0, eps]. Without the Gauss-point
    # `w * detJ` factor in B_int the stress comes out 4x too large.
    eps = 0.001
    element = mesh.elements[1]
    ue = Float64[]
    for n in element.node_ids
        push!(ue, eps * mesh.coords[n, 1], eps * mesh.coords[n, 2])
    end
    stress = material.C * (sens.B_int * ue)
    expected = material.C * [eps, 0.0, 0.0, eps]
    @test stress ≈ expected rtol = 1e-10
end

@testset "OpenLSTO Swiss-cheese hole count" begin
    # `std::round` (C++) rounds half away from zero: w/30 = 2.5 -> 3 holes
    # across for a 75-wide mesh, and 4.5 -> 5 across for a 135-wide mesh.
    # Julia's default half-to-even rounding gives 2 and 4, and the 75-wide
    # mesh is then rejected by the `nx > 2` guard.
    holes75 = L.swiss_cheese_holes(75, 75)
    @test length(holes75) == 3 * 3 + 2 * 2
    holes135 = L.swiss_cheese_holes(135, 135)
    @test length(holes135) == 5 * 5 + 4 * 4
    # Non-tie widths are unaffected.
    holes90 = L.swiss_cheese_holes(90, 90)
    @test length(holes90) == 3 * 3 + 2 * 2
    # Meshes below 75x75 cannot hold the default pattern; the error says what to pass.
    err = try
        L.swiss_cheese_holes(40, 20)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("LevelSetHole[]", err.msg)
end

@testset "OpenLSTO L-beam two-node tip load" begin
    result = L.stress_minimization(; nelx=20, nely=20, max_iterations=1, verbose=false)
    bc = result.boundary_conditions
    @test length(bc.loads) == 2
    for (node, load) in bc.loads
        @test load ≈ [0.0, -1.5]
        # The two loaded nodes are (nelx - 1, 8) and (nelx, 8) on 20x20
        # (load_y = 2/5 * 20 = 8, 1-based node index = y * w + x + 1).
        @test node in (8 * 21 + 19 + 1, 8 * 21 + 20 + 1)
    end
    # The assembled load vector carries -1.5 on each loaded node's y-dof.
    @test sum(result.study.f) ≈ -3.0
    @test count(==(-1.5), result.study.f) == 2
end

@testset "OpenLSTO 3D Gauss rule" begin
    # The 27-point rule mirrors `GaussianQuadrature(spacedim=3, order=3)`:
    # points +-sqrt(3/5), 0 with weights 5/9, 8/9, 5/9 per direction.
    @test length(L._HEX_GAUSS_PTS) == 27
    @test length(L._HEX_GAUSS_WS) == 27
    @test sum(L._HEX_GAUSS_WS) ≈ 8.0                      # volume of [-1, 1]^3
    @test sum(w * p[1]^2 for (w, p) in zip(L._HEX_GAUSS_WS, L._HEX_GAUSS_PTS)) ≈ 8 / 3
    @test sum(w * p[1]^4 for (w, p) in zip(L._HEX_GAUSS_WS, L._HEX_GAUSS_PTS)) ≈ 8 / 5

    # Both the 27-point and the 2x2x2 rule integrate the trilinear-hex
    # stiffness integrand (quadratic per direction) exactly, so the element
    # stiffness must agree between the two rules.
    material = L.HexMaterial(1.0, 0.3, 1.0)
    Bs27 = [L._hex_B_matrix(p...) for p in L._HEX_GAUSS_PTS]
    ws27 = collect(L._HEX_GAUSS_WS)
    K27 = L._hex_element_stiffness(material, Bs27, ws27)
    pts8 = (
        (-1 / sqrt(3), -1 / sqrt(3), -1 / sqrt(3)),
        (1 / sqrt(3), -1 / sqrt(3), -1 / sqrt(3)),
        (-1 / sqrt(3), 1 / sqrt(3), -1 / sqrt(3)),
        (1 / sqrt(3), 1 / sqrt(3), -1 / sqrt(3)),
        (-1 / sqrt(3), -1 / sqrt(3), 1 / sqrt(3)),
        (1 / sqrt(3), -1 / sqrt(3), 1 / sqrt(3)),
        (-1 / sqrt(3), 1 / sqrt(3), 1 / sqrt(3)),
        (1 / sqrt(3), 1 / sqrt(3), 1 / sqrt(3)),
    )
    Bs8 = [L._hex_B_matrix(p...) for p in pts8]
    K8 = L._hex_element_stiffness(material, Bs8, ones(8))
    @test K27 ≈ K8 atol = 1e-13
end

@testset "OpenLSTO 3D Eikonal reinitialization" begin
    lsm = L.LevelSet3D(4, 4, 4)
    for i in eachindex(lsm.phi)
        _, _, z = L._grid_pt(lsm, i)
        lsm.phi[i] = 0.5 * (z - 2)
    end
    L.reinitialise!(lsm)
    for i in eachindex(lsm.phi)
        _, _, z = L._grid_pt(lsm, i)
        @test lsm.phi[i] ≈ z - 2 atol = 1e-10
    end
    L.compute_gradients!(lsm)
    narrow = lsm.phi_status .== 1
    @test any(narrow)
    @test all(g -> isapprox(g, 1.0; atol=1e-8), lsm.grid_gradient[narrow])
end

@testset "OpenLSTO 3D volume fraction clamp" begin
    lsm = L.LevelSet3D(4, 4, 4)
    for i in eachindex(lsm.phi)
        _, _, z = L._grid_pt(lsm, i)
        lsm.phi[i] = z - 2.0
    end
    L.calculate_volume_fractions!(lsm)
    @test all(0.0 .<= lsm.volumefraction_vector .<= 1.0)
    @test sum(lsm.volumefraction_vector) ≈ 32.0 atol = 1e-10
end

@testset "OpenLSTO 3D circular hole signed distance" begin
    lsm = L.LevelSet3D(6, 6, 6; holes=[[2.0, 2.0, 2.0, 1.0]])
    # Point (4, 2, 2) is two units from the hole centre (radius 1), so the
    # distance to the circle is 1, not sqrt(2^2 - 1^2).
    @test lsm.phi[L._idx3(lsm, 4, 2, 2)] ≈ 1.0 atol = 1e-12
    @test lsm.phi[L._idx3(lsm, 2, 2, 2)] ≈ -1.0 atol = 1e-12
end

@testset "OpenLSTO polygon interface sign" begin
    mesh = L.LevelSetMesh(10, 10)
    ls = L.LevelSet(mesh, L.LevelSetHole[L.LevelSetHole(5, 5, 1)], 0.5, 6, false)
    points = L.Coord[
        L.Coord(3.0, 3.0), L.Coord(7.0, 3.0), L.Coord(7.0, 7.0), L.Coord(3.0, 7.0)
    ]
    L.initialise!(ls, points)
    @test ls.signedDistance[L.xy_to_index(mesh, 5, 5)] > 0.0
    @test ls.signedDistance[L.xy_to_index(mesh, 1, 5)] < 0.0
    # An explicitly closed vertex list gives the same field.
    closed = vcat(points, points[1:1])
    closed_ls = L.LevelSet(
        L.LevelSetMesh(10, 10), L.LevelSetHole[L.LevelSetHole(5, 5, 1)], 0.5, 6, false
    )
    L.initialise!(closed_ls, closed)
    @test closed_ls.signedDistance ≈ ls.signedDistance atol = 1e-12
    @test_throws ArgumentError L.initialise!(ls, points[1:2])
end

@testset "OpenLSTO boundary sensitivity reference equivalence" begin
    mesh = L.FEMesh(12, 8)
    material = L.SolidMaterial(1.0, 0.3, 1.0)
    w = 13
    fixed_dofs = Int[]
    for y in 0:8
        node = y * w + 1
        push!(fixed_dofs, 2node - 1, 2node)
    end
    study = L.StationaryStudy(mesh, material, fixed_dofs)
    sens = L.SensitivityAnalysis(study)
    load_node = 4 * w + 12 + 1
    L.assemble_f!(study, [2load_node - 1, 2load_node], [0.0, -0.5])
    L.set_area_fractions!(study, fill(0.7, mesh.n_elements))
    L.assemble_K_with_area_fractions!(study)
    L.solve!(study)
    L.compute_compliance_sensitivities!(sens)

    # Brute-force old weighted least-squares reference for one point.
    function reference_compliance_boundary(sens, bp, radius)
        r2 = radius * radius
        rows = Vector{Vector{Float64}}()
        b = Float64[]
        for e in eachindex(sens.study.mesh.elements)
            element = sens.study.mesh.elements[e]
            centroid = element.centroid
            if abs(centroid[1] - bp[1]) > 1.5 * radius ||
                abs(centroid[2] - bp[2]) > 1.5 * radius
                continue
            end
            for j in 1:4
                gp = sens.gauss_coords[e][j]
                xb = gp[1] - bp[1]
                yb = gp[2] - bp[2]
                d2 = xb * xb + yb * yb
                if d2 < r2
                    distance = sqrt(d2)
                    wgt = element.area_fraction / distance
                    push!(
                        rows,
                        [
                            wgt,
                            xb * wgt,
                            yb * wgt,
                            xb * yb * wgt,
                            xb * xb * wgt,
                            yb * yb * wgt,
                        ],
                    )
                    push!(b, sens.sensitivities[e][j] * wgt)
                end
            end
        end
        length(b) < 10 && return 0.0
        return (permutedims(hcat(rows...)) \ b)[1]
    end

    for bp in ([3.4, 4.2], [8.7, 2.1], [6.2, 6.6])
        ref = reference_compliance_boundary(sens, bp, 2.0)
        @test L.compute_boundary_sensitivity(sens, bp) ≈ ref rtol = 1e-10 atol = 1e-12
        @test L.compute_boundary_sensitivity(sens, bp...) ≈ ref rtol = 1e-10 atol = 1e-12
        @test L.compute_boundary_sensitivity(sens, L.Coord(bp[1], bp[2])) ≈ ref rtol = 1e-10 atol =
            1e-12
    end

    # Stress sensitivities combine both fields in one scan; compare to a
    # brute-force two-field fit.
    L.compute_stress_sensitivities!(sens, 6.0)
    function reference_stress_boundary(sens, bp, radius, p)
        function fit(field)
            r2 = radius * radius
            rows = Vector{Vector{Float64}}()
            b = Float64[]
            for e in eachindex(sens.study.mesh.elements)
                element = sens.study.mesh.elements[e]
                centroid = element.centroid
                if abs(centroid[1] - bp[1]) > 1.5 * radius ||
                    abs(centroid[2] - bp[2]) > 1.5 * radius
                    continue
                end
                for j in 1:4
                    gp = sens.gauss_coords[e][j]
                    xb = gp[1] - bp[1]
                    yb = gp[2] - bp[2]
                    d2 = xb * xb + yb * yb
                    if d2 < r2
                        distance = sqrt(d2)
                        wgt = element.area_fraction / distance
                        push!(
                            rows,
                            [
                                wgt,
                                xb * wgt,
                                yb * wgt,
                                xb * yb * wgt,
                                xb * xb * wgt,
                                yb * yb * wgt,
                            ],
                        )
                        push!(b, field[e][j] * wgt)
                    end
                end
            end
            length(b) < 10 && return 0.0
            return (permutedims(hcat(rows...)) \ b)[1]
        end
        b1 = fit(sens.sensitivity_component1)
        b2 = fit(sens.sensitivity_component2)
        return sens.objective^(1 - p) * (b1^p + b2) / p
    end
    for bp in ([4.1, 5.2], [7.8, 3.4])
        ref = reference_stress_boundary(sens, bp, 2.0, 6.0)
        @test L.compute_boundary_sensitivity(sens, bp...; indicator=1, p_norm=6.0) ≈ ref rtol =
            1e-10 atol = 1e-12
    end

    # 3D boundary sensitivity against a brute-force scan.
    hex_mesh = L.HexStudy(5, 3, 3, L.HexMaterial(1.0, 0.3, 1.0), Int[])
    hex_mesh.area_fractions .= 0.6
    for e in axes(hex_mesh.sensitivities, 1), g in axes(hex_mesh.sensitivities, 2)
        hex_mesh.sensitivities[e, g] = -0.1 * e - 0.01 * g
    end
    function reference_hex_boundary(study, bp, radius)
        r2 = radius * radius
        rows = Vector{Vector{Float64}}()
        b = Float64[]
        n_gauss = length(L._HEX_GAUSS_PTS)
        for e in eachindex(study.area_fractions)
            base = (e - 1) * n_gauss * 3
            for g in 1:n_gauss
                off = base + (g - 1) * 3
                xb = study.gauss_coords[off + 1] - bp[1]
                yb = study.gauss_coords[off + 2] - bp[2]
                zb = study.gauss_coords[off + 3] - bp[3]
                if abs(xb) > 1.5 * radius ||
                    abs(yb) > 1.5 * radius ||
                    abs(zb) > 1.5 * radius
                    continue
                end
                d2 = xb * xb + yb * yb + zb * zb
                if d2 < r2
                    distance = sqrt(d2)
                    wgt = study.area_fractions[e] / distance
                    push!(
                        rows,
                        [
                            wgt,
                            xb * wgt,
                            yb * wgt,
                            zb * wgt,
                            xb * yb * wgt,
                            xb * zb * wgt,
                            yb * zb * wgt,
                            xb * xb * wgt,
                            yb * yb * wgt,
                            zb * zb * wgt,
                        ],
                    )
                    push!(b, study.sensitivities[e, g] * wgt)
                end
            end
        end
        length(b) < 10 && return 0.0
        return (permutedims(hcat(rows...)) \ b)[1]
    end
    for bp in ([1.3, 1.4, 1.2], [3.5, 2.1, 1.7])
        ref = reference_hex_boundary(hex_mesh, bp, 2.0)
        @test L.hex_boundary_sensitivity(hex_mesh, bp) ≈ ref rtol = 1e-10 atol = 1e-12
        @test L.hex_boundary_sensitivity(hex_mesh, bp...) ≈ ref rtol = 1e-10 atol = 1e-12
    end
end

@testset "OpenLSTO 3D make_box coherence and FMM restore" begin
    lsm = L.LevelSet3D(4, 4, 4; holes=[[2.0, 2.0, 2.0, 1.0]])
    @test lsm.phi_temp == lsm.phi
    for i in eachindex(lsm.phi)
        @test (lsm.phi_status[i] == 1) == (abs(lsm.phi[i]) <= lsm.narrow_band_cells)
    end

    fmm = L.FastMarchingMethod(L.LevelSetMesh(5, 5))
    sd = ones(36)
    vel = zeros(36)
    before = copy(sd)
    @test_throws "There are no frozen nodes" L.march!(fmm, sd, vel)
    @test sd == before
end

@testset "OpenLSTO CG solver guards" begin
    K = sparse([4.0 -1.0 0.0; -1.0 4.0 -1.0; 0.0 -1.0 4.0])
    b = [1.0, 2.0, 3.0]
    x = L.cg_solve(K, b)
    @test K * x ≈ b rtol = 1e-8
    @test L.cg_solve(K, zeros(3)) == zeros(3)
    @test_throws DimensionMismatch L.cg_solve(K, [1.0, 2.0])
    @test_throws ArgumentError L.cg_solve(sparse([0.0 0.0; 0.0 -1.0]), [1.0, 0.0])
    @test_throws "cg_solve did not converge" L.cg_solve(
        sparse([2.0 -1.0; -1.0 2.0]), [1.0, 0.0]; tol=1e-12, maxiter=1
    )
    x_unconverged = L.cg_solve(
        sparse([2.0 -1.0; -1.0 2.0]),
        [1.0, 0.0];
        tol=1e-12,
        maxiter=1,
        throw_on_nonconvergence=false,
    )
    @test length(x_unconverged) == 2
    @test all(isfinite, x_unconverged)
end

@testset "OpenLSTO small helper branches" begin
    # Heap reset and empty peek error.
    heap = L.Heap(4)
    idx = push!(heap, 7, 1.0)
    @test idx == 1
    @test L.peek(heap) == 1.0
    L.reset!(heap)
    @test isempty(heap)
    @test_throws "peek: Heap is empty" L.peek(heap)

    # Triangle clipping with 0, 1, 2, and 3 positive vertices.
    p1, p2, p3 = L.Coord(0.0, 0.0), L.Coord(2.0, 0.0), L.Coord(0.0, 2.0)
    @test L._clip_triangle_positive_area(p1, -1.0, p2, -1.0, p3, -1.0) == 0.0
    @test L._clip_triangle_positive_area(p1, 1.0, p2, 1.0, p3, 1.0) ≈ 2.0
    @test L._clip_triangle_positive_area(p1, 1.0, p2, -1.0, p3, -1.0) > 0.0
    @test L._clip_triangle_positive_area(p1, 1.0, p2, 1.0, p3, -1.0) > 0.0
    @test L._clip_triangle_positive_area(p1, 1.0, p2, 0.0, p3, -1.0) > 0.0

    # Hole index length validation.
    mesh = L.LevelSetMesh(4, 4)
    ls = L.LevelSet(mesh, L.LevelSetHole[], 0.5, 6, false)
    @test_throws DimensionMismatch L._fill_hole_index!(fill(false, 3), mesh, ls, 1, 1.0)

    # Marching cubes through the immutable wrapper and iso value path.
    lsm = L.LevelSet3D(3, 3, 3)
    tris = L.marching_cubes_3d(3, 3, 3, lsm.phi; iso_value=0.5)
    @test tris isa Vector
    buf = NTuple{3,NTuple{3,Float64}}[]
    @test L._marching_cubes_3d!(buf, 3, 3, 3, lsm.phi, 0.5) === buf

    # 3D Newton volume helper.
    @test L._newton_volume_3d(0.0, 10.0, [1.0], [5.0], 0.5, [-1.0], [1.0], 1) ≈ 10.5

    # 3D optimization with a provided output buffer.
    out = zeros(1)
    res = L.perform_optimization_3d(
        [1.0, 2.0, 3.0],
        [1.0],
        [1.0],
        [-1.0],
        0.5,
        0.5,
        3.0,
        3.0,
        3.0,
        [0.5, 0.5, 0.5];
        out=out,
    )
    @test res === out
    @test all(isfinite, res)
    @test res[1] <= 0.5 + 1e-12 && res[1] >= -0.5 - 1e-12

    # Fast marching with grid points on the interface (frozen zeros).
    fmm = L.FastMarchingMethod(L.LevelSetMesh(5, 5))
    sd = zeros(36)
    for i in eachindex(sd)
        x = (i - 1) % 6
        y = (i - 1) ÷ 6
        sd[i] = x - 2.5
    end
    L.march!(fmm, sd)
    @test all(isfinite, sd)
    vel = zeros(36)
    L.march!(fmm, copy(sd), vel)
    @test all(isfinite, vel)
end
