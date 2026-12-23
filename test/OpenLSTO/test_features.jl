# Tests for the OpenLSTO port's auxiliary features: the Mersenne-Twister RNG,
# the VTK/TXT writers, hole nucleation, and the L-beam stress minimization.

using Test
using TopOpt

const L = TopOpt.OpenLSTO

@testset "OpenLSTO MersenneTwister" begin
    rng = L.MersenneTwister()
    @test 0.0 <= rng() <= 1.0
    @test 1 <= L.integer(rng, 1, 10) <= 10
    @test isfinite(L.normal(rng))

    L.set_seed!(rng, 1234)
    @test L.get_seed(rng) == UInt32(1234)
    a = rng()
    L.set_seed!(rng, 1234)
    @test rng() == a
end

@testset "OpenLSTO level-set accessors" begin
    mesh = L.LevelSetMesh(20, 10)
    @test mesh.width == 20 && mesh.height == 10
    @test mesh.nNodes == 21 * 11
    @test mesh.nElements == 200

    ls = L.LevelSet(mesh, L.LevelSetHole[L.LevelSetHole(10, 5, 3)], 0.5, 6, false)
    L.reinitialise!(ls)
    boundary = L.LevelSetBoundary(ls)
    L.discretise!(boundary, 2)
    area = L.compute_area_fractions!(boundary)
    @test 0.0 <= area <= 200.0
    @test all(0.0 .<= [e.area for e in mesh.elements] .<= 1.0)
end

@testset "OpenLSTO level-set editing" begin
    mesh = L.LevelSetMesh(20, 10)

    # create_mesh_boundary! marks nodes inside a rectangle as domain boundary.
    L.create_mesh_boundary!(mesh, L.Coord[L.Coord(5.0, 5.0), L.Coord(10.0, 10.0)])
    @test any(n.isDomain for n in mesh.nodes)

    ls = L.LevelSet(mesh, L.LevelSetHole[L.LevelSetHole(10, 5, 3)], 0.5, 6, false)
    L.reinitialise!(ls)

    # kill_nodes! zeroes out the signed distance and fixes the nodes in a region.
    L.kill_nodes!(ls, L.Coord[L.Coord(15.0, 5.0), L.Coord(20.0, 10.0)])
    @test any(n.isFixed for n in mesh.nodes)
    @test any(ls.signedDistance .== -1e-6)

    # fix_nodes! fixes nodes; create_level_set_boundary! zeroes the signed distance.
    L.create_level_set_boundary!(ls, L.Coord[L.Coord(0.0, 0.0), L.Coord(2.0, 2.0)])
    @test any(ls.signedDistance .== 0.0)
    L.fix_nodes!(ls, L.Coord[L.Coord(0.0, 0.0), L.Coord(2.0, 2.0)])
    @test any(n.isFixed for n in mesh.nodes)
end

@testset "OpenLSTO stochastic velocity extension" begin
    mesh = L.LevelSetMesh(20, 10)
    ls = L.LevelSet(mesh, L.LevelSetHole[L.LevelSetHole(10, 5, 3)], 0.5, 6, false)
    L.reinitialise!(ls)
    boundary = L.LevelSetBoundary(ls)
    L.discretise!(boundary, 2)

    rng = L.MersenneTwister()
    # Zero temperature adds no noise, so the time step is returned unchanged.
    @test L.compute_velocities!(ls, boundary.points, 1.0, 0.0, rng) == 1.0
end

@testset "OpenLSTO input/output" begin
    mktempdir() do dir
        holes = L.LevelSetHole[
            L.LevelSetHole(8, 4, 2),
            L.LevelSetHole(16, 4, 2),
            L.LevelSetHole(24, 4, 2),
            L.LevelSetHole(12, 8, 2),
            L.LevelSetHole(20, 8, 2),
            L.LevelSetHole(28, 8, 2),
            L.LevelSetHole(8, 12, 2),
            L.LevelSetHole(16, 12, 2),
            L.LevelSetHole(24, 12, 2),
        ]
        result = L.compliance_minimization(;
            nelx=40, nely=20, holes=holes, max_iterations=2, verbose=false
        )

        @test isfile(L.save_level_set_vtk(result.level_set, 1; output_directory=dir))
        @test isfile(
            L.save_area_fractions_vtk(result.level_set.mesh, 1; output_directory=dir)
        )
        @test isfile(L.save_boundary_segments_txt(result.boundary, 1; output_directory=dir))
        @test isfile(L.save_level_set_txt(result.level_set, 1; output_directory=dir))
        @test isfile(
            L.save_area_fractions_txt(result.level_set.mesh, 1; output_directory=dir)
        )
        @test isfile(L.save_boundary_points_txt(result.boundary, 1; output_directory=dir))

        vtk = read(L.save_level_set_vtk(result.level_set, 1; output_directory=dir), String)
        @test occursin("DATASET RECTILINEAR_GRID", vtk)
        @test occursin("DIMENSIONS 41 21 1", vtk)
    end
end

@testset "OpenLSTO hole nucleation" begin
    mesh = L.LevelSetMesh(20, 10)
    ls = L.LevelSet(mesh, L.LevelSetHole[L.LevelSetHole(10, 5, 3)], 0.5, 6, false)
    L.reinitialise!(ls)
    count, h_index, h_elem = L.hole_map(mesh, ls, 1.0, 2.0)
    @test count >= 0
    @test length(h_index) == mesh.nNodes
    @test length(h_elem) == mesh.nElements

    h_lsf = fill(1.0, mesh.nNodes)
    h_nsens = [ones(2) for _ in 1:(mesh.nNodes)]
    gammas = [0.1, 0.2]
    L.get_h_lsf!(h_index, h_nsens, gammas, h_lsf)
    @test all(isfinite, h_lsf)

    area = L.hole_area_fractions(mesh, ls.signedDistance)
    @test 0.0 <= area <= mesh.nElements

    holes = L.LevelSetHole[
        L.LevelSetHole(8, 4, 2),
        L.LevelSetHole(16, 4, 2),
        L.LevelSetHole(24, 4, 2),
        L.LevelSetHole(12, 8, 2),
        L.LevelSetHole(20, 8, 2),
        L.LevelSetHole(28, 8, 2),
        L.LevelSetHole(8, 12, 2),
        L.LevelSetHole(16, 12, 2),
        L.LevelSetHole(24, 12, 2),
    ]
    result = L.compliance_minimization(;
        nelx=40, nely=20, holes=holes, max_iterations=8, hole_nucleation=true, verbose=false
    )
    @test result isa L.LevelSetResult
    @test length(result.objectives) >= 1
    @test length(result.areas) == length(result.objectives)
end

@testset "OpenLSTO stress minimization" begin
    result = L.stress_minimization(; nelx=20, nely=20, max_iterations=4, verbose=false)
    @test result isa L.LevelSetResult
    @test length(result.objectives) == 4
    @test length(result.areas) == 4
    @test all(isfinite, result.objectives)
    @test result.sensitivities.von_mises_max > 0.0
end

@testset "OpenLSTO 3D compliance minimization" begin
    result = L.compliance_minimization_3d(;
        nelx=8, nely=4, nelz=4, max_iterations=3, verbose=false
    )
    @test length(result.compliances) == 3
    @test length(result.areas) == 3
    @test result.level_set isa L.LevelSet3D
    @test result.study isa L.HexStudy
    @test all(isfinite, result.compliances)
    @test all(0.0 .<= result.areas .<= 1.0)

    triangles = L.marching_cubes_3d(8, 4, 4, result.level_set.phi)
    @test !isempty(triangles)

    mktempdir() do dir
        stl = L.write_stl(result.level_set, joinpath(dir, "mystlfile.stl"))
        @test isfile(stl)
        @test occursin("solid mysolid", read(stl, String))
    end
end

@testset "OpenLSTO boundary VTK and history" begin
    mktempdir() do dir
        pts = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        sens = [[0.1, 0.2, 0.3], [-1.0, -1.0, -1.0]]
        # 1-based point index pairs, as stored in `LevelSetBoundarySegment`.
        neighbors = [[1, 2], [2, 3]]
        path = joinpath(dir, "boundary.vtk")
        @test L.boundary_vtk(path, pts, sens, neighbors)
        content = read(path, String)
        @test occursin("DATASET UNSTRUCTURED_GRID", content)
        @test occursin("POINTS\t3\tdouble", content)
        # VTK connectivity is 0-based: the 1-based pairs (1,2) and (2,3)
        # become (0,1) and (1,2) in the file.
        @test occursin("2\t0\t1", content)
        @test occursin("2\t1\t2", content)
    end

    mktempdir() do dir
        cd(dir) do
            L.write_optimisation_history_txt([1.0, 2.0], [[0.5, 0.4]])
            @test isfile(joinpath("Output", "optimisation_history.txt"))
        end
    end
    mktempdir() do dir
        path = L.write_optimisation_history_txt(
            [1.0, 2.0], [[0.5, 0.4]]; output_directory=dir
        )
        @test path == joinpath(dir, "optimisation_history.txt")
        @test isfile(path)
    end
end

@testset "OpenLSTO hole area fractions" begin
    mesh = L.LevelSetMesh(4, 4)
    sd_linear = [node.coord.x + node.coord.y - 4.0 for node in mesh.nodes]
    sd_shifted = [node.coord.x + node.coord.y - 3.7 for node in mesh.nodes]
    @test L.hole_area_fractions(mesh, sd_linear) ≈ 8.0 atol = 1e-12
    @test L.hole_area_fractions(mesh, sd_shifted) ≈ 9.155 atol = 1e-12
    @test L.polygon_area(
        L.Coord[
            L.Coord(0.0, 0.0),
            L.Coord(1.0, 0.0),
            L.Coord(1.0, 0.0),
            L.Coord(1.0, 1.0),
            L.Coord(0.0, 1.0),
        ],
        L.Coord(0.5, 0.5),
    ) ≈ 1.0 atol = 1e-12
end

@testset "OpenLSTO stress minimization non-square L-beam" begin
    holes = L._default_lbeam_holes(20, 10)
    @test length(holes) == 5
    @test all(h -> h.r ≈ 1.0, holes)
    @test holes[1].coord.x ≈ 4.0 && holes[1].coord.y ≈ 2.0
    @test holes[4].coord.x ≈ 10.0 && holes[4].coord.y ≈ 2.0
    result = L.stress_minimization(; nelx=20, nely=10, max_iterations=1, verbose=false)
    @test 0.0 < result.areas[1] <= 1.0
    @test_throws ArgumentError L.stress_minimization(; nelx=0, nely=10, max_iterations=1)
end

@testset "OpenLSTO Newton-Raphson and pin_support guards" begin
    empty_optimizer = L.LevelSetOptimizer(L.LevelSetBoundaryPoint[], 0.5)
    @test_throws "boundaryPoints must contain at least one point" L.solve_with_newton_raphson!(
        empty_optimizer
    )
    point = L.LevelSetBoundaryPoint(
        L.Coord(5.0, 5.0),
        L.Coord(1.0, 0.0),
        1.0,
        0.0,
        -0.5,
        0.5,
        false,
        false,
        Int[],
        Int[],
        [0.0, -1.0],
    )
    zero_sens_optimizer = L.LevelSetOptimizer([point], 0.5)
    zero_sens_optimizer.length_x = 10.0
    zero_sens_optimizer.length_y = 10.0
    zero_sens_optimizer.boundary_area = 10.0
    zero_sens_optimizer.mesh_area = 100.0
    zero_sens_optimizer.max_area = 0.5
    @test_throws "finite, nonzero maximum absolute value" L.solve_with_newton_raphson!(
        zero_sens_optimizer
    )
    boundary_point = L.LevelSetBoundaryPoint(
        L.Coord(1.0, 5.0),
        L.Coord(1.0, 0.0),
        1.0,
        0.0,
        0.0,
        0.5,
        false,
        false,
        Int[],
        Int[],
        [1.0, 5.0],
    )
    zero_slope_optimizer = L.LevelSetOptimizer([boundary_point], 0.5)
    zero_slope_optimizer.length_x = 10.0
    zero_slope_optimizer.length_y = 10.0
    zero_slope_optimizer.boundary_area = 10.0
    zero_slope_optimizer.mesh_area = 100.0
    zero_slope_optimizer.max_area = 0.5
    @test_throws "zero or non-finite area slope" L.solve_with_newton_raphson!(
        zero_slope_optimizer
    )
    @test_throws ArgumentError L.perform_optimization_3d(
        Float64[], Float64[], Float64[], Float64[], 0.4, 0.25, 4.0, 4.0, 4.0, ones(64)
    )
    @test_throws "pin_support must be" L.compliance_minimization_3d(;
        nelx=4, nely=2, nelz=2, max_iterations=1, pin_support=:invalid, verbose=false
    )
end

@testset "OpenLSTO hole insertion updates narrow band" begin
    holes = L.LevelSetHole[
        L.LevelSetHole(8, 4, 2),
        L.LevelSetHole(16, 4, 2),
        L.LevelSetHole(24, 4, 2),
        L.LevelSetHole(12, 8, 2),
        L.LevelSetHole(20, 8, 2),
        L.LevelSetHole(28, 8, 2),
        L.LevelSetHole(8, 12, 2),
        L.LevelSetHole(16, 12, 2),
        L.LevelSetHole(24, 12, 2),
    ]
    result = L.compliance_minimization(;
        nelx=40,
        nely=20,
        holes=holes,
        max_iterations=8,
        max_area=0.4,
        hole_nucleation=true,
        verbose=false,
    )
    ls = result.level_set
    for (i, node) in enumerate(ls.mesh.nodes)
        expected_active =
            !node.isFixed &&
            (!node.isDomain || !ls.isFixed) &&
            abs(ls.signedDistance[i]) < ls.bandWidth
        @test node.isActive == expected_active
    end
end

@testset "OpenLSTO boundary VTK dimension and history validation" begin
    mktempdir() do dir
        pts3d = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        sens = [[0.1, 0.2, 0.3], [-1.0, -1.0, -1.0]]
        neighbors = [[1, 2], [2, 3]]
        path = joinpath(dir, "boundary3d.vtk")
        @test L.boundary_vtk(path, pts3d, sens, neighbors)
        content = read(path, String)
        @test occursin("0.0\t0.0\t0.0", content)
        @test occursin("1.0\t0.0\t0.0", content)
        @test !occursin("0.0\t0.0\t0.0\t0", content)
        @test_throws ArgumentError L.boundary_vtk(
            joinpath(dir, "empty.vtk"), Vector{Vector{Float64}}(), sens, neighbors
        )
        @test_throws DimensionMismatch L.boundary_vtk(
            joinpath(dir, "bad_sens.vtk"), pts3d, [[0.1, 0.2]], neighbors
        )
        @test_throws "outside 1:3" L.boundary_vtk(
            joinpath(dir, "bad_idx.vtk"), pts3d, sens, [[1, 4]]
        )
        @test_throws ArgumentError L.boundary_vtk(
            joinpath(dir, "bad_dim.vtk"), [[0.0, 0.0, 0.0, 0.0]], [[1.0]], [[1, 1]]
        )
    end
    @test_throws DimensionMismatch L.write_optimisation_history_txt([1.0], [Float64[]])
    @test_throws DimensionMismatch L.write_optimisation_history_txt([1.0, 2.0], [[0.5]])
    @test_throws ArgumentError L.write_optimisation_history_txt([1.0], Vector{Float64}[])
end

using SparseArrays

@testset "OpenLSTO FEA and sensitivity branch coverage" begin
    mesh = L.FEMesh(2, 2)
    material = L.SolidMaterial(1.0, 0.3, 1.0)

    # CGWorkspace and CSC lookup.
    ws = L.CGWorkspace(3)
    @test length(ws.r) == 3 && length(ws.p) == 3 && length(ws.Ap) == 3
    K = sparse([4.0 -1.0 0.0; -1.0 4.0 -1.0; 0.0 -1.0 4.0])
    @test L._find_csc_nz(K, 1, 1) > 0
    @test L._find_csc_nz(K, 3, 1) == 0

    # Empty mesh and load-length validation.
    @test_throws ArgumentError L.StationaryStudy(L.FEMesh(0, 0), material, Int[])
    study = L.StationaryStudy(mesh, material, [1, 2])
    @test_throws DimensionMismatch L.assemble_f!(study, [1], [1.0, 2.0])
    @test_throws DimensionMismatch L.assemble_f_i!(study, [1.0], [1, 2])
    f_i = L.assemble_f_i!(study, [5.0, 2.0], [1, 3])
    @test f_i[1] == 0.0 && f_i[3] == 2.0
    # Fixed DOFs are zeroed after assembling the load vector.
    f = L.assemble_f!(study, [1, 3], [2.0, 1.5])
    @test f[1] == 0.0 && f[3] == 1.5

    # CG validation branches.
    b = [1.0, 2.0, 3.0]
    x = zeros(3)
    @test_throws DimensionMismatch L.cg_solve!(ws, K, [1.0, 2.0], x)
    @test_throws DimensionMismatch L.cg_solve!(ws, K, b, zeros(2))
    @test_throws DimensionMismatch L.cg_solve!(L.CGWorkspace(2), K, b, x)
    @test_throws ArgumentError L.cg_solve!(ws, K, b, x; tol=0.0)
    @test_throws ArgumentError L.cg_solve!(ws, K, b, x; maxiter=0)
    @test_throws ArgumentError L.cg_solve!(ws, K, [NaN, 0.0, 0.0], x)
    @test L.cg_solve(K, zeros(3)) == zeros(3)

    # Compliance sensitivities skip low area-fraction elements.
    L.assemble_f!(study, [3], [1.0])
    af = fill(0.6, mesh.n_elements)
    af[1] = 0.05
    L.set_area_fractions!(study, af)
    L.assemble_K_with_area_fractions!(study)
    @test study.K[1, 1] == 1.0
    L.solve!(study)
    sens = L.SensitivityAnalysis(study)
    obj = L.compute_compliance_sensitivities!(sens)
    @test obj ≈ dot(study.f, study.u)
    @test all(iszero, sens.sensitivities[1])
    @test any(!iszero, sens.sensitivities[2])

    # Gauss point coordinate helper matches the public version.
    gps = L._gauss_point_coords_tuple(mesh, mesh.elements[1])
    @test length(gps) == 4
    gp_ref = L.gauss_point_coords(mesh, mesh.elements[1])[1]
    @test gps[1][1] ≈ gp_ref[1] && gps[1][2] ≈ gp_ref[2]

    # Boundary sensitivity interpolation guard and indicator branches.
    @test_throws DimensionMismatch L.compute_boundary_sensitivity(sens, [1.0, 2.0, 3.0])
    @test L.compute_boundary_sensitivity(sens, L.Coord(0.6, 0.5); radius=2.0) ≈
        L.compute_boundary_sensitivity(sens, 0.6, 0.5; radius=2.0)
    @test L.compute_boundary_sensitivity(sens, -10.0, -10.0; radius=0.5) == 0.0
    @test L.compute_boundary_sensitivity(sens, -10.0, -10.0; radius=0.5, indicator=1) == 0.0

    # LU solve with a pivot swap and a singular system.
    M = [0.0 2.0; 1.0 1.0]
    rhs = reshape([2.0, 3.0], 2, 1)
    sol = L._solve_normal_equations!(copy(M), copy(rhs), 1)
    @test sol[:, 1] ≈ [2.0, 1.0]
    @test_throws SingularException L._solve_normal_equations!(zeros(2, 2), zeros(2, 1), 1)

    # Stress sensitivities with low-area elements.
    L.compute_stress_sensitivities!(sens, 4.0)
    @test isfinite(sens.objective) && sens.objective >= 0
    @test all(iszero, sens.sensitivities[1])
    @test all(iszero, sens.sensitivity_component1[1])
    @test all(iszero, sens.sensitivity_component2[1])
end

@testset "OpenLSTO boundary discretization and polygon branch coverage" begin
    mesh = L.LevelSetMesh(1, 1)
    holes = L.LevelSetHole[]
    ls = L.LevelSet(mesh, holes, 0.5, 6, false)

    # nCut == 4: both diagonal configurations.
    ls.signedDistance .= [1.0, -1.0, -1.0, 1.0]
    b1 = L.LevelSetBoundary(ls)
    L.discretise!(b1, 2)
    @test length(b1.segments) == 2
    @test length(b1.points) == 4
    area1 = L.compute_area_fractions!(b1)
    @test 0.0 <= area1 <= 1.0
    ls.signedDistance .= [3.0, -1.0, -1.0, 3.0]
    b2 = L.LevelSetBoundary(ls)
    L.discretise!(b2, 2)
    @test length(b2.segments) == 2
    @test length(b2.points) == 4
    @test mesh.elements[1].status == L.ELEMENT_CENTRE_INSIDE

    # nCut == 1 with a boundary node adjacent to an outside node.
    ls.signedDistance .= [0.0, 1.0, -1.0, 1.0]
    b3 = L.LevelSetBoundary(ls)
    L.discretise!(b3, 2)
    @test length(b3.segments) >= 1
    @test length(b3.points) >= 2

    # Point reset/reuse and domain/fixed flags.
    boundary = L.LevelSetBoundary(ls)
    p_corner = L.initialise_point(boundary, L.Coord(0.0, 0.0), 2)
    @test p_corner.isDomain
    @test p_corner.negativeLimit == 0.0
    @test length(p_corner.sensitivities) == 2
    p_interior = L.initialise_point(boundary, L.Coord(0.5, 0.5), 3)
    @test !p_interior.isDomain
    @test length(p_interior.sensitivities) == 3
    @test L.add_point!(boundary, L.Coord(0.25, 0.25), 2) == 1
    @test L._add_point_reusing!(boundary, L.Coord(0.4, 0.4), 2, 0, 1) == 1
    @test boundary.points[1].coord.x == 0.4
    @test L._add_point_reusing!(boundary, L.Coord(0.75, 0.75), 2, 1, 1) == 2
    @test length(boundary.points) == 2

    # Polygon helper branches.
    @test L.polygon_area(L.Coord[], L.Coord(0.0, 0.0)) == 0.0
    @test L.polygon_area(
        L.Coord[L.Coord(0.0, 0.0), L.Coord(1.0, 0.0)], L.Coord(0.0, 0.0)
    ) == 0.0
    vertices = L.Coord[
        L.Coord(0.0, 0.0),
        L.Coord(1.0, 0.0),
        L.Coord(1.0, 1.0),
        L.Coord(0.5, 1.2),
        L.Coord(0.0, 1.0),
    ]
    work = NTuple{4,Float64}[]
    @test L._polygon_area!(vertices, L.Coord(0.5, 0.5), work) > 0
    work4 = NTuple{4,Float64}[]
    resize!(work4, 4)
    @test L._polygon_area!(vertices, L.Coord(0.5, 0.5), work4) > 0
    @test L._polygon_entry_less((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 2.0))
    @test !L._polygon_entry_less((0.0, 0.0, 1.0, 2.0), (0.0, 0.0, 1.0, 1.0))
    @test L._polygon_entry_less((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 2.0, 1.0))
    @test L._polygon_entry_less((0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 1.0, 1.0))
    @test L._polygon_entry_less((0.0, 1.0, 1.0, 1.0), (0.0, 2.0, 1.0, 1.0))
end

@testset "OpenLSTO optimizer branch coverage" begin
    mkbp(coord, sens, len=1.0) = L.LevelSetBoundaryPoint(
        coord, L.Coord(1.0, 0.0), len, 0.0, -0.5, 0.5, false, false, Int[], Int[], sens
    )
    function mkopt(pts, move=0.5)
        opt = L.LevelSetOptimizer(pts, move)
        opt.length_x = 10.0
        opt.length_y = 10.0
        opt.boundary_area = 10.0
        opt.mesh_area = 100.0
        opt.max_area = 0.05
        return opt
    end

    # Area helper functions.
    @test L._newton_area_unbounded(0.0, 10.0, 0.5, [1.0], [1.0], [-1.0], [5.0], 1) ≈ 9.5
    @test L._newton_area_lbeam(0.0, 10.0, 0.5, [1.0], [1.0], [-1.0], [0.2], [-0.5], 1) ≈ 9.5
    bp_nan = mkbp(L.Coord(5.0, 5.0), [NaN, -1.0])
    @test isnan(L._max_abs_sensitivity([bp_nan]))
    @test L._max_abs_sensitivity([mkbp(L.Coord(5.0, 5.0), [-3.0, -1.0])]) == 3.0

    # Immediate convergence when the initial area already matches the target.
    opt = mkopt([mkbp(L.Coord(5.0, 5.0), [1.0, -0.5])], 0.5)
    L.solve_with_newton_raphson!(opt)
    @test opt.lambda_f == 0.0
    @test opt.boundaryPoints[1].velocity ≈ 0.25
    @test opt.lengths == [1.0]

    # CFL scaling when the largest velocity exceeds the move limit.
    opt_cfl = mkopt(
        [mkbp(L.Coord(-1.0, 5.0), [1.0, -1.0]), mkbp(L.Coord(5.0, 5.0), [1.0, 1.0])], 0.5
    )
    L.solve_with_newton_raphson!(opt_cfl)
    @test maximum(abs(bp.velocity) for bp in opt_cfl.boundaryPoints) <= 0.5 + 1e-12
    @test opt_cfl.boundaryPoints[1].velocity ≈ 0.5

    @test_throws "finite, nonzero maximum absolute value" L.solve_with_newton_raphson!(
        mkopt([bp_nan])
    )
    @test_throws "finite, nonzero maximum absolute value" L.solve_with_newton_raphson!(
        mkopt([mkbp(L.Coord(5.0, 5.0), [0.0, -1.0])])
    )

    # L-beam optimizer convergence path.
    opt_l = mkopt([mkbp(L.Coord(4.05, 5.0), [1.0, -0.25])], 0.5)
    L.solve_lbeam_stress_with_newton_raphson!(opt_l, 0.5)
    @test isfinite(opt_l.lambda_f)
    @test isfinite(opt_l.boundaryPoints[1].velocity)

    # Saturated box bounds path (zero-area-slope branch).
    opt_sat = mkopt([mkbp(L.Coord(5.0, 5.0), [1.0, 10.0])], 0.5)
    L.solve_lbeam_stress_with_newton_raphson!(opt_sat, 0.5)
    @test isfinite(opt_sat.boundaryPoints[1].velocity)

    @test_throws "boundaryPoints must contain at least one point" L.solve_lbeam_stress_with_newton_raphson!(
        mkopt(L.LevelSetBoundaryPoint[], 0.5), 0.5
    )
    @test_throws "finite, nonzero maximum absolute value" L.solve_lbeam_stress_with_newton_raphson!(
        mkopt([bp_nan], 0.5), 0.5
    )
end

@testset "OpenLSTO 3D methods and input/output branch coverage" begin
    # Custom Gauss count and resize fallback in volume fraction calculation.
    lsm = L.LevelSet3D(2, 2, 2; num_gauss_pts=3, holes=[[1.0, 1.0, 1.0, 0.5]])
    @test lsm.num_gauss_pts == 3
    @test length(lsm.gauss_points_1d) == 3
    @test lsm.gauss_weights_1d == fill(1 / 3, 3)
    for i in eachindex(lsm.phi)
        _, _, z = L._grid_pt(lsm, i)
        lsm.phi[i] = z - 1.5
    end
    L.calculate_volume_fractions!(lsm)
    @test all(0.0 .<= lsm.volumefraction_vector .<= 1.0)
    @test any(v -> 0.0 < v < 1.0, lsm.volumefraction_vector)
    lsm.num_gauss_pts = 2
    L.calculate_volume_fractions!(lsm)
    @test length(lsm.gauss_points_1d) == 2
    lsm.phi .= 1.0
    L.calculate_volume_fractions!(lsm)
    @test all(==(1.0), lsm.volumefraction_vector)
    lsm.phi .= -1.0
    L.calculate_volume_fractions!(lsm)
    @test all(==(0.0), lsm.volumefraction_vector)

    # Marching cubes wrapper updates existing and appended boundary points.
    lsm2 = L.LevelSet3D(4, 4, 4; holes=[[2.0, 2.0, 2.0, 1.0]])
    L.marching_cubes_wrapper!(lsm2)
    n1 = lsm2.num_boundary_pts
    @test n1 > 0
    @test length(lsm2.boundary_pts) == n1
    @test length(lsm2.boundary_areas) == n1
    L.marching_cubes_wrapper!(lsm2)
    @test lsm2.num_boundary_pts == n1
    @test all(isfinite, lsm2.boundary_pts_one_vector)

    # Narrow band and extrapolated velocities.
    L.setup_narrow_band!(lsm2)
    @test !isempty(lsm2.phi_status_touched)
    resize!(lsm2.opt_vel, lsm2.num_boundary_pts)
    lsm2.opt_vel .= 0.25
    L.extrapolate_velocities!(lsm2)
    @test all(isfinite, lsm2.grid_vel)
    @test any(!iszero, lsm2.grid_vel)
    # make_box! refreshes touched statuses on a second call.
    L.make_box!(lsm2)
    @test all(x -> x == 1 || x == -1, lsm2.phi_status)

    @testset "OpenLSTO input/output edge paths" begin
        @test L._vtk_output_path(1, "base", "") == "base_0001.vtk"
        @test L._txt_output_path(2, "base", "/tmp") == joinpath("/tmp", "base_0002.txt")
        io = IOBuffer()
        @test L._write_lines(io, Float64[]) === nothing
        @test String(take!(io)) == ""
        @test L._write_lines(io, [1.0, 2.0]) === nothing
        @test String(take!(io)) == "1.0\n2.0\n"

        mktempdir() do dir
            mesh = L.LevelSetMesh(2, 2)
            ls = L.LevelSet(
                mesh, L.LevelSetHole[L.LevelSetHole(1.0, 1.0, 0.3)], 0.5, 6, false
            )
            L.reinitialise!(ls)
            fill!(ls.velocity, 0.1)
            fill!(ls.gradient, 0.2)
            path_vtk = L.save_level_set_vtk(
                ls, joinpath(dir, "ls.vtk"); is_velocity=true, is_gradient=true
            )
            content = read(path_vtk, String)
            @test occursin("SCALARS velocity", content)
            @test occursin("SCALARS gradient", content)

            path_xy = L.save_level_set_txt(ls, joinpath(dir, "ls.txt"); is_xy=true)
            @test length(split(strip(read(path_xy, String)), "\n")) == mesh.nNodes
            @test startswith(strip(read(path_xy, String)), "0.0 0.0 ")

            boundary = L.LevelSetBoundary(ls)
            L.discretise!(boundary, 2)
            L.compute_area_fractions!(boundary)
            path_area_xy = L.save_area_fractions_txt(
                mesh, joinpath(dir, "area.txt"); is_xy=true
            )
            @test length(split(strip(read(path_area_xy, String)), "\n")) == mesh.nElements

            # Empty inputs short-circuit before opening the file.
            empty_ls = L.LevelSet(
                L.LevelSetMesh(2, 2),
                L.LevelSetHole[L.LevelSetHole(1.0, 1.0, 0.3)],
                0.5,
                6,
                false,
            )
            empty!(empty_ls.signedDistance)
            empty_ls_path = joinpath(dir, "empty_ls.txt")
            @test L.save_level_set_txt(empty_ls, empty_ls_path) == empty_ls_path
            @test !isfile(empty_ls_path)
            empty_boundary = L.LevelSetBoundary(empty_ls)
            ep_path = joinpath(dir, "empty_points.txt")
            @test L.save_boundary_points_txt(empty_boundary, ep_path) == ep_path
            @test !isfile(ep_path)
            es_path = joinpath(dir, "empty_segments.txt")
            @test L.save_boundary_segments_txt(empty_boundary, es_path) == es_path
            @test !isfile(es_path)
            empty_mesh = L.LevelSetMesh(2, 2)
            empty!(empty_mesh.elements)
            ea_path = joinpath(dir, "empty_area.txt")
            @test L.save_area_fractions_txt(empty_mesh, ea_path) == ea_path
            @test !isfile(ea_path)
            ea_vtk = L.save_area_fractions_vtk(empty_mesh, joinpath(dir, "empty_area.vtk"))
            @test isfile(ea_vtk)
            @test occursin("CELL_DATA 4", read(ea_vtk, String))

            # 2D boundary VTK with no cells exercises the nsegments == 0 path.
            pts2 = [[0.0, 0.0], [1.0, 0.0]]
            path2 = joinpath(dir, "b2d.vtk")
            @test L.boundary_vtk(path2, pts2, [[0.1, 0.2]], Vector{Vector{Int}}())
            content2 = read(path2, String)
            @test occursin("POINTS\t2\tdouble", content2)
            @test occursin("CELLS\t0\t0", content2)
            @test_throws ArgumentError L.boundary_vtk(
                joinpath(dir, "badpt.vtk"), [[0.0, NaN]], [[0.1]], Vector{Vector{Int}}()
            )
            @test_throws ArgumentError L.boundary_vtk(
                joinpath(dir, "badsens.vtk"), pts2, [[0.1, NaN]], [[1, 2]]
            )
            @test_throws DimensionMismatch L.boundary_vtk(
                joinpath(dir, "badnb.vtk"), pts2, [[0.1, 0.2]], [[1, 2, 3]]
            )
            @test_throws "outside 1:2" L.boundary_vtk(
                joinpath(dir, "badidx.vtk"), pts2, [[0.1, 0.2]], [[0, 1]]
            )

            # Multiple constraints exercise the row formatting loop.
            hist = L.write_optimisation_history_txt(
                [1.0, 2.0], [[0.5, 0.4], [0.25, 0.3]]; output_directory=dir
            )
            hist_content = read(hist, String)
            @test occursin("1.0 \t 0.5\t0.25", hist_content)
            @test occursin("2.0 \t 0.4\t0.3", hist_content)
        end

        # Level-set validation guards.
        @test_throws ErrorException L._empty_level_set(L.LevelSetMesh(2, 2), 0.5, 2, false)
        @test_throws ErrorException L._empty_level_set(L.LevelSetMesh(2, 2), 0.0, 4, false)
        @test_throws ErrorException L._empty_level_set(L.LevelSetMesh(2, 2), 1.5, 4, false)

        # Nodal velocity initialisation with coincident point/node and neighbours.
        mesh = L.LevelSetMesh(4, 4)
        ls = L.LevelSet(mesh, L.LevelSetHole[L.LevelSetHole(2.0, 2.0, 1.0)], 0.5, 6, false)
        L.reinitialise!(ls)
        node = L.xy_to_index(mesh, 2, 2)
        pt = L.LevelSetBoundaryPoint(
            mesh.nodes[node].coord,
            L.Coord(1.0, 0.0),
            1.0,
            0.5,
            -0.5,
            0.5,
            false,
            false,
            Int[],
            Int[],
            [0.0, -1.0],
        )
        neighbour = mesh.nodes[node].neighbours[2]
        pt_n = L.LevelSetBoundaryPoint(
            mesh.nodes[neighbour].coord,
            L.Coord(1.0, 0.0),
            1.0,
            -0.25,
            -0.5,
            0.5,
            false,
            false,
            Int[],
            Int[],
            [0.0, -1.0],
        )
        L.initialise_velocities!(ls, [pt, pt_n])
        @test ls.velocity[node] == 0.5
        @test ls.velocityIsSet[node]
        L.compute_velocities!(ls, [pt])
        L.reinitialise!(ls)
        @test all(isfinite, ls.signedDistance)
    end
end
