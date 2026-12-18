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
