using TopOpt
using TopOpt.TopOptProblems
using Test
using Ferrite
using LinearAlgebra

@testset "VTK I/O" begin
    # Create a simple problem
    problem = PointLoadCantilever((10, 6), (1.0, 1.0), 1.0, 0.3, 1.0)

    # Test save_mesh function exists
    @test isdefined(TopOpt.TopOptProblems.InputOutput, :save_mesh)

    # Create temporary file for VTK output
    mktempdir() do tmpdir
        vtk_path = joinpath(tmpdir, "test_output")
        # Test VTK saving with default densities
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(vtk_path, problem)
        # Verify files were created - check for .vtu or .pvtu files
        vtk_files = filter(
            f ->
                occursin("test_output", f) && (endswith(f, ".vtu") || endswith(f, ".pvtu")),
            readdir(tmpdir),
        )
        @test length(vtk_files) > 0
        # Test with custom densities
        densities = fill(0.5, getncells(problem.ch.dh.grid))
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            vtk_path * "_custom", problem, densities
        )
    end
end

@testset "Mesh types" begin
    # Test grid dimensions and properties - Ferrite grids are the mesh type
    problem = PointLoadCantilever((10, 6), (1.0, 1.0), 1.0, 0.3, 1.0)
    grid = problem.ch.dh.grid
    @test getncells(grid) == 60
    @test length(grid.nodes) == 77
    # Verify it's a Ferrite.Grid
    @test grid isa Ferrite.Grid
end

@testset "INP Parser" begin
    # Test INP file loading if files exist
    inp_dir = joinpath(@__DIR__, "..", "inp_parser")
    mbb_file = joinpath(inp_dir, "MBB.inp")
    @testset "INP file loading" begin
        # Test that we can read the INP file
        content = read(mbb_file, String)
        @test length(content) > 0
        @test occursin("*Part", content) || occursin("*Node", content)
    end
    testcube_file = joinpath(inp_dir, "testcube.inp")
    @testset "Test cube INP" begin
        content = read(testcube_file, String)
        @test length(content) > 0
    end
end

@testset "save_mesh dispatch, Float32, and VTK cell mapping" begin
    mktempdir() do tmpdir
        problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
        ncells = getncells(problem.ch.dh.grid)
        density = fill(0.6, ncells)

        # Solver, optimization-result-like, and algorithm-like dispatch.
        solver = FEASolver(DirectSolver, problem)
        solver.vars .= density
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "solver"), problem, solver
        )
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "minimizer"), problem, (minimizer=density,)
        )
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "topology"), problem, (topology=density,)
        )
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "alg2arg"), (problem=problem, vars=density)
        )
        alg_like = (
            comp=(solver=(problem=problem, vars=density),), result=(topology=density,)
        )
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "alg_beso"), alg_like
        )
        @test_throws ArgumentError TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "bad_alg"), (:not_an_algorithm,)
        )
        @test_throws ArgumentError TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "bad_problem_alg"), (comp=(solver=(problem=problem,),),)
        )

        # AbstractVector densities are accepted, including views/PseudoDensities.
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "view"), problem, view(density, :)
        )
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "pseudo"), problem, PseudoDensities(density)
        )
        @test_throws ArgumentError TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "bad_len"), problem, zeros(ncells - 1)
        )

        # Density >= 0.5 keeps all cells; all-zero density writes no cells.
        path_half = joinpath(tmpdir, "half")
        path_zero = joinpath(tmpdir, "zero")
        TopOpt.TopOptProblems.InputOutput.save_mesh(path_half, problem, fill(0.5, ncells))
        TopOpt.TopOptProblems.InputOutput.save_mesh(path_zero, problem, zeros(ncells))
        @test filesize(path_half * ".vtu") > filesize(path_zero * ".vtu")

        # Float32 problem uses Float32 default topology and coordinates.
        p32 = PointLoadCantilever((4, 2), (1.0f0, 1.0f0), 1.0f0, 0.3f0, 1.0f0)
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "f32"), p32
        )
        @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
            joinpath(tmpdir, "f32_custom"), p32, ones(Float32, ncells)
        )
    end

    # Ferrite quadratic cell mappings use the matching VTK ids: 9-node
    # biquadratic quad = 28, 8-node serendipity quad = 23.
    quad9 = TopOpt.TopOptProblems.RectilinearGrid((2, 2), (1.0, 1.0); celltype=:Quadratic)
    @test TopOpt.VTKUnstructuredData(quad9.grid).cell_types[1] == 28

    cps8 = """
    *Node, NSET=Nall
    1, 0, 0
    2, 1, 0
    3, 1, 1
    4, 0, 1
    5, .5, 0
    6, 1, .5
    7, .5, 1
    8, 0, .5
    *Element, TYPE=CPS8, ELSET=Eall
    1, 1, 2, 3, 4, 5, 6, 7, 8
    *MATERIAL, NAME=M
    *ELASTIC
    1, 0.3
    """
    raw = TopOpt.TopOptProblems.InputOutput.INP.Parser.extract_inp(IOBuffer(cps8))
    ch = TopOpt.TopOptProblems.InputOutput.INP.Parser.inp_to_ferrite(raw)
    @test TopOpt.VTKUnstructuredData(ch.dh.grid).cell_types[1] == 23
end

@testset "save_mesh comprehensive" begin
    mktempdir() do tmpdir
        @testset "Standard problem VTK export" begin
            # 2D problem
            problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
            vtk_path = joinpath(tmpdir, "test_2d")
            densities = fill(0.7, getncells(problem.ch.dh.grid))

            # Test save_mesh with densities
            @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
                vtk_path, problem, densities
            )

            # Check files were created
            files = readdir(tmpdir)
            @test any(
                f ->
                    occursin("test_2d", f) && (endswith(f, ".vtu") || endswith(f, ".pvtu")),
                files,
            )
        end

        @testset "3D problem VTK export" begin
            # Skip if 3D problems not available or too slow
            problem_3d = PointLoadCantilever((4, 4, 2), (1.0, 1.0, 1.0), 1.0, 0.3, 1.0)
            vtk_path = joinpath(tmpdir, "test_3d")

            @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(vtk_path, problem_3d)

            files = readdir(tmpdir)
            @test any(f -> occursin("test_3d", f), files)
        end

        @testset "Heat problem VTK export" begin
            # Create a heat conduction problem
            nels = (4, 4)
            sizes = (1.0, 1.0)
            problem = HeatConductionProblem(nels, sizes, 1.0; Tleft=0.0, Tright=0.0)
            vtk_path = joinpath(tmpdir, "test_heat")

            # Heat problems should also be exportable
            @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(vtk_path, problem)

            # Test with custom densities
            densities = fill(0.6, getncells(problem.ch.dh.grid))
            vtk_path2 = joinpath(tmpdir, "test_heat_densities")
            @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
                vtk_path2, problem, densities
            )

            # Verify files were created
            files = readdir(tmpdir)
            @test any(f -> occursin("test_heat", f), files)
        end

        @testset "Heat problem VTK export with temperature" begin
            nels = (4, 4)
            problem = HeatConductionProblem(
                nels, (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 1.0)
            )
            solver = FEASolver(DirectSolver, problem; xmin=0.01)
            tf = TemperatureFun(solver)
            T = tf(PseudoDensities(ones(prod(nels))))
            vtk_path = joinpath(tmpdir, "test_heat_temp")

            @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
                vtk_path, problem, solver.vars, T
            )
            files = readdir(tmpdir)
            @test any(f -> occursin("test_heat_temp", f), files)

            # A temperature field of the wrong length fails fast.
            @test_throws DimensionMismatch TopOpt.TopOptProblems.InputOutput.save_mesh(
                vtk_path * "_bad", problem, solver.vars, zeros(3)
            )
        end

        @testset "VTK with cell data" begin
            problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
            vtk_path = joinpath(tmpdir, "test_with_data")
            densities = rand(Float64, getncells(problem.ch.dh.grid))

            # Save with density data
            @test_nowarn TopOpt.TopOptProblems.InputOutput.save_mesh(
                vtk_path, problem, densities
            )
        end
    end
end
