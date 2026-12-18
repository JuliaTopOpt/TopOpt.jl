using TopOpt, Test, LinearAlgebra, Random

@testset "Algorithm audit regressions" begin
    Random.seed!(2026)

    @testset "BESO returns objective of the returned topology" begin
        problem = PointLoadCantilever((8, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        solver = FEASolver(DirectSolver, problem; xmin=0.001)
        comp = ComplianceFun(solver)
        vol = VolumeFun(solver)
        filter = DensityFilterFun(solver; rmin=1.5)
        beso = BESO(comp, vol, 0.5, filter; maxiter=5, tol=0.1, p=1.0)
        result = beso(fill(0.5, length(solver.vars)))
        expected = comp(filter(PseudoDensities(result.topology)))
        @test result.objval ≈ expected rtol = 1e-10 atol = 1e-12
    end

    @testset "GESO returns objective of the returned topology" begin
        problem = PointLoadCantilever((8, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        solver = FEASolver(DirectSolver, problem; xmin=0.001)
        comp = ComplianceFun(solver)
        vol = VolumeFun(solver)
        filter = DensityFilterFun(solver; rmin=1.5)
        geso = GESO(comp, vol, 0.5, filter; maxiter=5, tol=0.1, p=1.0)
        result = geso(fill(0.5, length(solver.vars)); seed=123)
        expected = comp(filter(PseudoDensities(result.topology)))
        @test result.objval ≈ expected rtol = 1e-10 atol = 1e-12
    end

    @testset "GESO preserves fixed genotypes and excludes them as partners" begin
        problem = PointLoadCantilever((8, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        solver = FEASolver(DirectSolver, problem; xmin=0.001)
        comp = ComplianceFun(solver)
        vol = VolumeFun(solver)
        filter = DensityFilterFun(solver; rmin=1.5)
        nel = length(solver.vars)
        black = falses(nel)
        black[1:4] .= true
        white = falses(nel)
        white[(end - 3):end] .= true
        geso = GESO(comp, vol, 0.4, filter; maxiter=12, tol=0.1, p=1.0)
        x0 = fill(0.5, nel)
        result = geso(x0; black=black, white=white, seed=321)
        @test all(result.topology[black] .== 1)
        @test all(result.topology[white] .== 0)
        @test all(geso.genotypes[:, black] .== true)
        @test all(geso.genotypes[:, white] .== false)
        @test all(geso.children[:, black] .== true)
        @test all(geso.children[:, white] .== false)

        # maxiter=0 also leaves fixed columns intact in both buffers.
        geso0 = GESO(comp, vol, 0.4, filter; maxiter=0, tol=0.1, p=1.0)
        geso0(x0; black=black, white=white, seed=322)
        @test all(geso0.genotypes[:, black] .== true)
        @test all(geso0.genotypes[:, white] .== false)
        @test all(geso0.children[:, black] .== true)
        @test all(geso0.children[:, white] .== false)
    end

    @testset "BESO/GESO input validation" begin
        problem = PointLoadCantilever((6, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        solver = FEASolver(DirectSolver, problem; xmin=0.001)
        comp = ComplianceFun(solver)
        vol = VolumeFun(solver)
        filter = DensityFilterFun(solver; rmin=1.5)

        for bad in (0.0, -0.1, 1.0, 1.5)
            @test_throws ArgumentError BESO(comp, vol, bad, filter)
            @test_throws ArgumentError GESO(comp, vol, bad, filter)
        end

        other_solver = FEASolver(DirectSolver, problem; xmin=0.001)
        other_vol = VolumeFun(other_solver)
        @test_throws ArgumentError BESO(comp, other_vol, 0.5, filter)
        @test_throws ArgumentError GESO(comp, other_vol, 0.5, filter)

        beso = BESO(comp, vol, 0.5, filter; maxiter=1, tol=0.1, p=1.0)
        geso = GESO(comp, vol, 0.5, filter; maxiter=1, tol=0.1, p=1.0)
        bad_x0 = zeros(length(solver.vars) + 1)
        @test_throws DimensionMismatch beso(bad_x0)
        @test_throws DimensionMismatch geso(bad_x0; seed=1)
    end
end
