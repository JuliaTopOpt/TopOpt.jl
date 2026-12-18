using TopOpt, Test, LinearAlgebra, Random, Zygote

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

@testset "Algorithm audit fixes: explicit gradient and fevals" begin
    Random.seed!(2027)
    problem = PointLoadCantilever((6, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.001)
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    df = DensityFilterFun(solver; rmin=1.5)
    sf = SensFilterFun(solver; rmin=1.5)
    nel = length(solver.vars)
    vars = fill(0.5, nel)

    # Explicit sensitivity path matches the Zygote pullback for both filters.
    for filter in (df, sf)
        sens = zeros(nel)
        val = TopOpt.Algorithms._filtered_compliance_sensitivity!(sens, comp, filter, vars)
        f = z -> comp(filter(PseudoDensities(z)))
        fval, pb = Zygote.pullback(f, vars)
        @test val ≈ fval
        @test sens ≈ pb(1.0)[1] rtol = 1e-10
    end

    beso = BESO(comp, vol, 0.5, df; maxiter=3, tol=0.1, p=1.0)
    rb = beso(vars)
    # Three loop evaluations plus the final objective evaluation.
    @test rb.fevals == 4
    geso = GESO(comp, vol, 0.5, df; maxiter=3, tol=0.1, p=1.0)
    rg = geso(vars; seed=11)
    @test rg.fevals == 4
end
