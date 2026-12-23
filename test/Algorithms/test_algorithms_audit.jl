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

@testset "Algorithm branch coverage: GESO internals and fallbacks" begin
    Random.seed!(2028)
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.001)
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    filter = DensityFilterFun(solver; rmin=1.5)
    nel = length(solver.vars)
    vars = fill(0.5, nel)

    @testset "Nonlinear filter fallback" begin
        nonlinear = x -> PseudoDensities(x.x .^ 2)
        sens = zeros(nel)
        val = TopOpt.Algorithms._filtered_compliance_sensitivity!(
            sens, comp, nonlinear, vars
        )
        @test isfinite(val) && val > 0
        @test all(isfinite, sens)
        @test any(!iszero, sens)
        f = z -> comp(nonlinear(PseudoDensities(z)))
        @test sens ≈ Zygote.gradient(f, vars)[1] rtol = 1e-6
    end

    @testset "GESO helpers and fixed-class logic" begin
        @test TopOpt.Algorithms.get_progress(2.0, 10.0, 4.0) ≈ 0.5
        @test TopOpt.Algorithms.get_progress(-1.0, 10.0, 4.0) == 0.0
        @test TopOpt.Algorithms.get_progress(11.0, 10.0, 4.0) == 0.0
        @test TopOpt.Algorithms.get_progress(10.0, 10.0, 4.0) == 0.0
        geso0 = GESO(comp, vol, 0.5, filter; maxiter=0, tol=0.1, p=1.0)
        Pc, Pm = TopOpt.Algorithms.get_probs(geso0, 0.5)
        @test geso0.Pcmin <= Pc <= geso0.Pcmax
        @test geso0.Pmmin <= Pm <= geso0.Pmmax

        # setpenalty! on GESO and show.
        TopOpt.Utilities.setpenalty!(geso0, 2.0)
        @test geso0.penalty.p == 2.0
        io = IOBuffer()
        show(io, MIME"text/plain"(), geso0)
        @test occursin("GESO", String(take!(io)))

        # Crossover over classes with fixed, single, and empty partner classes.
        genotypes = BitMatrix(trues(3, 6))
        genotypes[:, 2] .= false
        genotypes[:, 3] .= true
        genotypes[:, 4] .= false
        genotypes[:, 5] .= true
        genotypes[:, 6] .= false
        children = copy(genotypes)
        black = falses(6)
        black[1] = true
        white = falses(6)
        white[2] = true
        Random.seed!(11)
        TopOpt.Algorithms.crossover_class!(
            children,
            genotypes,
            [1, 2],
            [3, 4],
            [5, 6],
            0.5,
            black,
            white;
            single_threshold=0.5,
        )
        @test all(children[:, 1] .== genotypes[:, 1])
        @test all(children[:, 2] .== genotypes[:, 2])
        # Single-element self class takes the single_threshold branch.
        child2 = falses(3, 2)
        gen2 = BitMatrix([true false; true false; true false])
        TopOpt.Algorithms.crossover_class!(
            child2,
            gen2,
            [1],
            [2],
            Int[],
            0.5,
            BitVector(),
            BitVector();
            single_threshold=1.0,
        )
        @test all(child2[:, 1] .== gen2[:, 2])
        # Empty other classes fall back to self-pick.
        child3 = falses(3, 2)
        TopOpt.Algorithms._crossover_class_free!(
            child3, gen2, [1], Int[], Int[], 0.5; single_threshold=1.0
        )
        @test all(child3[:, 1] .== gen2[:, 1])
        # Multi-element self class exercises the partner-sampling branches.
        gen_multi = BitMatrix([true false true; false true false; true true false])
        for seed in 1:30
            Random.seed!(seed)
            TopOpt.Algorithms._crossover_class_free!(
                falses(3, 3), gen_multi, [1, 2], [3], [3], 0.4; single_threshold=0.5
            )
        end

        # Mutation over one class with fixed masks.
        gen_m = trues(2, 3)
        vb = trues(3)
        changed = TopOpt.Algorithms.mutate_class!(
            gen_m,
            vb,
            [1, 2, 3],
            1.0,
            BitVector([true, false, false]),
            BitVector([false, true, false]);
            flip_from_zero=false,
        )
        @test changed
        @test all(gen_m[:, 1] .== true)
        @test all(gen_m[:, 2] .== true)
        @test all(gen_m[:, 3] .== false)
        changed_free = TopOpt.Algorithms._mutate_class_free!(
            gen_m, vb, [3], 1.0; flip_from_zero=true
        )
        @test changed_free
        @test all(gen_m[:, 3] .== true)

        # update! early exit when every element is fixed.
        genotypes_u = falses(3, 4)
        children_u = trues(3, 4)
        var_black = falses(4)
        TopOpt.Algorithms.update!(
            var_black,
            children_u,
            genotypes_u,
            0.0,
            0.0,
            [1, 2],
            [3],
            [4],
            BitVector(),
            BitVector();
            fixed_mask=trues(4),
        )
        @test all(iszero, var_black)
        # update! with no probability of change hits the bounded retry loop.
        genotypes_u2 = trues(3, 4)
        children_u2 = falses(3, 4)
        var_black2 = trues(4)
        black_u = BitVector([true, false, false, false])
        white_u = BitVector([false, true, false, false])
        Random.seed!(5)
        TopOpt.Algorithms.update!(
            var_black2,
            children_u2,
            genotypes_u2,
            0.0,
            0.0,
            [1, 2],
            [3],
            [4],
            black_u,
            white_u,
        )
        @test all(children_u2[:, 1] .== genotypes_u2[:, 1])
        @test all(children_u2[:, 2] .== genotypes_u2[:, 2])

        # initialize_black_white! sets both classes and leaves others untouched.
        topo = fill(0.3, 4)
        v = fill(0.3, 4)
        TopOpt.Algorithms.initialize_black_white!(
            topo,
            v,
            BitVector([true, false, false, false]),
            BitVector([false, false, false, true]),
        )
        @test topo == [1.0, 0.3, 0.3, 0.0]
        @test v == topo
    end

    @testset "GESO validation errors" begin
        geso = GESO(comp, vol, 0.5, filter; maxiter=1, tol=0.1, p=1.0)
        @test_throws DimensionMismatch geso(vars; black=trues(nel + 1))
        @test_throws DimensionMismatch geso(vars; white=trues(nel + 1))
        bad_b = falses(nel)
        bad_b[1] = true
        bad_w = falses(nel)
        bad_w[1] = true
        @test_throws ArgumentError geso(vars; black=bad_b, white=bad_w)
        # Penalty type mismatch is rejected before iteration.
        solver2 = FEASolver(DirectSolver, problem; xmin=0.001)
        comp2 = ComplianceFun(solver2)
        vol2 = VolumeFun(solver2)
        filter2 = DensityFilterFun(solver2; rmin=1.5)
        geso2 = GESO(comp2, vol2, 0.5, filter2; maxiter=1, tol=0.1, p=1.0)
        setpenalty!(solver2, RationalPenaltyFun(2.0))
        @test_throws ArgumentError geso2(vars)
    end
end
