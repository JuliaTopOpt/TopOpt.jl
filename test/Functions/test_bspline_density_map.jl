using Test
using TopOpt
using Zygote
using LinearAlgebra

function bspline_test_problem(; nelx=12, nely=6)
    return ElasticityProblem(
        RectilinearGrid((nelx, nely), (1.0, 1.0)),
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[((Float64(nelx), nely / 2), (0.0, -1.0))],
        planestress=true,
    )
end

@testset "BSplineDensityMap" begin
    problem = bspline_test_problem()
    @testset "partition of unity and linear reproduction ($p)" for p in 0:3
        rep = BSplineDensityMap(problem; degree=p, spans=(6, 3))
        @test design_dimension(rep) == (6 + p) * (3 + p)
        @test all(≈(1.0), rep(ones(design_dimension(rep))).x)
        if p >= 1
            pts = bspline_control_points(rep)
            ρ = rep(pts[1, :] ./ 12).x
            @test ρ ≈ [c[1] / 12 for c in getcentroids(problem)] atol = 1e-12
        end
    end

    @testset "field, defaults and show" begin
        rep = BSplineDensityMap(problem)
        @test rep.spans == (12, 6) && rep.degree == (2, 2)
        c = rand(design_dimension(rep))
        ρ = rep(c).x
        @test all(
            bspline_field(rep, c, x) ≈ ρ[e] for (e, x) in enumerate(getcentroids(problem))
        )
        # the field is a partition of unity on the closed box, corners included
        for p in 0:3
            r = BSplineDensityMap(problem; degree=p, spans=(6, 3))
            o = ones(design_dimension(r))
            @test all(
                bspline_field(r, o, x) ≈ 1 for x in ((0, 0), (12, 6), (12, 0), (3.3, 6))
            )
        end
        @test occursin("B-spline", sprint(show, MIME"text/plain"(), rep))
        @test DensityRepresentation(rep) isa DensityRepresentation
    end

    @testset "gradient" begin
        rep = BSplineDensityMap(problem; degree=2, spans=(6, 3))
        solver = FEASolver(DirectSolver, problem; xmin=1e-3)
        comp = ComplianceFun(solver)
        f = c -> comp(rep(c))
        c0 = 0.3 .+ 0.4 .* rand(design_dimension(rep))
        g = Zygote.gradient(f, c0)[1]
        d = randn(length(c0))
        h = 1e-6
        @test dot(g, d) ≈ (f(c0 + h * d) - f(c0 - h * d)) / 2h rtol = 1e-5
    end

    @testset "mask" begin
        mask = trues(getncells(problem))
        mask[1:5] .= false
        rep = BSplineDensityMap(problem; spans=(6, 3), mask=mask)
        @test all(iszero, rep(ones(design_dimension(rep))).x[1:5])
        g = Zygote.gradient(c -> sum(rep(c).x), ones(design_dimension(rep)))[1]
        @test sum(g) ≈ getncells(problem) - 5
    end

    @testset "3D" begin
        p3 = ElasticityProblem(
            RectilinearGrid((6, 4, 4), (1.0, 1.0, 1.0)),
            1.0,
            0.3;
            supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
            loads=[((6.0, 2.0, 2.0), (0.0, 0.0, -1.0))],
        )
        rep = BSplineDensityMap(p3; degree=(2, 1, 1), spans=(3, 2, 2))
        n = design_dimension(rep)
        @test n == 5 * 3 * 3
        @test rep.spans == (3, 2, 2) && rep.degree == (2, 1, 1)
        @test all(≈(1.0), rep(ones(n)).x)
        @test BSplineDensityMap(p3).spans == (6, 4, 4)
        # linear reproduction along each axis
        pts = bspline_control_points(rep)
        @test size(pts) == (3, n)
        for k in 1:3
            @test rep(pts[k, :]).x ≈ [c[k] for c in getcentroids(p3)] atol = 1e-12
        end
        c = rand(n)
        ρ = rep(c).x
        @test all(bspline_field(rep, c, x) ≈ ρ[e] for (e, x) in enumerate(getcentroids(p3)))
        # gradient of compliance against central differences
        solver = FEASolver(DirectSolver, p3; xmin=1e-3)
        comp = ComplianceFun(solver)
        f = c -> comp(rep(c))
        c0 = 0.3 .+ 0.4 .* rand(n)
        g = Zygote.gradient(f, c0)[1]
        d = randn(n)
        h = 1e-6
        @test dot(g, d) ≈ (f(c0 + h * d) - f(c0 - h * d)) / 2h rtol = 1e-5
        # mask
        mask = trues(getncells(p3))
        mask[1:7] .= false
        repm = BSplineDensityMap(p3; degree=1, spans=(3, 2, 2), mask=mask)
        @test all(iszero, repm(ones(design_dimension(repm))).x[1:7])
        gm = Zygote.gradient(c -> sum(repm(c).x), ones(design_dimension(repm)))[1]
        @test sum(gm) ≈ getncells(p3) - 7
    end

    @testset "argument errors" begin
        @test_throws ArgumentError BSplineDensityMap(problem; degree=-1)
        @test_throws ArgumentError BSplineDensityMap(problem; spans=0)
        @test_throws ArgumentError BSplineDensityMap(problem; spans=(2, 2, 2))
        rep = BSplineDensityMap(problem; spans=(6, 3))
        @test_throws DimensionMismatch rep(ones(3))
        @test_throws DimensionMismatch bspline_field(rep, ones(3), (1.0, 1.0))
        @test_throws DimensionMismatch BSplineDensityMap(problem; mask=trues(3))
    end
end

@testset "BSplineDensityMap: Qian (2013), half MBB A96×32, D48×16, p = 2" begin
    # Fig. 10f of Qian (2013): compliance 223.27. MMA, SIMP penalty raised
    # from 1 by 0.04 per iteration to 3, uniform start at the volume fraction.
    problem = HalfMBB((96, 32), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
    rep = BSplineDensityMap(problem; degree=2, spans=(48, 16))
    solver = FEASolver(DirectSolver, problem; xmin=1e-9, penalty=PowerPenaltyFun(1.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    n = design_dimension(rep)
    model = Model(c -> comp(rep(c)))
    addvar!(model, zeros(n), ones(n))
    add_ineq_constraint!(model, c -> vol(rep(c)) - 0.5)
    k = Ref(0)
    ramp = (args...; kwargs...) -> (k[] += 1; setpenalty!(solver, min(1 + 0.04 * k[], 3.0)))
    none = Tolerance(; x=0.0, f=0.0, kkt=0.0)
    r1 = optimize(
        model,
        MMA87(),
        fill(0.5, n);
        options=MMAOptions(; maxiter=50, tol=none),
        callback=ramp,
    )
    setpenalty!(solver, 3.0)
    opts = MMAOptions(;
        maxiter=450,
        tol=Tolerance(; x=0.01, f=0.0, kkt=0.0, infeas=1e-3),
        convcriteria=GenericCriteria(),
    )
    r = optimize(model, MMA87(), r1.minimizer; options=opts)
    @test vol(rep(r.minimizer)) ≈ 0.5 atol = 1e-3
    @test comp(rep(r.minimizer)) ≈ 223.27 rtol = 0.01
end
