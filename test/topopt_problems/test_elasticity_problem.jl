using Test
using TopOpt
using LinearAlgebra
using Ferrite

@testset "ElasticityProblem canonical construction" begin
    grid = RectilinearGrid((4, 2), (1.0, 1.0))
    problem = ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> x[1] ≈ 0.0, 1:2)],
        loads=[((4.0, 1.0), (0.0, -0.5))],
        planestress=true,
    )
    @test problem isa StiffnessTopOptProblem
    @test problem isa ElasticityProblem
    @test TopOpt.TopOptProblems.getdim(problem) == 2
    @test getplanestress(problem)
    @test getrectgrid(problem) === grid
    @test getdomainmask(problem) === nothing
    @test getncells(problem) == 8
    loads = getcloaddict(problem)
    @test length(loads) == 1
    @test sum(sum, values(loads)) ≈ -0.5

    legacy = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 0.5; planestress=true)
    s_canon = FEASolver(DirectSolver, problem; xmin=0.0)
    s_legacy = FEASolver(DirectSolver, legacy; xmin=0.0)
    fill!(s_canon.vars, 0.5)
    fill!(s_legacy.vars, 0.5)
    s_canon()
    s_legacy()
    @test dot(s_canon.u, s_canon.globalinfo.f) ≈ dot(s_legacy.u, s_legacy.globalinfo.f) rtol =
        1e-10
    @test s_canon.u ≈ s_legacy.u rtol = 1e-10

    mask = trues(getncells(problem))
    mask[end] = false
    masked = ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> x[1] ≈ 0.0, 1:2)],
        loads=[((4.0, 1.0), (0.0, -0.5))],
        planestress=true,
        domain_mask=mask,
    )
    @test getdomainmask(masked) == mask
    @test_throws DimensionMismatch ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> x[1] ≈ 0.0, 1:2)],
        loads=[((4.0, 1.0), (0.0, -0.5))],
        domain_mask=falses(3),
    )

    qgrid = RectilinearGrid((4, 2), (1.0, 1.0); celltype=:Quadratic)
    qproblem = ElasticityProblem(
        qgrid,
        1.0,
        0.3;
        supports=[(x -> x[1] ≈ 0.0, 1:2)],
        loads=[((4.0, 1.0), (0.0, -0.5))],
        planestress=true,
    )
    @test getncells(qproblem) == 8
    @test Ferrite.getorder(qproblem.ch.dh.subdofhandlers[1].field_interpolations[1].ip) == 2
    qsolver = FEASolver(DirectSolver, qproblem; xmin=0.0)
    fill!(qsolver.vars, 0.5)
    qsolver()
    @test all(isfinite, qsolver.u)
end
