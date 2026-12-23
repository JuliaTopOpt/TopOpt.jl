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

    # Single support tuple shorthand and multiple loads on one node.
    short_support = ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=(x -> x[1] ≈ 0.0, 1:2),
        loads=[((4.0, 1.0), (0.0, -0.25)), ((4.0, 1.0), (0.0, -0.25))],
        planestress=true,
    )
    short_loads = getcloaddict(short_support)
    @test length(short_loads) == 1
    @test sum(sum, values(short_loads)) ≈ -0.5

    # 3D problem construction and guards.
    grid3 = RectilinearGrid((2, 2, 2), (1.0, 1.0, 1.0))
    p3 = ElasticityProblem(
        grid3,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
        loads=[((2.0, 1.0, 1.0), (0.0, 0.0, -1.0))],
    )
    @test TopOpt.TopOptProblems.getdim(p3) == 3
    @test !getplanestress(p3)
    @test getrectgrid(p3) === grid3
    @test sum(sum, values(getcloaddict(p3))) ≈ -1.0
    @test_throws "planestress=true is only valid for 2D" ElasticityProblem(
        grid3, 1.0, 0.3; supports=[(x -> abs(x[1]) <= 1e-9, 1:3)], planestress=true
    )

    # Input validation branches.
    @test_throws "must constrain at least one component" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> x[1] ≈ 0.0, Int[])]
    )
    @test_throws "components must lie in 1:2" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> x[1] ≈ 0.0, 3)]
    )
    @test_throws "at least one displacement support" ElasticityProblem(
        grid, 1.0, 0.3; supports=[]
    )
    @test_throws "each support must be" ElasticityProblem(grid, 1.0, 0.3; supports=[:bad])
    @test_throws "selected no grid nodes" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> false, 1:2)]
    )
    @test_throws "load coordinate has length" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> x[1] ≈ 0.0, 1:2)], loads=[((1.0,), (0.0, -1.0))]
    )
    @test_throws "no grid node matches" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> x[1] ≈ 0.0, 1:2)], loads=[((1.3, 1.3), (0.0, -1.0))]
    )
    @test_throws "each load must be" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> x[1] ≈ 0.0, 1:2)], loads=[:bad]
    )
    @test_throws "force vector has length" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> x[1] ≈ 0.0, 1:2)], loads=[((4.0, 1.0), (0.0,))]
    )
    @test_throws "contains non-finite" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> x[1] ≈ 0.0, 1:2)], loads=[((NaN, 1.0), (0.0, -1.0))]
    )
    @test_throws "contains non-finite" ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> x[1] ≈ 0.0, 1:2)], loads=[((4.0, 1.0), (0.0, NaN))]
    )
end

@testset "ElasticityProblem 2D/3D benchmark branches" begin
    @test_throws ArgumentError LBeam(Float64; length=10, height=10, mesh=:bad)
    @test_throws "must be integers" LBeam(
        Float64; length=4.5, height=4, upperslab=2, lowerslab=2, mesh=:rectangle
    )
    @test_throws "need length > upperslab" LBeam(
        Float64; length=4, height=4, upperslab=4, lowerslab=2, mesh=:rectangle
    )
    @test_throws "load_width must be" LBeam(
        Float64; length=8, height=8, upperslab=3, lowerslab=3, mesh=:rectangle, load_width=0
    )
    loaded = LBeam(
        Float64;
        length=8,
        height=8,
        upperslab=3,
        lowerslab=3,
        mesh=:rectangle,
        load_width=3,
        force=1.5,
        planestress=true,
    )
    @test sum(sum, values(getcloaddict(loaded))) ≈ -1.5
    qrect = LBeam(
        Float64;
        celltype=:Quadratic,
        length=8,
        height=8,
        upperslab=3,
        lowerslab=3,
        mesh=:rectangle,
        planestress=true,
    )
    @test getplanestress(qrect)
    @test getncells(qrect) == 64
    qcant = PointLoadCantilever(
        (4, 2), (1.0, 1.0), 1.0, 0.3, 1.0; celltype=:Quadratic, planestress=true
    )
    qmbb = HalfMBB((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0; celltype=:Quadratic, planestress=true)
    @test getplanestress(qcant)
    @test getplanestress(qmbb)
    @test getncells(qcant) == 8
    @test getncells(qmbb) == 8
end
