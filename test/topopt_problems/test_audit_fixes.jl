using TopOpt, Test, LinearAlgebra, Ferrite
using TopOpt.TopOptProblems:
    LGrid, get_node_dofs, getcloaddict, make_cload, getdim, floattype

@testset "PseudoDensities broadcasting and indexing" begin
    x = PseudoDensities([1, 2, 3])
    y = x ./ 2
    @test y isa PseudoDensities
    @test eltype(y) == Float64
    @test y.x == [0.5, 1.0, 1.5]

    z = x .> 1
    @test z isa PseudoDensities
    @test eltype(z) == Bool
    @test z.x == [false, true, true]

    xf = PseudoDensities([0.25, 0.5, 0.75])
    @test (xf .+ 1).x == [1.25, 1.5, 1.75]
    @test axes(xf) == axes(xf.x)
    @test axes(xf, 1) == axes(xf.x, 1)

    p = PseudoDensities(reshape(collect(1:6), 2, 3))
    @test setindex!(p, 10, 1, 1) === p
    @test p[1, 1] == 10
    @test setindex!(p, 7, 4) === p
    @test p[4] == 7

    tagged = PseudoDensities{true,false,true}([1, 2, 3])
    tagged_y = tagged ./ 2
    @test tagged_y isa PseudoDensities{true,false,true,Float64}
    @test similar(typeof(p), Float64, (2, 3)) isa PseudoDensities
    @test eltype(similar(typeof(p), Float64, (2, 3))) == Float64
end

@testset "3D continuum load node selection and load lengths" begin
    p3 = PointLoadCantilever((4, 2, 2), (1.0, 1.0, 1.0), 1.0, 0.3, 2.0)
    cloads = getcloaddict(p3)
    @test length(cloads) == 1
    node, f = first(cloads)
    @test length(f) == 3 == getdim(p3)
    @test f == [0.0, -2.0, 0.0]
    @test p3.ch.dh.grid.nodes[node].x ≈ Ferrite.Vec{3,Float64}((4.0, 1.0, 1.0))
    @test p3.force_dof == p3.metadata.node_dofs[2, node]
    @test length(Vector(make_cload(p3))) == Ferrite.ndofs(p3.ch.dh)

    mbb3 = HalfMBB((4, 2, 2), (1.0, 1.0, 1.0), 1.0, 0.3, 3.0)
    mbb_cloads = getcloaddict(mbb3)
    @test length(mbb_cloads) == 1
    mnode, mf = first(mbb_cloads)
    @test length(mf) == 3
    @test mf == [0.0, -3.0, 0.0]
    @test mbb3.ch.dh.grid.nodes[mnode].x ≈ Ferrite.Vec{3,Float64}((0.0, 2.0, 1.0))

    p2 = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.5)
    cload2 = getcloaddict(p2)
    @test length(only(values(cload2))) == 2
    @test only(values(cload2)) == [0.0, -1.5]
end

@testset "HeatConductionProblem Float32 promotion" begin
    h32 = HeatConductionProblem(
        (4, 4),
        (1.0f0, 1.0f0),
        1.0f0;
        Tleft=100.0f0,
        Tright=0.0f0,
        heatflux=Dict("top" => 1.0f0),
    )
    @test floattype(h32) == Float32
    @test eltype(h32.ch.inhomogeneities) == Float32
    @test h32.k isa Float32

    # Integer/default BCs still preserve a Float32 typed input.
    h32_default_bc = HeatConductionProblem((4, 4), (1.0f0, 1.0f0), 1.0f0)
    @test floattype(h32_default_bc) == Float32

    h64 = HeatConductionProblem((4, 4), (1.0, 1.0), 1.0)
    @test floattype(h64) == Float64

    solver = FEASolver(DirectSolver, h32; xmin=0.01f0)
    @test eltype(solver.u) == Float32
    solver.vars .= 1.0f0
    solver()
    @test all(isfinite, solver.u)
end

@testset "Metadata.get_node_dofs with multiple fields" begin
    grid = generate_grid(Quadrilateral, (2, 2))
    dh = DofHandler(grid)
    ip = Lagrange{RefQuadrilateral,1}()
    add!(dh, :u, ip^2)
    add!(dh, :p, ip)
    close!(dh)
    node_dofs = get_node_dofs(dh)
    nnodes = Ferrite.getnnodes(grid)
    @test size(node_dofs) == (3, nnodes)
    @test all(node_dofs .> 0)
    @test length(unique(vec(node_dofs))) == Ferrite.ndofs(dh) == 3 * nnodes
    @test sort(vec(node_dofs)) == collect(1:Ferrite.ndofs(dh))
    # The u field occupies rows 1:2 and p row 3 for every node.
    for n in 1:nnodes
        @test node_dofs[1, n] != node_dofs[2, n]
        @test node_dofs[3, n] ∉ node_dofs[1:2, n]
    end
end

@testset "LGrid right boundary and degenerate geometry guards" begin
    LL = Ferrite.Vec{2,Float64}((0.0, 0.0))
    UR = Ferrite.Vec{2,Float64}((2.0, 4.0))
    MR = Ferrite.Vec{2,Float64}((4.0, 2.0))
    for ct in (:Linear, :Quadratic)
        grid = LGrid((2, 4), (2, 2), LL, UR, MR; celltype=ct)
        right_facets = grid.facetsets["right"]
        @test length(right_facets) == 2
        for (cellidx, faceidx) in right_facets
            xs = [
                grid.nodes[n].x[1] for n in Ferrite.facets(getcells(grid, cellidx))[faceidx]
            ]
            @test all(x -> x ≈ 4.0, xs)
        end
        @test_throws ArgumentError LGrid((2, 4), (1, 2), LL, UR, MR; celltype=ct)
        @test_throws ArgumentError LGrid((2, 3), (2, 2), LL, UR, MR; celltype=ct)
    end
end

@testset "Gravity points downward in coordinates with y upward" begin
    @test TopOpt.TopOptProblems.g[2] < 0
end

@testset "Buckling accepts a supplied displacement and promotes eltype" begin
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    elementinfo = ElementFEAInfo(problem, 2, Val{:Static})
    ginfo = GlobalFEAInfo(problem)
    vars = ones(getncells(problem.ch.dh.grid))
    assemble!(ginfo, problem, elementinfo, vars)
    u = ginfo.K \ ginfo.f
    K, Kσ = buckling(problem, ginfo, elementinfo, vars; u=u)
    K2, Kσ2 = buckling(problem, ginfo, elementinfo, vars)
    @test K === K2
    @test Kσ ≈ Kσ2
    Kσs32 = get_Kσs(
        problem, Float32.(u), elementinfo.cellvalues, vars, PowerPenaltyFun(1.0), 1e-3
    )
    @test eltype(first(Kσs32)) == Float64
end
