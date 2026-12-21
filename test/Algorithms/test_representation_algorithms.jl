using Test
using TopOpt
using LinearAlgebra

@testset "BESO and GESO with design representations" begin
    grid = RectilinearGrid((8, 4), (1.0, 1.0))
    mask = trues(8 * 4)
    for e in eachindex(mask)
        iy = (e - 1) ÷ 8
        ix = (e - 1) % 8
        if ix >= 6 && iy >= 2
            mask[e] = false
        end
    end
    problem = ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[((8.0, 2.0), (0.0, -1.0))],
        domain_mask=mask,
    )
    solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(1.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    filter = DensityFilterFun(solver; rmin=1.5)
    x0 = fill(0.5, getncells(problem))
    rep = DensityRepresentation(problem)

    beso = BESO(comp, vol, 0.5, filter; maxiter=3, tol=0.1, p=1.0)
    @test beso.representation isa DensityRepresentation
    @test design_dimension(beso.representation) == length(x0)
    bres = beso(x0)
    @test all(iszero, bres.topology[.!mask])
    @test all(x -> x == 0 || x == 1, bres.topology)

    geso = GESO(comp, vol, 0.5, filter; maxiter=2, tol=0.1, p=1.0)
    @test geso.representation isa DensityRepresentation
    gres = geso(x0; seed=1)
    @test all(iszero, gres.topology[.!mask])
    @test all(x -> x == 0 || x == 1, gres.topology)

    # An explicit element-density representation is accepted.
    beso_rep = BESO(comp, vol, 0.5, filter; maxiter=1, tol=0.1, p=1.0, representation=rep)
    @test beso_rep.representation === rep

    # Level-set variables are not element-density variables; convert explicitly
    # if an element-density representation is needed.
    lsrep = TopOpt.LevelSet.SignedDistanceDensityMap(problem)
    @test_throws ArgumentError BESO(comp, vol, 0.5, filter; representation=lsrep)
    @test_throws ArgumentError GESO(comp, vol, 0.5, filter; representation=lsrep)
    converted = DensityRepresentation(lsrep)
    @test converted isa DensityRepresentation
    @test converted.problem === problem
    @test converted.mask == mask
    @test DensityRepresentation(rep) === rep

    black = falses(getncells(problem))
    black[end] = true
    @test_throws ArgumentError beso(x0; black)
    @test_throws ArgumentError geso(x0; black)
    @test_throws DimensionMismatch beso(x0; white=falses(3))
    @test_throws DimensionMismatch geso(x0; white=falses(3))

    # Explicit white vectors are combined with the domain mask.
    white = falses(getncells(problem))
    white[1] = true
    b_white = BESO(comp, vol, 0.5, filter; maxiter=1, tol=0.1, p=1.0, representation=rep)
    bw = b_white(x0; white=white)
    @test iszero(bw.topology[1])
    @test all(iszero, bw.topology[.!mask])
end
