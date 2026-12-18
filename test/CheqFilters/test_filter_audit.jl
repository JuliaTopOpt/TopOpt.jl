using TopOpt, Test, LinearAlgebra, ChainRulesCore
using TopOpt: PseudoDensities
using TopOpt.CheqFilters:
    SensFilterFun, DensityFilterFun, FilterMetadata, get_neighbour_info, gradient!
using NonconvexCore: getdim

@testset "Filter audit regressions" begin
    problem = PointLoadCantilever((5, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    nel = length(solver.vars)

    @testset "integer rmin is converted to floating-coordinate type" begin
        df = DensityFilterFun(solver, 2)
        sf = SensFilterFun(solver; rmin=2)
        @test df.rmin isa Float64
        @test sf.rmin isa Float64
        @test eltype(df.metadata.cell_node_weights.values) isa Type
        @test eltype(df.metadata.cell_node_weights.values) == Float64
        @test eltype(sf.metadata.cell_node_weights.values) == Float64
        neighbours, weights = get_neighbour_info(problem, 2)
        @test all(w -> eltype(w) == Float64, weights)
        @test length(neighbours) == nel
        meta = FilterMetadata(solver, 2, Int)
        @test meta isa FilterMetadata
        @test_throws ArgumentError DensityFilterFun(solver, 0)
        @test_throws ArgumentError SensFilterFun(solver, -1)
    end

    @testset "SensFilterFun primal, rrule, and getdim" begin
        sf = SensFilterFun(solver; rmin=2.0)
        @test getdim(sf) == nel
        x = PseudoDensities(rand(nel))
        y = sf(x)
        @test y isa PseudoDensities
        @test typeof(y) <: PseudoDensities{<:Any,<:Any,true}
        @test y.x == x.x

        y_rr, pb = ChainRulesCore.rrule(sf, x)
        @test y_rr isa PseudoDensities
        @test typeof(y_rr) <: PseudoDensities{<:Any,<:Any,true}
        @test y_rr.x == y.x
        @test pb(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        Δ = PseudoDensities(collect(1.0:nel) ./ nel)
        tan = pb(Δ)[2]
        @test tan isa Tangent{typeof(x)}
        @test length(tan.x) == nel
        @test all(isfinite, tan.x)
    end

    @testset "DensityFilterFun zero cotangent" begin
        df = DensityFilterFun(solver; rmin=2.0)
        x = PseudoDensities(rand(nel))
        _, pb = ChainRulesCore.rrule(df, x)
        @test pb(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
    end
end

@testset "Filter audit fixes: shared metadata and normalization" begin
    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    nel = length(solver.vars)
    meta = FilterMetadata(solver, 2.0, Int)
    # Neighbour weights are normalized per row.
    for i in 1:nel
        nodes = meta.cell_neighbouring_nodes[i]
        if length(nodes) > 0
            @test sum(meta.cell_node_weights[i]) ≈ 1.0
        end
    end
    @test meta.operator !== nothing
    df = DensityFilterFun(solver, 2.0; metadata=meta)
    sf = SensFilterFun(solver, 2.0; metadata=meta)
    @test df.metadata === meta
    @test sf.metadata === meta
    @test df.jacobian === sf.operator
    @test df.jacobian === meta.operator
    @test_throws ArgumentError DensityFilterFun(solver, 3.0; metadata=meta)
    @test_throws ArgumentError SensFilterFun(solver, 3.0; metadata=meta)

    x = rand(nel)
    dy = randn(nel)
    out = similar(dy)
    @test gradient!(out, sf, dy) === out
    @test out ≈ sf.operator * dy
    out2 = similar(dy)
    gradient!(out2, df, dy)
    @test out2 ≈ df.jacobian' * dy
end
