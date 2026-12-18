using TopOpt, Test, LinearAlgebra, ChainRulesCore, Ferrite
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

@testset "Filter branch coverage: matrix gradients, metadata, and errors" begin
    using TopOpt.Utilities: RaggedArray
    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    nel = length(solver.vars)
    df = DensityFilterFun(solver; rmin=2.0)
    sf = SensFilterFun(solver; rmin=2.0)

    # Matrix-by-matrix gradient! paths.
    dy = randn(nel, 2)
    out = similar(dy)
    @test gradient!(out, df, dy) === out
    @test out ≈ df.jacobian' * dy
    out_s = similar(dy)
    @test gradient!(out_s, sf, dy) === out_s
    @test out_s ≈ sf.operator * dy

    # Matrix PseudoDensities rrule/forward paths.
    xm = PseudoDensities(rand(nel, 2))
    ym = df(xm)
    @test ym isa PseudoDensities
    @test ym.x ≈ df.jacobian * xm.x
    _, pb_df = ChainRulesCore.rrule(df, xm)
    Δm = randn(nel, 2)
    tan_df = pb_df(Δm)[2]
    @test tan_df.x ≈ df.jacobian' * Δm
    @test pb_df(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
    _, pb_sf = ChainRulesCore.rrule(sf, xm)
    tan_sf = pb_sf(Δm)[2]
    @test tan_sf.x ≈ sf.operator * Δm

    # Dimension validation guards for vector/matrix gradient! inputs.
    @test_throws DimensionMismatch gradient!(randn(nel), df, dy)
    @test_throws DimensionMismatch gradient!(randn(nel, 2), df, randn(nel))
    @test_throws DimensionMismatch gradient!(randn(nel + 1, 2), df, dy)
    @test_throws DimensionMismatch gradient!(randn(nel, 2), df, randn(nel + 1, 2))
    @test_throws DimensionMismatch gradient!(randn(nel, 2), df, randn(nel, 3))
    @test_throws DimensionMismatch gradient!(randn(nel, 2), sf, dy[:, 1])
    @test_throws DimensionMismatch gradient!(randn(nel + 1, 2), sf, dy)
    @test_throws DimensionMismatch gradient!(randn(nel, 2), sf, randn(nel + 1, 2))
    @test_throws DimensionMismatch gradient!(randn(nel, 2), sf, randn(nel, 3))

    # Constructor validation and metadata branches.
    @test_throws ArgumentError DensityFilterFun(solver, -1.0)
    @test_throws ArgumentError DensityFilterFun(solver, 0)
    @test_throws ArgumentError SensFilterFun(solver, -0.5)
    @test_throws ArgumentError SensFilterFun(solver, 0)
    @test_throws ArgumentError DensityFilterFun(solver, 2.0; metadata=:bad)
    @test_throws ArgumentError SensFilterFun(solver, 2.0; metadata=:bad)
    @test_throws ArgumentError FilterMetadata(solver, 0.0, Int)
    @test_throws ArgumentError FilterMetadata(solver, -2.0, Int)

    small_meta = FilterMetadata(Vector{Int}[[1]], Vector{Float64}[[1.0]])
    @test_throws DimensionMismatch DensityFilterFun(solver, 2.0; metadata=small_meta)
    @test_throws DimensionMismatch SensFilterFun(solver, 2.0; metadata=small_meta)

    # FilterMetadata conversion from vector-of-vectors and RaggedArray inputs.
    fm_vec = FilterMetadata([[1, 2], [3]], [[0.5, 0.5], [1.0]])
    @test fm_vec isa TopOpt.CheqFilters.FilterMetadata
    @test fm_vec.cell_neighbouring_nodes.values == [1, 2, 3]
    @test fm_vec.cell_node_weights.values == [0.5, 0.5, 1.0]
    @test eltype(fm_vec.cell_node_weights.values) == Float64
    @test length(fm_vec.node_cell_weights) == 0
    @test fm_vec.operator === nothing
    ra_n = RaggedArray([[1, 2], [3]])
    ra_w = RaggedArray([[0.5, 0.5], [1.0]])
    fm_ra = FilterMetadata(ra_n, ra_w)
    @test fm_ra.cell_neighbouring_nodes === ra_n
    @test fm_ra.cell_node_weights === ra_w
    io = IOBuffer()
    show(io, MIME"text/plain"(), fm_vec)
    @test occursin("filter metadata", lowercase(String(take!(io))))

    # SensFilterFun with metadata lacking node_cell_weights recomputes them.
    neighbours, weights = TopOpt.CheqFilters.get_neighbour_info(problem, 2.0)
    raw_meta = FilterMetadata(neighbours, weights)
    sf_raw = SensFilterFun(solver, 2.0; metadata=raw_meta)
    @test length(sf_raw.cell_weights) == Ferrite.getnnodes(problem.ch.dh.grid)
    @test all(>(0), sf_raw.cell_weights)

    # getJacobian rebuilds an operator of the wrong size.
    meta_stale = TopOpt.CheqFilters.FilterMetadata(
        raw_meta.cell_neighbouring_nodes,
        raw_meta.cell_node_weights,
        raw_meta.node_cell_weights,
        raw_meta.rmin,
        zeros(1, 1),
    )
    J = TopOpt.CheqFilters.getJacobian(solver, meta_stale)
    @test size(J) == (nel, nel)
    @test J ≈ sf_raw.operator

    # Invalid metadata shapes hit the filter-matrix validation guards.
    meta_wrong_cells = FilterMetadata(Vector{Int}[[1]], Vector{Float64}[[1.0]])
    @test_throws DimensionMismatch TopOpt.CheqFilters._build_filter_matrix(
        solver.elementinfo, meta_wrong_cells
    )
    good_neigh = [copy(raw_meta.cell_neighbouring_nodes[i]) for i in 1:nel]
    good_w = [copy(raw_meta.cell_node_weights[i]) for i in 1:nel]
    meta_len_mismatch = FilterMetadata(good_neigh, good_w[1:(end - 1)])
    @test_throws DimensionMismatch TopOpt.CheqFilters._build_filter_matrix(
        solver.elementinfo, meta_len_mismatch
    )
    meta_empty = FilterMetadata(fill(Int[], nel), fill(Float64[], nel))
    @test_throws ArgumentError TopOpt.CheqFilters._build_filter_matrix(
        solver.elementinfo, meta_empty
    )

    # Node-to-cell adjacency missing or all-zero node weights.
    ei = solver.elementinfo
    nnodes = Ferrite.getnnodes(problem.ch.dh.grid)
    empty_node_cells = RaggedArray(ones(Int, nnodes + 1), Tuple{Int,Int}[])
    bad_meta = TopOpt.TopOptProblems.Metadata(
        ei.metadata.cell_dofs,
        ei.metadata.dof_cells,
        empty_node_cells,
        ei.metadata.node_dofs,
    )
    bad_ei = TopOpt.TopOptProblems.ElementFEAInfo{2,Float64}(
        ei.Kes,
        ei.fes,
        ei.fixedload,
        ei.cellvolumes,
        ei.cellvalues,
        ei.facevalues,
        bad_meta,
        ei.cells,
    )
    @test_throws ArgumentError TopOpt.CheqFilters._build_filter_matrix(bad_ei, raw_meta)
    meta_zero_weights = TopOpt.CheqFilters.FilterMetadata(
        raw_meta.cell_neighbouring_nodes,
        raw_meta.cell_node_weights,
        zeros(nnodes),
        raw_meta.rmin,
        nothing,
    )
    @test_throws ArgumentError TopOpt.CheqFilters._build_filter_matrix(
        solver.elementinfo, meta_zero_weights
    )
end
