using TopOpt, Test, LinearAlgebra, StaticArrays, SparseArrays, Ferrite
using TopOpt.FEA: default_quad_order
using TopOpt.TopOptProblems: getcloaddict, rawmatrix
using TopOpt.TrussTopOptProblems:
    PointLoadCantileverTruss,
    TrussGrid,
    TrussProblem,
    TrussFEACrossSec,
    TrussFEAMaterial,
    compute_local_axes,
    load_truss_geo,
    load_truss_json

@testset "Truss cross-section arithmetic and conversion" begin
    cs = TrussFEACrossSec(2.0)
    @test 4.0 - cs == TrussFEACrossSec(2.0)
    @test 4.0 / cs == TrussFEACrossSec(2.0)
    @test promote_type(typeof(cs), Int) == TrussFEACrossSec{Float64}
    @test convert(TrussFEACrossSec{Float32}, cs) == TrussFEACrossSec(2.0f0)
    @test convert(TrussFEACrossSec{Float64}, 3) == TrussFEACrossSec(3.0)
    p1, p2 = promote(cs, 2)
    @test p1 == TrussFEACrossSec(2.0)
    @test p2 == TrussFEACrossSec(2.0)
end

@testset "PointLoadCantileverTruss 3D direction and neighbor counts" begin
    p2 = PointLoadCantileverTruss((4, 2), (1.0, 1.0), 1.0, 0.3, 2.0)
    l2 = only(getnodeset(p2.truss_grid.grid, "force"))
    @test p2.force[l2] == SVector{2,Float64}(0.0, -2.0)

    p3 = PointLoadCantileverTruss((4, 2, 2), (1.0, 1.0, 1.0), 1.0, 0.3, 2.0; k_connect=1)
    l3 = only(getnodeset(p3.truss_grid.grid, "force"))
    @test p3.force[l3] == SVector{3,Float64}(0.0, -2.0, 0.0)
    @test p3.truss_grid.grid.nodes[l3].x ≈ Ferrite.Vec{3,Float64}((4.0, 1.0, 1.0))

    # In 3D, k_connect=1 gives (2*1+1)^3 - 1 = 26 neighbors. On the 3x3x3-node
    # mesh every node connects to all 26 others, yielding 27*26/2 members.
    p_small = PointLoadCantileverTruss((2, 2, 2), (1.0, 1.0, 1.0); k_connect=1)
    grid = p_small.truss_grid.grid
    @test length(grid.cells) == 27 * 26 ÷ 2
    center = findfirst(n -> n.x ≈ Ferrite.Vec{3,Float64}((1.0, 1.0, 1.0)), grid.nodes)
    @test center !== nothing
    @test count(cell -> center in cell.nodes, grid.cells) == 26

    @test_throws ArgumentError PointLoadCantileverTruss((4, 2), (1.0, 1.0); k_connect=0)
    @test_throws ArgumentError PointLoadCantileverTruss((2, 2), (1.0, 1.0); k_connect=2)
    @test default_quad_order(p2) == 1
    @test default_quad_order(p3) == 1
end

@testset "TrussGrid and TrussProblem validation" begin
    nodes = Matrix{Float64}([0.0 1.0; 0.0 0.0])
    elems_ok = Matrix{Int}([1 1; 2 2])
    A = [TrussFEACrossSec(1.0), TrussFEACrossSec(2.0)]
    g = TrussGrid(nodes, elems_ok; crosssecs=A)
    @test g isa TrussGrid
    @test_throws DimensionMismatch TrussGrid(
        nodes, elems_ok; crosssecs=TrussFEACrossSec{Float64}[TrussFEACrossSec(1.0)]
    )
    @test_throws DimensionMismatch TrussGrid(
        g.grid, TrussFEACrossSec{Float64}[TrussFEACrossSec(1.0)]
    )
    @test_throws ArgumentError TrussGrid(nodes, Matrix{Int}([1 1; 2 3]))

    bad_keys_nodes = Dict(
        2 => SVector(0.0, 0.0), 3 => SVector(1.0, 0.0), 4 => SVector(0.0, 1.0)
    )
    good_elems = Dict(1 => (2, 3), 2 => (3, 4))
    @test_throws ArgumentError TrussGrid(bad_keys_nodes, good_elems)
    good_nodes = Dict(
        1 => SVector(0.0, 0.0), 2 => SVector(1.0, 0.0), 3 => SVector(0.0, 1.0)
    )
    bad_elems = Dict(0 => (1, 2), 1 => (2, 3))
    @test_throws ArgumentError TrussGrid(good_nodes, bad_elems)
    @test_throws ArgumentError TrussGrid(good_nodes, Dict(1 => (1, 1)))

    loads = Dict(2 => SVector(0.0, -1.0))
    fixities = Dict(1 => SVector(true, true))
    prob = TrussProblem(good_nodes, Dict(1 => (1, 2)), loads, fixities)
    @test prob isa TrussProblem
    @test_throws ArgumentError TrussProblem(
        good_nodes, Dict(1 => (1, 2)), Dict(99 => SVector(0.0, -1.0)), fixities
    )
    @test_throws ArgumentError TrussProblem(
        good_nodes, Dict(1 => (1, 2)), loads, Dict(99 => SVector(true, true))
    )
    @test_throws ArgumentError TrussProblem(
        good_nodes, Dict(1 => (1, 2)), Dict(2 => SVector(NaN, -1.0)), fixities
    )
    @test_throws ArgumentError TrussProblem(
        good_nodes, Dict(1 => (1, 2)), loads, fixities; celltype=:Quadratic
    )
end

@testset "compute_local_axes type-scaled tolerances" begin
    for T in (Float32, Float64)
        up = compute_local_axes(Ferrite.Vec{3,T}((0, 0, 0)), Ferrite.Vec{3,T}((0, 0, 2)))
        @test eltype(up) == T
        @test up[:, 1] ≈ [0, 0, 1]
        @test up' * up ≈ I atol = 10 * eps(T)
        down = compute_local_axes(Ferrite.Vec{3,T}((0, 0, 0)), Ferrite.Vec{3,T}((0, 0, -2)))
        @test down[:, 1] ≈ [0, 0, -1]
        @test down' * down ≈ I atol = 10 * eps(T)
        tilted = compute_local_axes(
            Ferrite.Vec{3,T}((1, 2, 3)), Ferrite.Vec{3,T}((2, 4, 6.5))
        )
        @test tilted' * tilted ≈ I atol = 10 * eps(T)
        @test tilted[:, 1] ≈ normalize([1, 2, 3.5])
        R2 = compute_local_axes(Ferrite.Vec{2,T}((0, 0)), Ferrite.Vec{2,T}((1, 1)))
        @test eltype(R2) == T
        @test R2' * R2 ≈ I atol = 10 * eps(T)
    end
    @test_throws ArgumentError compute_local_axes(
        Ferrite.Vec{3,Float64}((0, 0, 0)), Ferrite.Vec{3,Float64}((0, 0, 0))
    )
    @test_throws ArgumentError compute_local_axes(
        Ferrite.Vec{3,Float64}((NaN, 0, 0)), Ferrite.Vec{3,Float64}((0, 0, 1))
    )
end

@testset "load_truss_geo IO and 3D parsing" begin
    geo3d = """
    truss3d
    3 2
    1 0 0 0
    2 0 0 1.0d0
    3 1 .5 2
    1 1 2
    2 2 3
    1
    1
    2 0 -1.0 .5
    2
    1 0 1 0
    3 1 1 1
    """
    nodes, elems, fixities, load_cases = load_truss_geo(IOBuffer(geo3d))
    @test nodes isa Dict{Int,SVector{3,Float64}}
    @test length(nodes) == 3
    @test nodes[2] ≈ SVector(0.0, 0.0, 1.0)
    @test nodes[3] ≈ SVector(1.0, 0.5, 2.0)
    @test elems == Dict(1 => (1, 2), 2 => (2, 3))
    @test load_cases[1][2] ≈ SVector(0.0, -1.0, 0.5)
    @test fixities[1] == SVector(true, false, true)
    @test fixities[3] == SVector(false, false, false)

    # Errors carry clear validation messages instead of @assert failures.
    bad_elem = replace(geo3d, "2 2 3" => "2 2 4")
    @test_throws ArgumentError load_truss_geo(IOBuffer(bad_elem))
    bad_flag = replace(geo3d, "1 0 1 0" => "1 0 2 0")
    @test_throws ArgumentError load_truss_geo(IOBuffer(bad_flag))
    bad_dim = replace(geo3d, "1 0 0 0\n2 0 0 1.0d0" => "1 0 0\n2 0 1.0d0")
    @test_throws DimensionMismatch load_truss_geo(IOBuffer(bad_dim))
    @test_throws ArgumentError load_truss_geo(IOBuffer("name\n"))
end

@testset "Truss closed-form element matrices and volumes" begin
    problem = PointLoadCantileverTruss((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem)
    ei = solver.elementinfo
    grid = problem.truss_grid.grid
    @test length(ei.cellvolumes) == length(grid.cells)
    for e in eachindex(grid.cells)
        nodes = grid.cells[e].nodes
        x1 = grid.nodes[nodes[1]].x
        x2 = grid.nodes[nodes[2]].x
        L = norm(x2 - x1)
        A = problem.truss_grid.crosssecs[e].A
        E = problem.materials[e].E
        @test ei.cellvolumes[e] ≈ L * A
        d = (x2 - x1) / L
        Ke_ref = zeros(4, 4)
        c = E * A / L
        for j in 1:2, i in 1:2
            q = c * d[i] * d[j]
            Ke_ref[i, j] += q
            Ke_ref[i + 2, j + 2] += q
            Ke_ref[i, j + 2] -= q
            Ke_ref[i + 2, j] -= q
        end
        @test rawmatrix(ei.Kes[e]) ≈ Ke_ref
    end
    solver.vars .= 1.0
    solver()
    @test all(isfinite, solver.u)
end

@testset "Truss material/cross-section views avoid fresh copies" begin
    nodes = Matrix{Float64}([0.0 1.0; 0.0 0.0])
    elems = Matrix{Int}([1 1; 2 2])
    A = [TrussFEACrossSec(1.0), TrussFEACrossSec(2.0)]
    g = TrussGrid(nodes, elems; crosssecs=A)
    loads = Dict(2 => SVector(0.0, -1.0))
    fixities = Dict(1 => SVector(true, true))
    prob = TrussProblem(
        Dict(1 => SVector(0.0, 0.0), 2 => SVector(1.0, 0.0)),
        Dict(1 => (1, 2), 2 => (1, 2)),
        loads,
        fixities,
        [TrussFEAMaterial(2.0, 0.3), TrussFEAMaterial(3.0, 0.3)],
        A,
    )
    Es = TopOpt.TopOptProblems.getE(prob)
    νs = TopOpt.TopOptProblems.getν(prob)
    As = TopOpt.TrussTopOptProblems.getA(prob)
    @test Es == [2.0, 3.0]
    @test νs == [0.3, 0.3]
    @test As == [1.0, 2.0]
    @test !(Es isa Vector)
    @test !(νs isa Vector)
    @test !(As isa Vector)
end

@testset "Truss assembly validation and show branches" begin
    problem = PointLoadCantileverTruss((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem)
    dh = problem.ch.dh
    cv = solver.elementinfo.cellvalues
    Es = TopOpt.TopOptProblems.getE(problem)
    As = TopOpt.TrussTopOptProblems.getA(problem)
    qt = Tuple{SMatrix{4,4,Float64},SVector{4,Float64}}
    @test_throws ArgumentError TopOpt.TrussTopOptProblems._make_Kes_and_weights(
        dh, qt, Val{3}, Val{4}, Es, As, nothing, cv
    )
    @test_throws DimensionMismatch TopOpt.TrussTopOptProblems._make_Kes_and_weights(
        dh, qt, Val{2}, Val{4}, Es, As, nothing, cv; cellvolumes=zeros(1)
    )
    vols = zeros(getncells(problem))
    Kes, weights = TopOpt.TrussTopOptProblems._make_Kes_and_weights(
        dh, qt, Val{2}, Val{4}, Es, As, nothing, cv; cellvolumes=vols
    )
    @test length(Kes) == getncells(problem)
    @test all(>(0), vols)
    @test length(weights) == getncells(problem)
    # Matrix-type branch (non-SizedMatrix) is hit through dynamic assembly.
    Kot, _ = TopOpt.TrussTopOptProblems._make_Kes_and_weights(
        dh,
        Tuple{Matrix{Float64},Vector{Float64}},
        Val{2},
        Val{4},
        Es,
        As,
        nothing,
        cv;
        cellvolumes=nothing,
    )
    @test first(Kot) isa Symmetric

    # truss_reinit! guards.
    coords = [Ferrite.Vec{2,Float64}((0.0, 0.0)), Ferrite.Vec{2,Float64}((1.0, 0.0))]
    @test_throws DimensionMismatch TopOpt.TrussTopOptProblems.truss_reinit!(
        cv, [Ferrite.Vec{2,Float64}((0.0, 0.0))], 1.0
    )
    @test_throws ArgumentError TopOpt.TrussTopOptProblems.truss_reinit!(
        cv, [Ferrite.Vec{2,Float64}((0.0, 0.0)), Ferrite.Vec{2,Float64}((0.0, 0.0))], 1.0
    )

    # ElementFEAInfo / GlobalFEAInfo show methods.
    for (label, obj) in (
        ("ElementFEAInfo", solver.elementinfo),
        ("global FEA information", solver.globalinfo),
    )
        io = IOBuffer()
        show(io, MIME"text/plain"(), obj)
        @test occursin(label, String(take!(io)))
    end
end
