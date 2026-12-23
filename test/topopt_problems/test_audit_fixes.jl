using TopOpt, Test, LinearAlgebra, Ferrite
using TopOpt.TopOptProblems:
    LGrid,
    TieBeamGrid,
    RectilinearTopology,
    ElementFEAInfo,
    assemble,
    buckling,
    get_node_dofs,
    getcloaddict,
    make_cload,
    getdim,
    floattype
using TopOpt.FEA: default_quad_order, _matrix_free_operator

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

@testset "PseudoDensities IndexStyle and single-allocation similar" begin
    p = PseudoDensities(ones(2, 3))
    @test Base.IndexStyle(typeof(p)) === Base.IndexStyle(Matrix{Float64})
    @test Base.IndexStyle(typeof(PseudoDensities(view(ones(4), 1:2)))) ===
        Base.IndexStyle(typeof(view(ones(4), 1:2)))
    s = similar(typeof(p), Float32, (3, 4))
    @test s isa PseudoDensities{false,false,false,Float32,2}
    @test size(s) == (3, 4)
    @test eltype(s) == Float32
end

@testset "RectilinearTopology preserves Float32 eltype" begin
    p32 = PointLoadCantilever((4, 2), (1.0f0, 1.0f0), 1.0f0, 0.3f0, 1.0f0)
    topo = RectilinearTopology(p32)
    @test eltype(topo) == Float32
    @test size(topo) == (2, 4)
    custom = Float32.(collect(1:getncells(p32)))
    mapped = RectilinearTopology(p32, custom)
    @test eltype(mapped) == Float32
    p64 = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    @test mapped == RectilinearTopology(p64, Float64.(custom))
end

@testset "Default quadrature orders" begin
    @test default_quad_order(PointLoadCantilever((2, 2), (1.0, 1.0))) == 2
    @test default_quad_order(PointLoadCantilever((2, 2, 2), (1.0, 1.0, 1.0))) == 2
    @test default_quad_order(
        PointLoadCantilever((2, 2), (1.0, 1.0); celltype=:Quadratic)
    ) == 3
end

@testset "Element matrix dynamic fallback and BigFloat support" begin
    problem = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    ei = ElementFEAInfo(problem, 2, Val{:Matrix})
    @test ei.Kes[1].data.matrix isa Matrix{Float64}
    gi = assemble(problem, ei, ones(4), PowerPenaltyFun(3.0), 0.001)
    @test all(isfinite, gi.f)

    heat = HeatConductionProblem((2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0)
    eih = ElementFEAInfo(heat, 2, Val{:Matrix})
    @test eih.Kes[1].data.matrix isa Matrix{Float64}

    hb = HeatConductionProblem(
        (2, 2),
        (BigFloat(1), BigFloat(1)),
        BigFloat(1);
        Tleft=BigFloat(0),
        Tright=BigFloat(0),
    )
    eib = ElementFEAInfo(hb, 2, Val{:Static})
    @test eltype(eib.Kes[1].data.matrix) == BigFloat
    @test eltype(eib.cellvolumes) == BigFloat

    pb = PointLoadCantilever(
        (2, 2), (BigFloat(1), BigFloat(1)), BigFloat(1), BigFloat(0.3), BigFloat(1)
    )
    eip = ElementFEAInfo(pb, 2, Val{:Static})
    @test eltype(eip.Kes[1].data.matrix) == BigFloat
end

@testset "Buckling uses cached QR factorization" begin
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    elementinfo = ElementFEAInfo(problem, 2, Val{:Static})
    solver = FEASolver(DirectSolver, problem; qr=true)
    solver.vars .= 1.0
    solver()
    @test solver.globalinfo.qrK !== nothing
    @test solver.globalinfo.cholK === nothing
    vars = ones(getncells(problem))
    K, Kσ = buckling(problem, solver.globalinfo, elementinfo, vars)
    K2, Kσ2 = buckling(problem, solver.globalinfo, elementinfo, vars; u=solver.u)
    @test K === solver.globalinfo.K
    @test K2 === K
    @test Kσ ≈ Kσ2
end

@testset "Grid arithmetic preserves Float32" begin
    grid = LGrid(Float32; upperslab=4, lowerslab=4, length=8, height=8)
    @test eltype(grid.nodes[1].x) == Float32
    @test all(node -> eltype(node.x) == Float32, grid.nodes)
    tb = TieBeamGrid(Float32)
    @test all(node -> eltype(node.x) == Float32, tb.nodes)
end

using SparseArrays, StaticArrays

struct _AuditStiffnessProblem{T,TP} <: TopOpt.TopOptProblems.StiffnessTopOptProblem{2,T}
    base::TP
    cloads::Dict{Int,Vector{T}}
    metadata::Any
end
TopOpt.TopOptProblems.getcloaddict(p::_AuditStiffnessProblem) = p.cloads
TopOpt.TopOptProblems.getmetadata(p::_AuditStiffnessProblem) = p.metadata
TopOpt.TopOptProblems.getdh(p::_AuditStiffnessProblem) = p.base.ch.dh
TopOpt.TopOptProblems.getE(p::_AuditStiffnessProblem) = p.base.E
TopOpt.TopOptProblems.getν(p::_AuditStiffnessProblem) = p.base.ν

@testset "Problem assembly, metadata, and load helper branch coverage" begin
    problem = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    dh = problem.ch.dh
    nel = getncells(dh.grid)
    dim = TopOpt.TopOptProblems.getdim(problem)
    T = Float64
    vars = fill(0.7, nel)
    penalty = PowerPenaltyFun(3.0)
    xmin = 0.001

    @testset "Metadata helper and validation branches" begin
        meta = TopOpt.TopOptProblems.Metadata(dh)
        cd = TopOpt.TopOptProblems.get_cell_dofs_matrix(dh)
        @test cd == meta.cell_dofs
        @test TopOpt.TopOptProblems.get_dof_cells_matrix(dh, cd) isa
            TopOpt.TopOptProblems.RaggedArray
        nc = TopOpt.TopOptProblems.get_node_cells(dh)
        @test length(nc.offsets) == Ferrite.getnnodes(dh.grid) + 1
        nd = TopOpt.TopOptProblems.get_node_dofs(dh)
        @test nd == meta.node_dofs
        nfc = TopOpt.TopOptProblems.get_node_first_cells(dh)
        @test length(nfc) == Ferrite.getnnodes(dh.grid)

        bad_rows = zeros(Int, size(cd, 1) + 1, size(cd, 2))
        @test_throws DimensionMismatch TopOpt.TopOptProblems.get_node_dofs(dh, bad_rows)
        bad_cd = copy(cd)
        bad_cd[1, 1] = 0
        @test_throws BoundsError TopOpt.TopOptProblems.get_dof_cells_matrix(dh, bad_cd)
        bad_cd[1, 1] = Ferrite.ndofs(dh) + 1
        @test_throws BoundsError TopOpt.TopOptProblems.get_dof_cells_matrix(dh, bad_cd)

        # Multi-field metadata still maps every DOF once.
        grid = generate_grid(Quadrilateral, (2, 2))
        dh_mf = DofHandler(grid)
        ip = Lagrange{RefQuadrilateral,1}()
        add!(dh_mf, :u, ip^2)
        add!(dh_mf, :p, ip)
        close!(dh_mf)
        @test size(TopOpt.TopOptProblems.get_node_dofs(dh_mf)) ==
            (3, Ferrite.getnnodes(grid))

        # Invalid flat DOF slot triggers the fail-fast check.
        grid_bad_dof = generate_grid(Quadrilateral, (2, 2))
        dh_bad_dof = DofHandler(grid_bad_dof)
        add!(dh_bad_dof, :u, ip^2)
        close!(dh_bad_dof)
        dh_bad_dof.cell_dofs[1] = 0
        @test_throws BoundsError TopOpt.TopOptProblems.Metadata(dh_bad_dof)

        # Invalid node index in a cell triggers the node-range checks.
        grid_bad_node = generate_grid(Quadrilateral, (2, 2))
        dh_bad_node = DofHandler(grid_bad_node)
        add!(dh_bad_node, :u, ip^2)
        close!(dh_bad_node)
        grid_bad_node.cells[1] = Ferrite.Quadrilateral((0, 2, 5, 4))
        @test_throws BoundsError TopOpt.TopOptProblems.Metadata(dh_bad_node)
        @test_throws BoundsError TopOpt.TopOptProblems.get_node_cells(dh_bad_node)

        # A DofHandler with two SubDofHandlers is rejected.
        grid_two = generate_grid(Quadrilateral, (2, 2))
        dh_two = DofHandler(grid_two)
        sdh1 = SubDofHandler(dh_two, Set(1:2))
        add!(sdh1, :u, ip^2)
        sdh2 = SubDofHandler(dh_two, Set(3:4))
        add!(sdh2, :u, ip^2)
        close!(dh_two)
        @test length(dh_two.subdofhandlers) == 2
        @test_throws ArgumentError TopOpt.TopOptProblems.get_node_dofs(
            dh_two, zeros(Int, 4, 4)
        )

        # RaggedArray conversion from vector-of-vectors.
        ra = TopOpt.TopOptProblems.RaggedArray([[1, 2], Int[], [3]])
        @test ra.offsets == [1, 3, 3, 4]
        @test ra.values == [1, 2, 3]
    end

    @testset "Assembly option, validation, and dense matrix paths" begin
        ei = ElementFEAInfo(problem, 2, Val{:Static})
        ginfo = GlobalFEAInfo(problem)
        assemble!(ginfo, problem, ei)
        @test all(isfinite, ginfo.f)
        @test ginfo.cholK === nothing && ginfo.qrK === nothing

        ginfo_nof = GlobalFEAInfo(problem)
        assemble!(ginfo_nof, problem, ei, vars, penalty, xmin; assemble_f=false)
        @test all(iszero, ginfo_nof.f)
        @test any(!iszero, ginfo_nof.K.data.nzval)

        # Dimension and element-matrix validation branches.
        @test_throws DimensionMismatch assemble!(
            GlobalFEAInfo(problem), problem, ei, fill(0.5, nel + 1), penalty, xmin
        )
        mkmeta =
            cd -> TopOpt.TopOptProblems.Metadata(
                cd, ei.metadata.dof_cells, ei.metadata.node_cells, ei.metadata.node_dofs
            )
        make_ei =
            (Kes, fes, metadata) -> TopOpt.TopOptProblems.ElementFEAInfo{dim,T}(
                Kes,
                fes,
                ei.fixedload,
                ei.cellvolumes,
                ei.cellvalues,
                ei.facevalues,
                metadata,
                ei.cells,
            )
        bad_cd = vcat(ei.metadata.cell_dofs, ones(Int, 1, nel))
        ei_badcd = make_ei(ei.Kes, ei.fes, mkmeta(bad_cd))
        @test_throws DimensionMismatch assemble!(
            GlobalFEAInfo(problem), problem, ei_badcd, vars, penalty, xmin
        )
        Kes_bad = AbstractMatrix{T}[ei.Kes[i] for i in 1:nel]
        Kes_bad[2] = Symmetric(
            TopOpt.TopOptProblems.ElementMatrix(zeros(T, 4, 4), trues(4))
        )
        ei_badke = make_ei(Kes_bad, ei.fes, ei.metadata)
        @test_throws DimensionMismatch assemble!(
            GlobalFEAInfo(problem), problem, ei_badke, vars, penalty, xmin
        )

        # Inhomogeneous BCs: apply_inhomogeneous controls the lift in both
        # assemble! and the assemble convenience constructor.
        heat = HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
        )
        eih = ElementFEAInfo(heat, 2, Val{:Static})
        hvars = fill(0.8, getncells(heat.ch.dh.grid))
        hpen = PowerPenaltyFun(3.0)
        gi_true = GlobalFEAInfo(heat)
        assemble!(gi_true, heat, eih, hvars, hpen, xmin; apply_inhomogeneous=true)
        gi_false = GlobalFEAInfo(heat)
        assemble!(gi_false, heat, eih, hvars, hpen, xmin; apply_inhomogeneous=false)
        pd = heat.ch.prescribed_dofs
        @test all(iszero, gi_false.f[pd])
        @test gi_true.f[pd] != gi_false.f[pd]
        gi_conv = assemble(heat, eih, hvars, hpen, xmin; apply_inhomogeneous=false)
        @test gi_conv.f ≈ gi_false.f
        gi_conv_true = assemble(heat, eih, hvars, hpen, xmin)
        @test gi_conv_true.f ≈ gi_true.f
    end

    @testset "assemble_f! and update_f! paths" begin
        ei = ElementFEAInfo(problem, 2, Val{:Static})
        n = length(ei.fixedload)
        cd = ei.metadata.cell_dofs
        dof_cells = ei.metadata.dof_cells
        nlocal = size(cd, 1)
        fes_nonzero = [fill(T(0.5), nlocal) for _ in 1:nel]
        make_ei =
            (Kes, fes, metadata) -> TopOpt.TopOptProblems.ElementFEAInfo{dim,T}(
                Kes,
                fes,
                ei.fixedload,
                ei.cellvolumes,
                ei.cellvalues,
                ei.facevalues,
                metadata,
                ei.cells,
            )
        ei_load = make_ei(ei.Kes, fes_nonzero, ei.metadata)
        f = zeros(n)
        TopOpt.TopOptProblems.assemble_f!(f, problem, ei_load, vars, penalty, xmin)
        @test f != ei.fixedload
        @test all(isfinite, f)
        # Check one scattered DOF against the manual penalized sum.
        dof1 = cd[1, 1]
        expected = ei.fixedload[dof1]
        for ci in 1:nel, li in 1:nlocal
            cd[li, ci] == dof1 || continue
            expected += TopOpt.Utilities.get_ρ(vars[ci], penalty, xmin) * 0.5
        end
        @test f[dof1] ≈ expected

        # Heat problems do not penalize element loads.
        heat = HeatConductionProblem((2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0)
        eih = ElementFEAInfo(heat, 2, Val{:Static})
        nelh = getncells(heat.ch.dh.grid)
        fes_h = [fill(T(0.25), size(eih.metadata.cell_dofs, 1)) for _ in 1:nelh]
        eiload_h = TopOpt.TopOptProblems.ElementFEAInfo{dim,T}(
            eih.Kes,
            fes_h,
            eih.fixedload,
            eih.cellvolumes,
            eih.cellvalues,
            eih.facevalues,
            eih.metadata,
            eih.cells,
        )
        fh = zeros(length(eih.fixedload))
        TopOpt.TopOptProblems.assemble_f!(
            fh, heat, eiload_h, fill(0.5, nelh), penalty, xmin
        )
        dof_h = eih.metadata.cell_dofs[1, 1]
        @test fh[dof_h] ≈ 0.25

        @test_throws DimensionMismatch TopOpt.TopOptProblems.assemble_f!(
            zeros(n + 1), problem, ei, vars, penalty, xmin
        )
        @test_throws DimensionMismatch TopOpt.TopOptProblems.assemble_f!(
            zeros(n), problem, ei, fill(0.5, nel + 1), penalty, xmin
        )

        # update_f! argument guards.
        @test_throws DimensionMismatch TopOpt.TopOptProblems.update_f!(
            zeros(n + 1),
            fes_nonzero,
            ei.fixedload,
            dof_cells,
            vars,
            penalty,
            xmin;
            cell_dofs=cd,
        )
        @test_throws DimensionMismatch TopOpt.TopOptProblems.update_f!(
            zeros(n),
            fes_nonzero,
            ei.fixedload,
            dof_cells,
            fill(0.5, nel + 1),
            penalty,
            xmin;
            cell_dofs=cd,
        )
        @test_throws DimensionMismatch TopOpt.TopOptProblems.update_f!(
            zeros(n),
            fes_nonzero,
            ei.fixedload,
            dof_cells,
            vars,
            penalty,
            xmin;
            cell_dofs=cd[:, 1:(end - 1)],
        )

        # Zero element loads return immediately after copying fixedload.
        zero_fes = [zeros(T, nlocal) for _ in 1:nel]
        f_zero = zeros(n)
        TopOpt.TopOptProblems.update_f!(
            f_zero, zero_fes, ei.fixedload, dof_cells, vars, penalty, xmin; cell_dofs=cd
        )
        @test f_zero == ei.fixedload

        # penalize=false scatters raw element loads.
        f_false = zeros(n)
        TopOpt.TopOptProblems.update_f!(
            f_false,
            fes_nonzero,
            ei.fixedload,
            dof_cells,
            vars,
            penalty,
            xmin;
            penalize=false,
            cell_dofs=cd,
        )
        @test f_false[dof1] ≈ ei.fixedload[dof1] + 0.5

        # Legacy dof_cells path: empty, zero, nonzero, and validation errors.
        f_empty = zeros(n)
        @test TopOpt.TopOptProblems.update_f!(f_empty, dof_cells, Vector{Vector{T}}()) ===
            nothing
        @test all(iszero, f_empty)
        f_zero2 = zeros(n)
        @test TopOpt.TopOptProblems.update_f!(f_zero2, dof_cells, zero_fes) === nothing
        @test all(iszero, f_zero2)
        dloads = [zeros(T, nlocal) for _ in 1:nel]
        dloads[1][1] = 2.5
        f_nz = zeros(n)
        TopOpt.TopOptProblems.update_f!(f_nz, dof_cells, dloads)
        @test f_nz[cd[1, 1]] == 2.5
        @test count(!iszero, f_nz) == 1

        short_offsets = copy(dof_cells.offsets[1:(end - 1)])
        @test_throws DimensionMismatch TopOpt.TopOptProblems.update_f!(
            zeros(n),
            TopOpt.TopOptProblems.RaggedArray(short_offsets, dof_cells.values),
            dloads,
        )
        bad_first = copy(dof_cells.offsets)
        bad_first[1] = 0
        @test_throws ArgumentError TopOpt.TopOptProblems.update_f!(
            zeros(n), TopOpt.TopOptProblems.RaggedArray(bad_first, dof_cells.values), dloads
        )
        bad_last = copy(dof_cells.offsets)
        bad_last[end] += 1
        @test_throws DimensionMismatch TopOpt.TopOptProblems.update_f!(
            zeros(n), TopOpt.TopOptProblems.RaggedArray(bad_last, dof_cells.values), dloads
        )
    end

    @testset "Matrix/vector helpers and heat/structural cloads" begin
        # Quadrature order and element density helpers.
        @test TopOpt.TopOptProblems._default_quad_order(problem) == 2
        qprob = PointLoadCantilever((2, 2), (1.0, 1.0); celltype=:Quadratic)
        @test TopOpt.TopOptProblems._default_quad_order(qprob) == 3
        @test TopOpt.TopOptProblems._element_density(0.5, penalty, xmin) ≈ (
            if TopOpt.PENALTY_BEFORE_INTERPOLATION
                TopOpt.Utilities.density(penalty(0.5), xmin)
            else
                penalty(TopOpt.Utilities.density(0.5, xmin))
            end
        )

        @test TopOpt.TopOptProblems._allocate_weights(SVector{2,T}, T, 2, 2) ==
            [zero(SVector{2,T}), zero(SVector{2,T})]
        @test TopOpt.TopOptProblems._allocate_weights(Vector{T}, T, 2, 2) ==
            [zeros(T, 2), zeros(T, 2)]
        @test isempty(TopOpt.TopOptProblems._zero_element_vectors(SVector{2,T}[]))
        @test TopOpt.TopOptProblems._zero_element_vectors([SVector{2,T}(1, 2)]) ==
            [zero(SVector{2,T})]
        dyn_loads = [ones(T, 2)]
        @test all(iszero, only(TopOpt.TopOptProblems._zero_element_vectors(dyn_loads)))
        sv_loads = [zero(SVector{2,T})]
        TopOpt.TopOptProblems._store_load_vector!(sv_loads, 1, [3.0, 4.0])
        @test sv_loads[1] == SVector{2,T}(3.0, 4.0)
        dyn_loads2 = [zeros(T, 2)]
        TopOpt.TopOptProblems._store_load_vector!(dyn_loads2, 1, [3.0, 4.0])
        @test dyn_loads2[1] == [3.0, 4.0]
        buf = zeros(T, 2)
        @test TopOpt.TopOptProblems._read_load_vector!(buf, dyn_loads2[1]) === buf
        @test buf == [3.0, 4.0]

        # make_Kes_and_fes overloads.
        vol = zeros(T, nel)
        Kes1, w1, d1, cv1, fv1 = TopOpt.TopOptProblems.make_Kes_and_fes(
            problem; cellvolumes=vol
        )
        @test length(Kes1) == nel && all(>(0), vol)
        @test eltype(w1) <: SVector
        @test all(iszero, d1)
        Kes2, w2, d2, _, _ = TopOpt.TopOptProblems.make_Kes_and_fes(problem, Val{:Matrix})
        @test w2 isa Vector{Vector{T}}
        Kes3, _, _, _, _ = TopOpt.TopOptProblems.make_Kes_and_fes(problem, 2)
        @test length(Kes3) == nel

        # Heat distributed loads: empty, zero flux skipped, nonzero flux added.
        heat_empty = HeatConductionProblem((2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0)
        _, _, dh_empty, _, _ = TopOpt.TopOptProblems.make_Kes_and_fes(heat_empty)
        @test all(isempty, dh_empty) || all(all(iszero, fe) for fe in dh_empty)
        heat_zero = HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 0.0)
        )
        _, _, dh_zero, _, _ = TopOpt.TopOptProblems.make_Kes_and_fes(heat_zero)
        @test all(all(iszero, fe) for fe in dh_zero)
        heat_flux = HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 2.0)
        )
        _, _, dh_flux, _, _ = TopOpt.TopOptProblems.make_Kes_and_fes(heat_flux)
        @test any(fe -> any(!iszero, fe), dh_flux)
        hv = zeros(T, getncells(heat_flux.ch.dh.grid))
        hv2 = zeros(T, getncells(heat_flux.ch.dh.grid))
        TopOpt.TopOptProblems.make_Kes_and_fes(heat_flux; cellvolumes=hv)
        TopOpt.TopOptProblems.make_Kes_and_fes(heat_flux, Val{:Matrix}; cellvolumes=hv2)
        @test all(>(0), hv) && all(>(0), hv2)
        TopOpt.TopOptProblems.make_Kes_and_fes(heat_flux, 2)

        # Heat point sources: empty, zero skipped, nonzero added, and guards.
        @test isempty(first(TopOpt.TopOptProblems._cload_entries(heat_empty)))
        mc_empty = make_cload(heat_empty)
        @test all(iszero, mc_empty)
        heat_cl = HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, cload=Dict(1 => 1.5, 2 => 0.0)
        )
        inds, vals = TopOpt.TopOptProblems._cload_entries(heat_cl)
        @test length(inds) == 1 && vals == [1.5]
        @test sum(make_cload(heat_cl)) ≈ 1.5
        heat_badnode = HeatConductionProblem((2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0)
        heat_badnode.cloaddict[9999] = 1.0
        @test_throws ArgumentError TopOpt.TopOptProblems._cload_entries(heat_badnode)
        bad_meta = TopOpt.TopOptProblems.Metadata(
            heat_cl.metadata.cell_dofs,
            heat_cl.metadata.dof_cells,
            heat_cl.metadata.node_cells,
            zeros(Int, size(heat_cl.metadata.node_dofs)),
        )
        heat_zerodof = TopOpt.TopOptProblems.HeatConductionProblem(
            heat_cl.rect_grid,
            heat_cl.k,
            heat_cl.ch,
            heat_cl.heatfluxdict,
            heat_cl.cloaddict,
            heat_cl.convectiondict,
            bad_meta,
        )
        @test_throws ArgumentError TopOpt.TopOptProblems._cload_entries(heat_zerodof)

        # Structural cload entry guards use a lightweight problem wrapper.
        base = problem
        node = 1
        good_dict = Dict{Int,Vector{T}}(node => [0.0, -2.0, 0.0][1:2])
        wrapper = _AuditStiffnessProblem{T,typeof(base)}(base, good_dict, base.metadata)
        inds_s, vals_s = TopOpt.TopOptProblems._cload_entries(wrapper)
        @test length(inds_s) == 1 && vals_s == [-2.0]
        zeros_wrapper = _AuditStiffnessProblem{T,typeof(base)}(
            base, Dict{Int,Vector{T}}(node => [0.0, 0.0]), base.metadata
        )
        @test isempty(first(TopOpt.TopOptProblems._cload_entries(zeros_wrapper)))
        badnode_wrapper = _AuditStiffnessProblem{T,typeof(base)}(
            base, Dict{Int,Vector{T}}(0 => [1.0, 2.0]), base.metadata
        )
        @test_throws ArgumentError TopOpt.TopOptProblems._cload_entries(badnode_wrapper)
        badlen_wrapper = _AuditStiffnessProblem{T,typeof(base)}(
            base, Dict{Int,Vector{T}}(node => [1.0]), base.metadata
        )
        @test_throws DimensionMismatch TopOpt.TopOptProblems._cload_entries(badlen_wrapper)
        badrows_meta = TopOpt.TopOptProblems.Metadata(
            base.metadata.cell_dofs,
            base.metadata.dof_cells,
            base.metadata.node_cells,
            base.metadata.node_dofs[1:1, :],
        )
        badrows_wrapper = _AuditStiffnessProblem{T,typeof(base)}(
            base, good_dict, badrows_meta
        )
        @test_throws ArgumentError TopOpt.TopOptProblems._cload_entries(badrows_wrapper)
        zerodof_meta = TopOpt.TopOptProblems.Metadata(
            base.metadata.cell_dofs,
            base.metadata.dof_cells,
            base.metadata.node_cells,
            vcat(
                zeros(Int, dim, size(base.metadata.node_dofs, 2)),
                base.metadata.node_dofs[dim:dim, :],
            ),
        )
        # Force the requested node's DOF to zero.
        nd = copy(base.metadata.node_dofs)
        nd[2, node] = 0
        zerodof_meta = TopOpt.TopOptProblems.Metadata(
            base.metadata.cell_dofs, base.metadata.dof_cells, base.metadata.node_cells, nd
        )
        zerodof_wrapper = _AuditStiffnessProblem{T,typeof(base)}(
            base, good_dict, zerodof_meta
        )
        @test_throws ArgumentError TopOpt.TopOptProblems._cload_entries(zerodof_wrapper)

        # _add_cload! validates length and DOF bounds and accumulates values.
        f = zeros(T, Ferrite.ndofs(dh))
        @test TopOpt.TopOptProblems._add_cload!(f, wrapper) === f
        @test f[inds_s[1]] == -2.0
        @test_throws DimensionMismatch TopOpt.TopOptProblems._add_cload!(
            zeros(T, 1), wrapper
        )
        outofrange_nd = copy(base.metadata.node_dofs)
        outofrange_nd[2, node] = length(f) + 5
        oob_meta = TopOpt.TopOptProblems.Metadata(
            base.metadata.cell_dofs,
            base.metadata.dof_cells,
            base.metadata.node_cells,
            outofrange_nd,
        )
        oob_wrapper = _AuditStiffnessProblem{T,typeof(base)}(base, good_dict, oob_meta)
        @test_throws BoundsError TopOpt.TopOptProblems._add_cload!(
            zeros(T, length(f)), oob_wrapper
        )
    end

    @testset "ElementMatrix conversion and masking branches" begin
        using StaticArrays: SMatrix, SVector
        Kstat = [SMatrix{2,2,T}(4.0, -1.0, -1.0, 4.0)]
        Ksym = [Symmetric(SMatrix{2,2,T}(4.0, -1.0, -1.0, 4.0))]
        Kdyn = [Matrix{T}([4.0 -1.0; -1.0 4.0])]
        Kdynsym = [Symmetric(Matrix{T}([4.0 -1.0; -1.0 4.0]))]
        dcs = Dict{Int,Vector{Tuple{Int,Int}}}(1 => [(1, 1)])
        em_s = Base.convert(
            Vector{<:TopOpt.TopOptProblems.ElementMatrix}, Kstat; bc_dofs=[1], dof_cells=dcs
        )
        @test em_s[1].mask == SVector{2,Bool}(false, true)
        @test em_s[1][1, 1] == 4.0
        @test TopOpt.TopOptProblems.bcmatrix(em_s[1])[1, 1] == 0.0
        em_sm = Base.convert(
            Vector{<:TopOpt.TopOptProblems.ElementMatrix}, Ksym; bc_dofs=[1], dof_cells=dcs
        )
        @test em_sm[1].data.mask == SVector{2,Bool}(false, true)
        em_d = Base.convert(
            Vector{<:TopOpt.TopOptProblems.ElementMatrix}, Kdyn; bc_dofs=[1], dof_cells=dcs
        )
        @test em_d[1] isa TopOpt.TopOptProblems.ElementMatrix{T,Matrix{T},BitVector}
        @test em_d[1].mask == BitVector([false, true])
        @test TopOpt.TopOptProblems.bcmatrix(em_d[1])[1, 1] == 0.0
        @test TopOpt.TopOptProblems.rawmatrix(em_d[1]) == Kdyn[1]
        em_ds = Base.convert(
            Vector{<:TopOpt.TopOptProblems.ElementMatrix},
            Kdynsym;
            bc_dofs=[1],
            dof_cells=dcs,
        )
        @test em_ds[1] isa Symmetric{T,<:TopOpt.TopOptProblems.ElementMatrix}
        @test TopOpt.TopOptProblems.bcmatrix(em_ds[1])[1, 1] == 0.0
        @test size(em_d[1], 1) == 2
        @test em_d[1][1, 1] == 4.0
        @test em_d[1][CartesianIndex(1, 2)] == -1.0

        @test isempty(
            Base.convert(
                Vector{<:TopOpt.TopOptProblems.ElementMatrix},
                Matrix{T}[];
                bc_dofs=Int[],
                dof_cells=Dict{Int,Vector{Tuple{Int,Int}}}(),
            ),
        )
        @test isempty(
            Base.convert(
                Vector{<:TopOpt.TopOptProblems.ElementMatrix},
                Symmetric{T,Matrix{T}}[];
                bc_dofs=Int[],
                dof_cells=Dict{Int,Vector{Tuple{Int,Int}}}(),
            ),
        )
        bad_square = [zeros(T, 2, 3)]
        @test_throws DimensionMismatch Base.convert(
            Vector{<:TopOpt.TopOptProblems.ElementMatrix},
            bad_square;
            bc_dofs=Int[],
            dof_cells=Dict{Int,Vector{Tuple{Int,Int}}}(),
        )
        bad_dof_cells = Dict{Int,Vector{Tuple{Int,Int}}}(1 => [(2, 1)])
        @test_throws BoundsError TopOpt.TopOptProblems._element_mask_matrix(
            2, 1, [1], bad_dof_cells
        )
        bad_local = Dict{Int,Vector{Tuple{Int,Int}}}(1 => [(1, 3)])
        @test_throws BoundsError TopOpt.TopOptProblems._element_mask_matrix(
            2, 1, [1], bad_local
        )
    end

    @testset "Buckling and geometric stiffness branches" begin
        ei = ElementFEAInfo(problem, 2, Val{:Static})
        ginfo = GlobalFEAInfo(problem)
        assemble!(ginfo, problem, ei, vars, penalty, xmin)
        u = ginfo.K \ ginfo.f
        Kσs = TopOpt.TopOptProblems.get_Kσs(problem, u, ei.cellvalues, vars, penalty, xmin)
        # Preallocated buffer path and validation errors.
        bufK = [zeros(T, size(Kσs[1])) for _ in 1:nel]
        Kσs_buf = TopOpt.TopOptProblems.get_Kσs(
            problem, u, ei.cellvalues, vars, penalty, xmin; Kσs=bufK
        )
        @test Kσs_buf === bufK
        @test all(Kσs_buf[i] ≈ Kσs[i] for i in 1:nel)
        @test_throws DimensionMismatch TopOpt.TopOptProblems.get_Kσs(
            problem, u, ei.cellvalues, fill(0.5, nel + 1), penalty, xmin
        )
        @test_throws DimensionMismatch TopOpt.TopOptProblems.get_Kσs(
            problem,
            u,
            ei.cellvalues,
            vars,
            penalty,
            xmin;
            Kσs=[zeros(T, size(Kσs[1])) for _ in 1:(nel - 1)],
        )
        wrong_buf = [zeros(T, size(Kσs[1])) for _ in 1:nel]
        wrong_buf[1] = zeros(T, 2, 2)
        @test_throws DimensionMismatch TopOpt.TopOptProblems.get_Kσs(
            problem, u, ei.cellvalues, vars, penalty, xmin; Kσs=wrong_buf
        )
        @test_throws BoundsError TopOpt.TopOptProblems.get_Kσs(
            problem, zeros(T, 1), ei.cellvalues, vars, penalty, xmin
        )

        # Single element geometric stiffness guards.
        test_e = TopOpt.TopOptProblems.element_kσ(
            problem, ei.cellvalues, view(u, ei.metadata.cell_dofs[:, 1])
        )
        @test size(test_e) == (8, 8)
        @test_throws DimensionMismatch TopOpt.TopOptProblems.element_kσ(
            problem, ei.cellvalues, zeros(T, 1)
        )
        ws = TopOpt.TopOptProblems._ElementKσWorkspace(T, 2, 4)
        @test_throws DimensionMismatch TopOpt.TopOptProblems._element_kσ!(
            zeros(T, 2, 2), ei.cellvalues, zeros(T, 8), 1.0, 1.0, ws
        )

        # Buckling uses cached Cholesky factorization and then falls back to K\f.
        solver = FEASolver(DirectSolver, problem; xmin=xmin, penalty=penalty)
        solver.vars .= vars
        solver()
        @test solver.globalinfo.cholK !== nothing
        K_chol, Kσ_chol = buckling(problem, solver.globalinfo, ei, vars, penalty, xmin)
        @test K_chol === solver.globalinfo.K
        @test all(isfinite, Kσ_chol)
        @test Kσ_chol isa AbstractMatrix
        ginfo_plain = GlobalFEAInfo(problem)
        assemble!(ginfo_plain, problem, ei, vars, penalty, xmin)
        K_plain, Kσ_plain = buckling(problem, ginfo_plain, ei, vars, penalty, xmin)
        @test Kσ_plain ≈ Kσ_chol atol = 1e-10 rtol = 1e-10
        # Prescribed diagonal entries are zeroed after applying BCs.
        for d in problem.ch.prescribed_dofs
            @test Kσ_chol[d, d] == 0.0
        end
    end
end

@testset "get_node_dofs rejects multiple SubDofHandlers early" begin
    grid = generate_grid(Quadrilateral, (2, 2))
    dh = DofHandler(grid)
    ip = Lagrange{RefQuadrilateral,1}()
    sdh1 = SubDofHandler(dh, Set(1:2))
    add!(sdh1, :u, ip^2)
    sdh2 = SubDofHandler(dh, Set(3:4))
    add!(sdh2, :u, ip^2)
    close!(dh)
    @test_throws ArgumentError get_node_dofs(dh)
end
