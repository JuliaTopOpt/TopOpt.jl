using TopOpt,
    Test,
    LinearAlgebra,
    Random,
    SparseArrays,
    Statistics,
    Zygote,
    FiniteDifferences,
    ChainRulesCore,
    Ferrite
using TopOpt: PseudoDensities, PowerPenaltyFun, VolumeFun
using TopOpt.Functions:
    ExactSVDMean,
    ExactSVDDiagonal,
    TraceEstimationMean,
    TraceEstimationSVDMean,
    DiagonalEstimation,
    hutch_rand!,
    hadamard!,
    hadamard2!,
    hadamard3!,
    StressTensorFun,
    ElementStressTensorFun,
    DisplacementResult,
    _element_stress_tensor,
    ElementStressTensorKernelFun,
    FixedElementProjectorFun,
    get_free_variables,
    tounit,
    MultiMaterialVariablesFun,
    MaterialInterpolationFun,
    element_densities,
    compute_volume
using TopOpt.TopOptProblems: InpStiffness
using Ferrite:
    ndofs_per_cell,
    getnbasefunctions,
    getnquadpoints,
    getdetJdV,
    shape_gradient,
    celldofs!,
    getcells,
    getncells

const FDM_AUDIT = FiniteDifferences
Random.seed!(2026)

struct AuditDummySolver <: TopOpt.FEA.AbstractFEASolver end

@testset "Master audit - stress tensor per-cell geometry" begin
    inp_text = """
*Heading
** graded 2x2 quad mesh
*Node, NSET=Nall
1, 0.0, 0.0
2, 1.0, 0.0
3, 3.0, 0.0
4, 0.0, 1.0
5, 1.0, 1.0
6, 3.0, 1.0
7, 0.0, 3.0
8, 1.0, 3.0
9, 3.0, 3.0
*Element, TYPE=CPS4, ELSET=Eall
1, 1, 2, 5, 4
2, 2, 3, 6, 5
3, 4, 5, 8, 7
4, 5, 6, 9, 8
*MATERIAL, NAME=Steel
*ELASTIC
1000.0, 0.3
*NSET, NSET=fixed_support
1, 4, 7
*NSET, NSET=loaded_node
9
*BOUNDARY
fixed_support, 1
fixed_support, 2
*CLOAD
9, 2, -1.0
*End Step
"""
    mktempdir() do dir
        path = joinpath(dir, "graded.inp")
        write(path, inp_text)
        problem = InpStiffness(path)
        @test TopOpt.TopOptProblems.getE(problem) == 1000.0
        @test TopOpt.TopOptProblems.getν(problem) == 0.3

        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        x = fill(0.7, getncells(problem))
        u = DisplacementFun(solver)(PseudoDensities(x))
        st = StressTensorFun(solver)
        σs = st(u)
        @test length(σs) == getncells(problem)

        dh = problem.ch.dh
        E = TopOpt.TopOptProblems.getE(problem)
        ν = TopOpt.TopOptProblems.getν(problem)
        λ = E * ν / ((1 + ν) * (1 - 2 * ν))
        two_mu = E / (1 + ν)
        ref_cv = deepcopy(solver.elementinfo.cellvalues)
        ref_cc = Ferrite.CellCache(dh)
        global_dofs = zeros(Int, ndofs_per_cell(dh))
        ref_stress = map(1:getncells(problem)) do cellidx
            Ferrite.reinit!(ref_cc, cellidx)
            reinit!(ref_cv, ref_cc)
            celldofs!(global_dofs, dh, cellidx)
            ue = u.u[global_dofs]
            dim = 2
            nbase = getnbasefunctions(ref_cv)
            nquad = getnquadpoints(ref_cv)
            V = sum(getdetJdV(ref_cv, q) for q in 1:nquad)
            acc = zeros(3, 3)
            for q in 1:nquad
                dΩ = getdetJdV(ref_cv, q)
                for a in 1:nbase
                    ∇ϕ = Vector(shape_gradient(ref_cv, q, a))
                    ua = ue[dim * (a - 1) .+ (1:dim)]
                    ϵ = (ua .* ∇ϕ' .+ ∇ϕ .* ua') ./ 2
                    tr = ϵ[1, 1] + ϵ[2, 2]
                    σ = zeros(3, 3)
                    σ[1, 1] = λ * tr + two_mu * ϵ[1, 1]
                    σ[2, 2] = λ * tr + two_mu * ϵ[2, 2]
                    σ[3, 3] = λ * tr
                    σ[1, 2] = σ[2, 1] = two_mu * ϵ[1, 2]
                    acc .+= σ .* dΩ
                end
            end
            return acc ./ V
        end
        for i in eachindex(σs)
            @test σs[i] ≈ ref_stress[i] rtol = 1e-8 atol = 1e-10
        end
        # If every cell reused the last cell's geometry these would coincide.
        @test any(i -> !(σs[i] ≈ σs[end]), 1:(length(σs) - 1))

        est = st[2]
        @test est.cellidx == 2
        @test est.cell == getcells(dh.grid, 2)
        Ferrite.reinit!(est, 4)
        @test est.cellidx == 4
        @test est.cell == getcells(dh.grid, 4)
        @test est(u) ≈ ref_stress[4] rtol = 1e-8 atol = 1e-10
    end

    @test_throws ArgumentError TopOpt.Functions.von_mises(ones(3, 4))
end

@testset "Master audit - AbstractZero cotangents" begin
    p = PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, p; xmin=0.01, penalty=PowerPenaltyFun(3.0))
    x = PseudoDensities(fill(0.6, length(solver.vars)))
    for f in (ComplianceFun(solver), VolumeFun(solver))
        _, pb = ChainRulesCore.rrule(f, x)
        cots = pb(ChainRulesCore.ZeroTangent())
        @test cots[1] isa ChainRulesCore.AbstractZero
        @test cots[2] isa ChainRulesCore.AbstractZero
    end
    dp = DisplacementFun(solver)
    _, pb = ChainRulesCore.rrule(dp, x)
    @test pb(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
    st = StressTensorFun(solver)
    est = st[1]
    kernel = ElementStressTensorKernelFun(
        TopOpt.TopOptProblems.getE(p), TopOpt.TopOptProblems.getν(p), 1, 1, st.cellvalues, 2
    )
    ue = DisplacementResult(copy(solver.u[1:2]))
    _, pbk = ChainRulesCore.rrule(kernel, ue)
    @test pbk(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
    solver.vars .= 0.8
    solver()
    u_full = DisplacementResult(copy(solver.u))
    ue_local = DisplacementResult(u_full.u[p.metadata.cell_dofs[:, est.cellidx]])
    _, pbe = ChainRulesCore.rrule(_element_stress_tensor, est, ue_local)
    @test pbe(ChainRulesCore.ZeroTangent())[3] isa ChainRulesCore.AbstractZero
end

@testset "Master audit - estimators, probes, SVD tolerance" begin
    # hutch_rand! works on SubArray/AbstractArray probes.
    V = zeros(5, 3)
    sub = @view V[:, 2]
    hutch_rand!(sub)
    @test all(abs.(sub) .== 1)
    @test all(iszero, V[:, 1])

    # Hadamard requires a square power-of-two probe matrix.
    for n in (3, 5, 6)
        F_bad = sprandn(8, n, 0.8)
        @test_throws ArgumentError TraceEstimationMean(F_bad, n, true, hadamard!)
        @test_throws ArgumentError TraceEstimationMean(F_bad, n, true, hadamard2!)
        @test_throws ArgumentError TraceEstimationMean(F_bad, n, true, hadamard3!)
        @test_throws ArgumentError DiagonalEstimation(F_bad, n, 4, true, hadamard!)
        @test_throws ArgumentError TraceEstimationSVDMean(F_bad, n, true, hadamard!)
    end

    # SVD threshold is relative (scale invariant) and supports dense matrices.
    F = sprandn(10, 4, 0.9)
    r_default = size(ExactSVDMean(F).US, 2)
    r_scaled = size(ExactSVDMean(1e-12 .* F).US, 2)
    @test r_scaled == r_default
    @test size(ExactSVDMean(Matrix(F)).US, 2) == r_default
    F_small = sparse([1.0 0.0; 0.0 1e-8])
    @test size(ExactSVDMean(F_small).US, 2) == 2
    @test size(ExactSVDMean(F_small; rtol=1e-6).US, 2) == 1
    @test size(ExactSVDDiagonal(F_small, 4; rtol=1e-6).V, 2) == 1
    @test_throws ArgumentError ExactSVDMean(spzeros(4, 3))
    @test_throws ArgumentError ExactSVDDiagonal(spzeros(4, 3), 4)

    # V validation and copying for MeanComplianceFun / BlockComplianceFun.
    base = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    dofs = vec(TopOpt.TopOptProblems.get_surface_dofs(base))
    F_load = spzeros(ndofs(base.ch.dh), 2)
    F_load[dofs[1], 1] = 1.0
    F_load[dofs[2], 2] = 1.0
    ml = MultiLoad(base, F_load)
    solver = FEASolver(DirectSolver, ml; xmin=0.01, penalty=PowerPenaltyFun(2.0))
    @test_throws DimensionMismatch MeanComplianceFun(
        ml, solver; method=:trace, V=ones(3, 2)
    )
    @test_throws DimensionMismatch MeanComplianceFun(
        ml, solver; method=:svd_trace, V=ones(3, 2)
    )
    @test_throws ArgumentError MeanComplianceFun(ml, solver; method=:trace, nv=0)
    @test_throws ArgumentError BlockComplianceFun(ml, solver; method=:approx, nv=0)
    @test_throws ArgumentError MeanComplianceFun(
        ml, solver; method=:trace, V=ones(2, 2), nv=0
    )

    V_probe = ones(2, 2)
    mc = MeanComplianceFun(ml, solver; method=:trace, V=V_probe, sample_once=true)
    V_probe .= -7.0
    @test all(mc.method.V .== 1.0)
    V_probe2 = ones(2, 2)
    bc = BlockComplianceFun(ml, solver; method=:approx, V=V_probe2, sample_once=true)
    V_probe2 .= -7.0
    @test all(bc.method.V .== 1.0)
end

@testset "Master audit - loads, interpolation, volume, fixed projector" begin
    # Nonzero penalized body-force loads enter compliance/DisplacementFun gradients.
    p = PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, p; xmin=0.01, penalty=PowerPenaltyFun(3.0))
    fes = solver.elementinfo.fes
    for i in eachindex(fes)
        vals = zeros(length(fes[i]))
        vals[2:2:end] .= -0.7
        fes[i] = typeof(fes[i])(vals)
    end
    comp = ComplianceFun(solver)
    dp = DisplacementFun(solver)
    x = clamp.(rand(length(solver.vars)), 0.2, 0.9)
    fcomp = z -> comp(PseudoDensities(z))
    @test Zygote.gradient(fcomp, x)[1] ≈
        FDM_AUDIT.grad(FDM_AUDIT.central_fdm(5, 1), fcomp, x)[1] rtol = 1e-4 atol = 1e-6
    v = rand(length(solver.u))
    fdisp = z -> dot(dp(PseudoDensities(z)), v)
    @test Zygote.gradient(fdisp, x)[1] ≈
        FDM_AUDIT.grad(FDM_AUDIT.central_fdm(5, 1), fdisp, x)[1] rtol = 1e-4 atol = 1e-6

    # tounit stick-breaking transform and edge shapes.
    @test_throws ArgumentError MultiMaterialVariablesFun(zeros(2), 1)
    @test tounit(Float64[]) == [1.0]
    @test tounit(zeros(1)) ≈ [0.5, 0.5]
    @test tounit(zeros(3)) ≈ fill(0.25, 4)
    @test size(tounit(zeros(0, 2))) == (0, 3)
    M1 = tounit(reshape([0.2, 0.3], 1, 2))
    @test size(M1) == (1, 3)
    @test sum(M1) ≈ 1.0
    mv = MultiMaterialVariablesFun(fill(0.1, 6), 3)
    @test sum(mv) == sum(mv.x)
    @test sum(mv; dims=2) == sum(mv.x; dims=2)
    interp = MaterialInterpolationFun([1.0, 2.0, 4.0], PowerPenaltyFun(1.0))
    @test interp(MultiMaterialVariablesFun(zeros(4), 3)).x ≈ fill(7 / 3, 2)
    frac = PseudoDensities([0.2 0.8; 0.5 0.5])
    @test element_densities(frac, [0.0, 1.0]) ≈ [0.8, 0.5]
    @test_throws DimensionMismatch element_densities(frac, [1.0])
    A = randn(3, 2)
    W = randn(3, 3)
    gvec = z -> sum(tounit(z) .* W[1, :])
    @test Zygote.gradient(gvec, A[1, :])[1] ≈
        FDM_AUDIT.grad(FDM_AUDIT.central_fdm(5, 1), gvec, A[1, :])[1]
    gmat = z -> sum(tounit(z) .* W)
    withvec = z -> gmat(reshape(z, 3, 2))
    @test Zygote.gradient(withvec, vec(A))[1] ≈
        FDM_AUDIT.grad(FDM_AUDIT.central_fdm(5, 1), withvec, vec(A))[1]

    # VolumeFun gradient tracks mutable fraction/total_volume; project rejects NaN.
    vol = VolumeFun(solver; fraction=true)
    xv = fill(0.4, length(solver.vars))
    gfrac = Zygote.gradient(z -> vol(PseudoDensities(z)), xv)[1]
    vol.fraction = false
    @test vol(PseudoDensities(xv)) ≈ dot(xv, vol.cellvolumes)
    gabs = Zygote.gradient(z -> vol(PseudoDensities(z)), xv)[1]
    @test gabs ≈ vol.cellvolumes
    @test gabs != gfrac
    @test_throws ArgumentError TopOpt.Functions.project(vol, NaN, xv)
    @test_throws ArgumentError TopOpt.Functions.project(
        vol, 0.5, [NaN; ones(length(xv) - 1)]
    )
    cv = view(collect(1.0:length(xv)), :)
    @test compute_volume(cv, xv) ≈ dot(xv, cv)

    # FixedElementProjectorFun copies masks/returns copy, preserves wrapper/axes.
    black = falses(4)
    black[1] = true
    white = falses(4)
    white[4] = true
    proj = FixedElementProjectorFun(4, black, white)
    black[2] = true
    white[3] = true
    @test proj.black == [true, false, false, false]
    @test proj.white == [false, false, false, true]
    free_mask = get_free_variables(proj)
    free_mask[2] = false
    @test proj.free[2] == true
    xf = PseudoDensities([0.2, 0.8])
    y = proj(xf)
    @test y isa PseudoDensities
    @test y.x ≈ [1.0, 0.2, 0.8, 0.0]
    y, pb = ChainRulesCore.rrule(proj, xf)
    _, tan = pb(PseudoDensities(ones(4)))
    @test tan isa Tangent{typeof(xf)}
    @test tan.x ≈ [1.0, 1.0]
end

@testset "Master audit - thermal physics validation and adjoint fallback" begin
    heat = HeatConductionProblem(
        (4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    bad_solver = FEASolver(TopOpt.FEA.LinearElasticity, DirectSolver, heat)
    @test_throws ArgumentError ThermalComplianceFun(bad_solver)
    @test_throws ArgumentError TopOpt.Functions.solve_adjoint!(
        AuditDummySolver(), zeros(1), zeros(1)
    )

    p = PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, p; maxfevals=1)
    dp = DisplacementFun(solver; maxfevals=1)
    dp(PseudoDensities(solver.vars))
    @test_throws ArgumentError dp(PseudoDensities(solver.vars))
    tp = HeatConductionProblem(
        (4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    ts = FEASolver(DirectSolver, tp)
    tf = TemperatureFun(ts; maxfevals=1)
    tf(PseudoDensities(ts.vars))
    @test_throws ArgumentError tf(PseudoDensities(ts.vars))
end

@testset "Master audit follow-up: estimator validation and mutation" begin
    base = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    F = spzeros(ndofs(base.ch.dh), 3)
    dofs = vec(TopOpt.TopOptProblems.get_surface_dofs(base))
    for i in 1:3
        F[dofs[i], i] = 1.0
    end
    ml = MultiLoad(base, F)
    solver = FEASolver(DirectSolver, ml; xmin=0.01, penalty=PowerPenaltyFun(2.0))

    # User V for :trace is validated by the TraceEstimationMean constructor.
    @test_throws DimensionMismatch TraceEstimationMean(F, ones(2, 2), true, hadamard!)
    @test_throws ArgumentError TraceEstimationMean(F, ones(3, 3), true, hadamard!)
    @test_throws DimensionMismatch MeanComplianceFun(
        ml, solver; method=:trace, V=ones(2, 2)
    )

    # Caller V is copied even when resampling is allowed.
    V = randn(3, 4)
    mc = MeanComplianceFun(ml, solver; method=:trace, V=V, sample_once=false)
    V .= -99.0
    @test !any(==(-99.0), mc.method.V)
    V2 = randn(3, 4)
    bc = BlockComplianceFun(ml, solver; method=:approx, V=V2, sample_once=false)
    V2 .= -99.0
    @test !any(==(-99.0), bc.method.V)

    # sample_once=false skips the initial probe sample.
    tem = TraceEstimationMean(F, 4, false, hutch_rand!)
    @test tem.sample_once == false
    @test all(iszero, tem.V)
    de = DiagonalEstimation(F, 4, 2, false, hutch_rand!)
    @test de.sample_once == false
    @test all(iszero, de.V)
end

@testset "Master audit follow-up: TrussStressFun convention" begin
    nodes, elements, mats, areas, fixities, cases = load_truss_json(
        joinpath(@__DIR__, "testfile2_compact.json")
    )
    ncells = length(elements)
    truss = TrussProblem(nodes, elements, cases["0"], fixities, mats, areas)
    solver = FEASolver(DirectSolver, truss; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    ts = TrussStressFun(solver)
    # Uniform and nonuniform designs satisfy the finite-difference gradient,
    # with no direct density term on the unpenalized microscopic stress.
    fdm = FiniteDifferences
    for x in (fill(0.8, ncells), [0.3, 0.7, 0.5])
        w = collect(1.0:ncells)
        f = z -> sum(ts(PseudoDensities(z)) .* w)
        @test Zygote.gradient(f, x)[1] ≈ fdm.grad(fdm.central_fdm(5, 1), f, x)[1] rtol =
            1e-5
    end
    # The base stress map is unpenalized: removing the SIMP penalty from the
    # displacement solve changes only u, not a direct stress factor.
    u = DisplacementFun(solver)(PseudoDensities(fill(0.8, ncells)))
    As = TopOpt.TrussTopOptProblems.getA(truss)
    σ_ref = zeros(ncells)
    for e in 1:ncells
        dofs_e = truss.metadata.cell_dofs[:, e]
        Ke = TopOpt.TopOptProblems.rawmatrix(solver.elementinfo.Kes[e])
        σ_ref[e] = -(ts.transf_matrices[e] * Ke * u.u[dofs_e])[1] / As[e]
    end
    @test ts(PseudoDensities(fill(0.8, ncells))) ≈ σ_ref atol = 1e-12
end

@testset "Master audit follow-up: TemperatureFun zero cotangent" begin
    problem = HeatConductionProblem(
        (4, 2), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    solver = FEASolver(DirectSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    tf = TemperatureFun(solver)
    x = PseudoDensities(fill(0.6, length(solver.vars)))
    _, pb = ChainRulesCore.rrule(tf, x)
    solver.vars .= 0.9
    vars_before = copy(solver.vars)
    cots = pb(ChainRulesCore.ZeroTangent())
    @test cots[1] isa ChainRulesCore.NoTangent
    @test cots[2] isa ChainRulesCore.AbstractZero
    @test solver.vars == vars_before
end

@testset "Function audit branch coverage: errors and pullbacks" begin
    p = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, p; xmin=0.01, penalty=PowerPenaltyFun(3.0))
    nel = length(solver.vars)
    x = fill(0.6, nel)
    xv = PseudoDensities(x)
    u = DisplacementFun(solver)(xv)

    @testset "StressTensorFun branches and pullback guards" begin
        st = StressTensorFun(solver)
        @test_throws DimensionMismatch TopOpt.Functions._element_stress_map!(
            zeros(2, 2), st.cellvalues, 1.0, 1.0, 2
        )
        @test_throws ArgumentError StressTensorFun(
            FEASolver(
                DirectSolver,
                HeatConductionProblem((2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0),
            ),
        )
        map1 = st.stress_maps[1]
        @test_throws DimensionMismatch TopOpt.Functions._stress_from_map_local(
            map1, zeros(size(map1, 2) + 1)
        )
        @test TopOpt.Functions._stress_from_map_local(map1, zeros(size(map1, 2))) ==
            zeros(3, 3)

        y, pb = ChainRulesCore.rrule(st, u)
        @test length(y) == nel
        @test pb(ChainRulesCore.ZeroTangent()) ==
            (ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent())
        @test_throws DimensionMismatch pb(fill(1.0, nel + 1))
        @test_throws ArgumentError pb(fill(1.0, nel))
        Δz = fill(ChainRulesCore.ZeroTangent(), nel)
        cots = pb(Δz)
        @test cots[2] isa Tangent{typeof(u)}
        @test all(iszero, cots[2].u)

        est = st[1]
        local_u = DisplacementResult(copy(u.u[p.metadata.cell_dofs[:, 1]]))
        @test_throws DimensionMismatch TopOpt.Functions._element_stress_tensor(
            est, DisplacementResult(zeros(2))
        )
        @test_throws DimensionMismatch TopOpt.Functions._element_stress_tensor_global(
            est, DisplacementResult(zeros(2))
        )
        @test_throws DimensionMismatch est(DisplacementResult(zeros(2)); element_dofs=true)
        @test_throws DimensionMismatch est(DisplacementResult(zeros(2)); element_dofs=false)
        _, pbe = ChainRulesCore.rrule(TopOpt.Functions._element_stress_tensor, est, local_u)
        @test pbe(ChainRulesCore.ZeroTangent())[3] isa ChainRulesCore.AbstractZero
        @test_throws ArgumentError pbe(1.0)
        _, pbg = ChainRulesCore.rrule(
            TopOpt.Functions._element_stress_tensor_global, est, u
        )
        @test pbg(ChainRulesCore.ZeroTangent())[3] isa ChainRulesCore.AbstractZero
        @test_throws ArgumentError pbg(1.0)
        @test_throws DimensionMismatch TopOpt.Functions._element_stress_tensor_global(
            est, DisplacementResult(zeros(length(u) + 1))
        )

        kernel = TopOpt.Functions.ElementStressTensorKernelFun(
            TopOpt.TopOptProblems.getE(p),
            TopOpt.TopOptProblems.getν(p),
            1,
            1,
            st.cellvalues,
            2,
        )
        ue = DisplacementResult(copy(solver.u[1:2]))
        @test_throws ArgumentError TopOpt.Functions.ElementStressTensorKernelFun(
            TopOpt.TopOptProblems.getE(p),
            TopOpt.TopOptProblems.getν(p),
            1,
            1,
            st.cellvalues,
            4,
        )(
            ue
        )
        @test_throws DimensionMismatch kernel(DisplacementResult(zeros(3)))
        yk, pbk = ChainRulesCore.rrule(kernel, ue)
        @test size(yk) == (3, 3)
        @test_throws ArgumentError pbk(1.0)
        @test all(isfinite, pbk(ones(3, 3))[2].u)

        # von Mises pullback on non-zero and zero displacement fields.
        uc = copy(u.u)
        ym, pbm = ChainRulesCore.rrule(
            TopOpt.Functions._von_mises_from_map_global, st, uc, 1
        )
        @test ym > 0
        @test pbm(ChainRulesCore.ZeroTangent())[3] isa ChainRulesCore.AbstractZero
        @test all(isfinite, pbm(1.0)[3])
        uz = zeros(length(uc))
        yz, pbz = ChainRulesCore.rrule(
            TopOpt.Functions._von_mises_from_map_global, st, uz, 1
        )
        @test yz == 0.0
        @test all(iszero, pbz(1.0)[3])
    end

    @testset "DisplacementFun state restore and solver paths" begin
        dp = DisplacementFun(solver)
        io = IOBuffer()
        show(io, MIME"text/plain"(), dp)
        @test occursin("displacement", lowercase(String(take!(io))))
        @test_throws DimensionMismatch dp(PseudoDensities(ones(nel + 1)))
        @test_throws ArgumentError DisplacementFun(
            FEASolver(
                DirectSolver,
                HeatConductionProblem((2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0),
            ),
        )
        dp(PseudoDensities(x))
        state = TopOpt.Functions._snapshot_solver_state(solver)
        @test state.K_assembled
        @test_throws ArgumentError TopOpt.Functions._restore_solver_state!(
            solver, merge(state, (; K_assembled=false))
        )
        @test_throws DimensionMismatch TopOpt.Functions._restore_solver_state!(
            solver, merge(state, (; design=zeros(nel + 1)))
        )
        @test_throws ArgumentError TopOpt.Functions._restore_solver_state!(
            solver, merge(state, (; cholK=nothing))
        )
        @test_throws DimensionMismatch TopOpt.Functions._restore_solver_state!(
            solver, merge(state, (; K_assembled_vars=zeros(nel + 1)))
        )
        @test_throws ArgumentError TopOpt.Functions._restore_solver_state!(
            solver, merge(state, (; K_assembled_vars=fill(0.2, nel)))
        )
        @test TopOpt.Functions._restore_solver_state!(solver, state) === solver
        @test TopOpt.Functions._solve_restored_state!(solver, copy(solver.globalinfo.f)) ===
            solver.lhs

        solver_qr = FEASolver(DirectSolver, p; xmin=0.01, qr=true)
        solver_qr.vars .= x
        solver_qr()
        qr_state = TopOpt.Functions._snapshot_solver_state(solver_qr)
        @test_throws ArgumentError TopOpt.Functions._restore_solver_state!(
            solver_qr, merge(qr_state, (; qrK=nothing))
        )
        @test TopOpt.Functions._restore_solver_state!(solver_qr, qr_state) === solver_qr

        # CGAssembly solver snapshot includes matrix values and restores
        # preconditioner initialization state.
        cg = FEASolver(
            CGAssemblySolver,
            p;
            xmin=0.01,
            abstol=1e-8,
            preconditioner=TopOpt.FEA.Preconditioners.DiagonalPreconditioner(
                ones(length(solver.u))
            ),
        )
        cg.vars .= x
        cg()
        cg_state = TopOpt.Functions._snapshot_solver_state(cg)
        @test cg_state.K_nzval !== nothing
        @test_throws ArgumentError TopOpt.Functions._restore_solver_state!(
            cg, merge(cg_state, (; K_nzval=nothing))
        )
        @test_throws DimensionMismatch TopOpt.Functions._restore_solver_state!(
            cg, merge(cg_state, (; K_nzval=zeros(1)))
        )
        cg.preconditioner_initialized[] = true
        @test TopOpt.Functions._restore_solver_state!(cg, cg_state) === cg
        @test !cg.preconditioner_initialized[]
        @test TopOpt.Functions._solve_restored_state!(cg, copy(cg.globalinfo.f)) === cg.lhs
        @test all(isfinite, cg.lhs)

        # rrule guard branches and CGMatrixFree gradient path.
        _, pb = ChainRulesCore.rrule(dp, PseudoDensities(x))
        @test pb(ChainRulesCore.ZeroTangent()) ==
            (ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent())
        @test_throws ArgumentError pb(:bad)
        mf = FEASolver(CGMatrixFreeSolver, p; xmin=0.01, abstol=1e-9)
        dp_mf = DisplacementFun(mf)
        f_mf = z -> sum(dp_mf(PseudoDensities(z)))
        g_mf = Zygote.gradient(f_mf, x)[1]
        g_fd = FDM_AUDIT.grad(FDM_AUDIT.central_fdm(5, 1), f_mf, x)[1]
        @test g_mf ≈ g_fd rtol = 1e-3 atol = 1e-6
    end

    @testset "Element stiffness and geometric stiffness branches" begin
        ek = ElementKFun(solver)
        io = IOBuffer()
        show(io, MIME"text/plain"(), ek)
        @test occursin("element stiffness", lowercase(String(take!(io))))
        @test_throws DimensionMismatch ek(PseudoDensities(ones(nel + 1)))
        @test_throws BoundsError ek(0.5, nel + 1)
        @test_throws BoundsError ek(0.5, 0)
        @test ek(0.5, 1) ≈ TopOpt.Functions._element_k_scalar(
            ek, 0.5, 1, TopOpt.Utilities.getpenalty(solver), solver.xmin
        )
        yk, pbk = ChainRulesCore.rrule(ek, xv)
        @test length(yk) == nel
        @test pbk(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        @test_throws ArgumentError pbk(fill(1.0, nel))
        @test_throws DimensionMismatch pbk(
            vcat([zeros(size(yk[1])) for _ in 1:(nel - 1)], [zeros(size(yk[1]) .+ 1)])
        )
        @test_throws DimensionMismatch ChainRulesCore.rrule(
            ek, PseudoDensities(ones(nel + 1))
        )

        ak = AssembleKFun(p)
        io = IOBuffer()
        show(io, MIME"text/plain"(), ak)
        @test occursin("assembly", lowercase(String(take!(io))))
        @test_throws DimensionMismatch ak(yk[1:(end - 1)])
        bad_kes = [zeros(2, 2) for _ in 1:nel]
        @test_throws DimensionMismatch ak(
            AbstractMatrix{Float64}[yk...][1:end] |> K -> (K[1]=zeros(2, 2); K)
        )
        yA, pbA = ChainRulesCore.rrule(ak, yk)
        @test yA isa SparseMatrixCSC || yA isa Symmetric
        @test pbA(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        @test length(pbA(Matrix(1.0I, size(yA)))[2]) == nel

        # Truss geometric stiffness fun branches.
        truss = TopOpt.TrussTopOptProblems.PointLoadCantileverTruss(
            (4, 2), (1.0, 1.0), 1.0, 0.3, 1.0
        )
        tsolver = FEASolver(DirectSolver, truss)
        tsolver()
        tk = TopOpt.Functions.TrussElementKσFun(truss, tsolver)
        io = IOBuffer()
        show(io, MIME"text/plain"(), tk)
        @test occursin("stress stiffness", lowercase(String(take!(io))))
        tu = DisplacementResult(copy(tsolver.u))
        tx = PseudoDensities(fill(0.7, length(tsolver.vars)))
        tK = tk(tu, tx)
        @test length(tK) == length(tsolver.vars)
        @test_throws DimensionMismatch tk(tu, PseudoDensities(ones(length(tK) + 1)))
        @test_throws DimensionMismatch tk(DisplacementResult(zeros(2)), tx)
        tlocal = DisplacementResult(copy(tsolver.u[truss.metadata.cell_dofs[:, 1]]))
        @test size(tk(tlocal, 0.5, 1)) == size(tK[1])
        @test_throws DimensionMismatch tk(zeros(2), 0.6, 1)
        ty, tpb = ChainRulesCore.rrule(tk, tu, tx)
        @test tpb(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        @test_throws ArgumentError tpb(fill(1.0, length(tK)))
        Δmixed = Vector{Any}(fill(ChainRulesCore.ZeroTangent(), length(tK)))
        Δmixed[1] = zeros(size(tK[1]))
        @test tpb(Δmixed)[2] isa Tangent

        # Continuum geometric stiffness fun branches.
        eksig = ContinuumElementKσFun(p, solver)
        io = IOBuffer()
        show(io, MIME"text/plain"(), eksig)
        @test occursin("kσ", lowercase(String(take!(io))))
        @test_throws DimensionMismatch eksig(u, PseudoDensities(ones(nel + 1)))
        @test_throws DimensionMismatch eksig(DisplacementResult(zeros(length(u) + 1)), xv)
        uloc = copy(u.u[p.metadata.cell_dofs[:, 1]])
        @test size(eksig(uloc, 0.5, 1)) == size(eksig(u, xv)[1])
        @test_throws DimensionMismatch eksig(zeros(2), 0.5, 1)
        Ferrite.reinit!(eksig.cellcache, 1)
        Ferrite.reinit!(eksig.cellvalues, eksig.cellcache)
        @test_throws DimensionMismatch TopOpt.Functions._continuum_kσ_unpenalized!(
            zeros(2, 2),
            p,
            eksig.cellvalues,
            uloc,
            nothing,
            1,
            eksig.λ,
            eksig.two_mu,
            1.0,
            eksig.Vgrad,
        )
        @test_throws DimensionMismatch TopOpt.Functions._continuum_kσ_unpenalized!(
            zeros(size(eksig.Kσes[1])),
            p,
            eksig.cellvalues,
            uloc,
            nothing,
            1,
            eksig.λ,
            eksig.two_mu,
            1.0,
            zeros(2, 2),
        )
        ey, epb = ChainRulesCore.rrule(eksig, u, xv)
        @test epb(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        @test_throws ArgumentError epb(fill(1.0, nel))
        Δe = Vector{Any}(fill(ChainRulesCore.ZeroTangent(), nel))
        Δe[1] = zeros(size(ey[1]))
        @test epb(Δe)[2] isa Tangent
        # Zero-density pullback skips the displacement contribution.
        solver0 = FEASolver(DirectSolver, p; xmin=0.0, penalty=PowerPenaltyFun(3.0))
        eksig0 = ContinuumElementKσFun(p, solver0)
        u0 = DisplacementResult(copy(solver.u))
        x0 = PseudoDensities(zeros(nel))
        _, epb0 = ChainRulesCore.rrule(eksig0, u0, x0)
        Δ0 = [zeros(size(eksig0.Kσes[i])) for i in 1:nel]
        c0 = epb0(Δ0)
        @test all(iszero, c0[2].u)
    end

    @testset "Boundary helper branches and pullbacks" begin
        ch = p.ch
        solver()
        Kbase = copy(solver.globalinfo.K.data)
        K = copy(Kbase)
        TopOpt.Functions.apply_boundary_with_zerodiag!(K, ch)
        for d in ch.prescribed_dofs
            @test K[d, d] == 0.0
        end
        @test TopOpt.Functions._zero_sparse_diagonal_entry!(spzeros(2, 2), 1) == false
        Kdense = Matrix(Kbase)
        TopOpt.Functions._zero_diagonal!(Kdense, ch)
        for d in ch.prescribed_dofs
            @test Kdense[d, d] == 0.0
        end
        _, pbz = ChainRulesCore.rrule(
            TopOpt.Functions.apply_boundary_with_zerodiag!, copy(Kbase), ch
        )
        @test pbz(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        ΔK = randn(size(Kbase))
        pbd = pbz(ΔK)[2]
        for d in ch.prescribed_dofs
            @test pbd[d, d] == 0.0
        end

        Km = copy(Kbase)
        @test TopOpt.Functions.apply_boundary_with_meandiag!(Km, ch) === Km
        _, pbm = ChainRulesCore.rrule(
            TopOpt.Functions.apply_boundary_with_meandiag!, copy(Kbase), ch
        )
        @test pbm(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        Δm = randn(size(Kbase))
        for d in ch.prescribed_dofs
            Δm[d, d] += 2.0
        end
        ΔKm = pbm(Δm)[2]
        @test any(!iszero, ΔKm[ch.prescribed_dofs[1], ch.prescribed_dofs[1]])

        Kmiss = spzeros(2, 2)
        @test TopOpt.Functions._add_scaled_diagonal!(Kmiss, [1.0, 2.0], 3.0) === Kmiss
        @test Kmiss[1, 1] == 3.0 && Kmiss[2, 2] == 6.0
        Kdense2 = zeros(2, 2)
        TopOpt.Functions._add_scaled_diagonal!(Kdense2, [1.0, 2.0], 2.0)
        @test Kdense2[1, 1] == 2.0 && Kdense2[2, 2] == 4.0
        Kost = sparse([0.0 1.0; 1.0 0.0])
        TopOpt.Functions._add_sparse_diagonal_entry!(Kost, 1, 5.0)
        @test Kost[1, 1] == 5.0
        TopOpt.Functions._add_sparse_diagonal_entry!(Kost, 1, 2.0)
        @test Kost[1, 1] == 7.0
    end

    @testset "Volume, thermal, mean compliance, and trace guards" begin
        vol = VolumeFun(solver)
        io = IOBuffer()
        show(io, MIME"text/plain"(), vol)
        @test occursin("volume", lowercase(String(take!(io))))
        volf = VolumeFun(solver; fraction=false)
        @test volf(PseudoDensities(x)) ≈ dot(x, volf.cellvolumes)
        _, pbv = ChainRulesCore.rrule(volf, xv)
        @test pbv(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        @test pbv(2.0)[2].x ≈ 2.0 .* volf.cellvolumes
        vol.total_volume = 0.0
        vol.grad_total = -1.0
        @test_throws ArgumentError TopOpt.Functions._refresh_volume_grad!(vol)
        @test_throws ArgumentError vol(PseudoDensities(x))

        # Thermal compliance guards, homogeneous/inhomogeneous gradients.
        heat_h = HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 1.0)
        )
        hs = FEASolver(DirectSolver, heat_h; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        tc = ThermalComplianceFun(hs)
        @test_throws DimensionMismatch tc(PseudoDensities(ones(length(hs.vars) + 1)))
        th_x = fill(0.6, length(hs.vars))
        _, pbt = ChainRulesCore.rrule(tc, PseudoDensities(th_x))
        @test pbt(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        g1 = pbt(1.0)[2].x
        g2 = pbt(2.0)[2].x
        @test g2 ≈ 2 .* g1
        @test all(isfinite, g1)
        @test TopOpt.Functions._thermal_has_homogeneous_dirichlet(heat_h.ch)

        heat_i = HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
        )
        his = FEASolver(DirectSolver, heat_i; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        tci = ThermalComplianceFun(his)
        @test !TopOpt.Functions._thermal_has_homogeneous_dirichlet(heat_i.ch)
        fi = z -> tci(PseudoDensities(z))
        xi = fill(0.6, length(his.vars))
        gi = Zygote.gradient(fi, xi)[1]
        gifd = FDM_AUDIT.grad(FDM_AUDIT.central_fdm(5, 1), fi, xi)[1]
        @test gi ≈ gifd rtol = 1e-4 atol = 1e-6
        # CGAssembly and CGMatrixFree adjoint solver paths.
        for Solver in (CGAssemblySolver, CGMatrixFreeSolver)
            s_alt = FEASolver(
                Solver, heat_i; xmin=0.01, abstol=1e-9, penalty=PowerPenaltyFun(3.0)
            )
            tc_alt = ThermalComplianceFun(s_alt)
            f_alt = z -> tc_alt(PseudoDensities(z))
            g_alt = Zygote.gradient(f_alt, xi)[1]
            @test g_alt ≈ gi rtol = 1e-3 atol = 1e-5
        end

        # MeanComplianceFun: non-matrix F defer branch, dense/sparse assignment,
        # approximate errors, and body-force gradient.
        base = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
        dofs = vec(TopOpt.TopOptProblems.get_surface_dofs(base))
        F_load = spzeros(ndofs(base.ch.dh), 2)
        F_load[dofs[1], 1] = 1.0
        F_load[dofs[end], 2] = 0.5
        ml = MultiLoad(base, F_load)
        ms = FEASolver(DirectSolver, ml; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        dest = zeros(4, 2)
        src = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0]
        @test TopOpt.Functions._assign_dense!(dest, src) === dest
        @test dest == src
        TopOpt.Functions._assign_dense!(dest, sparse(src))
        @test dest == src
        @test_throws DimensionMismatch TopOpt.Functions.compute_exact_ec(
            MeanComplianceFun(ml, ms; method=:exact),
            fill(0.5, length(ms.vars) + 1),
            zeros(length(ms.vars)),
            F_load,
            2,
        )
        mc_approx = MeanComplianceFun(ml, ms; method=:trace, nv=2)
        mx = fill(0.5, length(ms.vars))
        mgrad = zeros(length(ms.vars))
        @test_throws ArgumentError TopOpt.Functions.compute_approx_ec(
            mc_approx, mx, mgrad, mc_approx.method.F, zeros(2, 0), 2
        )
        @test_throws DimensionMismatch TopOpt.Functions.compute_approx_ec(
            mc_approx,
            fill(0.5, length(mx) + 1),
            mgrad,
            mc_approx.method.F,
            mc_approx.method.V,
            2,
        )
        @test_throws DimensionMismatch TopOpt.Functions.compute_approx_ec(
            mc_approx,
            mx,
            mgrad,
            zeros(size(mc_approx.method.F, 1) + 1, 2),
            mc_approx.method.V,
            2,
        )
        @test_throws DimensionMismatch TopOpt.Functions.compute_approx_ec(
            mc_approx, mx, mgrad, mc_approx.method.F, zeros(3, 2), 2
        )
        bad_ml = MultiLoad(base, nothing)
        bad_solver = FEASolver(DirectSolver, bad_ml; xmin=0.01)
        mc_bad = MeanComplianceFun(bad_ml, bad_solver; method=:exact)
        @test mc_bad.rhs_work isa AbstractMatrix
        @test_throws ArgumentError mc_bad(
            PseudoDensities(fill(0.5, length(bad_solver.vars)))
        )
        @test_throws DimensionMismatch mc_approx(
            PseudoDensities(fill(0.5, length(ms.vars) + 1))
        )

        # Nonzero body-force element loads enter the mean-compliance gradient.
        ml_bf = MultiLoad(base, F_load)
        ms_bf = FEASolver(DirectSolver, ml_bf; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        for i in eachindex(ms_bf.elementinfo.fes)
            fe = copy(ms_bf.elementinfo.fes[i])
            vals = zeros(length(fe))
            vals[2:2:end] .= -0.4
            ms_bf.elementinfo.fes[i] = typeof(fe)(vals)
        end
        mc_bf = MeanComplianceFun(ml_bf, ms_bf; method=:exact)
        f_bf = z -> mc_bf(PseudoDensities(z))
        x_bf = clamp.(rand(length(ms_bf.vars)), 0.2, 0.9)
        g_bf = Zygote.gradient(f_bf, x_bf)[1]
        @test all(isfinite, g_bf)
        @test any(!iszero, g_bf)

        # Trace estimator constructor validation and dense/SVD paths.
        Fd = sprandn(6, 4, 0.8)
        @test_throws ArgumentError TopOpt.Functions.ExactSVDMean(Fd; rtol=0.0)
        @test_throws ArgumentError TopOpt.Functions.ExactSVDMean(Fd; rtol=NaN)
        @test_throws ArgumentError TopOpt.Functions.ExactSVDMean(zeros(0, 0))
        @test_throws ArgumentError TopOpt.Functions.ExactSVDMean(zeros(4, 3))
        @test_throws DimensionMismatch TopOpt.Functions.TraceEstimationMean(
            Fd, Fd, true, TopOpt.Functions.hutch_rand!
        )
        @test_throws DimensionMismatch TopOpt.Functions.TraceEstimationMean(
            Fd, zeros(3, 2), true, TopOpt.Functions.hutch_rand!
        )
        @test_throws DimensionMismatch TopOpt.Functions.TraceEstimationSVDMean(
            Fd, zeros(1, 2), true, TopOpt.Functions.hutch_rand!
        )
        @test_throws DimensionMismatch TopOpt.Functions.DiagonalEstimation(
            Fd, zeros(3, 4), 2, true, TopOpt.Functions.hutch_rand!
        )
        @test_throws ArgumentError TopOpt.Functions.ExactDiagonal(Fd, -1)
        @test_throws ArgumentError TopOpt.Functions.ExactSVDDiagonal(Fd, -1)
        de_dense = TopOpt.Functions.DiagonalEstimation(
            Matrix(Fd), Matrix(ones(4, 4)), 2, false, TopOpt.Functions.hutch_rand!
        )
        @test size(de_dense.V) == (4, 4)
        @test !de_dense.sample_once

        # ComplianceFun body force helper branches.
        @test TopOpt.Functions._has_body_force(nothing) == false
        @test TopOpt.Functions._has_body_force([[0.0, 0.0], [0.0, 0.0]]) == false
        @test TopOpt.Functions._has_body_force([[0.0, 0.0], [0.0, 1.0]]) == true
    end

    @testset "Fixed element projector and trace pullback branches" begin
        black = falses(4)
        black[1] = true
        white = falses(4)
        white[4] = true
        proj = FixedElementProjectorFun(4, black, white)
        xfree = [0.2, 0.8]
        @test proj(xfree) == [1.0, 0.2, 0.8, 0.0]
        y, pb = ChainRulesCore.rrule(proj, xfree)
        @test pb(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.AbstractZero
        # Plain vector cotangent and wrapper / property cotangent branches.
        @test pb(ones(4))[2] == [1.0, 1.0]
        @test pb(PseudoDensities(ones(4)))[2] == [1.0, 1.0]
        @test pb((; x=ones(4)))[2] == [1.0, 1.0]
        @test_throws DimensionMismatch pb(ones(3))
        xp = PseudoDensities(xfree)
        _, pbp = ChainRulesCore.rrule(proj, xp)
        @test pbp(PseudoDensities(ones(4)))[2].x == [1.0, 1.0]
        @test pbp(ones(4))[2].x == [1.0, 1.0]
        @test_throws DimensionMismatch TopOpt.Functions._copy_vector_like(
            [1.0, 2.0], [1.0, 2.0, 3.0]
        )
        @test_throws ArgumentError proj([0.5])
    end
end

@testset "MeanComplianceFun nonzero element-load consistency" begin
    problem = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    dofs = vec(TopOpt.TopOptProblems.get_surface_dofs(problem))
    F = spzeros(Ferrite.ndofs(problem.ch.dh), 2)
    F[dofs[1], 1] = 1.0
    F[dofs[end], 2] = 0.5
    ml = MultiLoad(problem, F)
    solver = FEASolver(DirectSolver, ml; xmin=0.01, penalty=PowerPenaltyFun(3.0))
    for i in eachindex(solver.elementinfo.fes)
        fe = copy(solver.elementinfo.fes[i])
        vals = zeros(length(fe))
        vals[2:2:end] .= -0.4
        solver.elementinfo.fes[i] = typeof(fe)(vals)
    end
    mc = MeanComplianceFun(ml, solver; method=:exact)
    f = z -> mc(PseudoDensities(z))
    x = clamp.(collect(range(0.2, 0.8; length=length(solver.vars))), 0.2, 0.9)
    grad = Zygote.gradient(f, x)[1]
    grad_fd = FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), f, x)[1]
    @test grad ≈ grad_fd rtol = 1e-4 atol = 1e-6
    @test_throws ArgumentError MeanComplianceFun(ml, solver; method=:exact_svd)(
        PseudoDensities(x)
    )
    @test_throws ArgumentError MeanComplianceFun(ml, solver; method=:trace, nv=1)(
        PseudoDensities(x)
    )
end
