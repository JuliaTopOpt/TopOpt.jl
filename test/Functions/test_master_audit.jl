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
