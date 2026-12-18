using TopOpt, Test, LinearAlgebra, SparseArrays, Zygote, Random, ChainRulesCore

# A pullback must describe its own forward evaluation, not the last use of a
# shared workspace. Two distinct designs exercise this through ordinary AD.
function check_composed_pullback(f, n)
    x = collect(range(0.45, 0.75; length=n))
    objective = z -> sum(f(PseudoDensities(z))) + 0.7 * sum(f(PseudoDensities(0.8 .* z)))
    h = 1e-5
    fd = map(eachindex(x)) do i
        step = zeros(n)
        step[i] = h
        return (objective(x + step) - objective(x - step)) / (2h)
    end
    ad = Zygote.gradient(objective, x)[1]
    @test all(isfinite, ad)
    @test ad ≈ fd rtol = 1e-4 atol = 1e-6
end

@testset "Pullbacks retain their forward state" begin
    Random.seed!(123)
    p = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    s = FEASolver(DirectSolver, p; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    check_composed_pullback(DisplacementFun(s), length(s.vars))

    tp = HeatConductionProblem(
        (4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    ts = FEASolver(DirectSolver, tp; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    check_composed_pullback(TemperatureFun(ts), length(ts.vars))

    F = sparse(hcat(s.elementinfo.fixedload, 2 .* s.elementinfo.fixedload))
    ml = MultiLoad(p, F)
    for method in (:exact, :exact_svd, :trace, :svd_trace)
        @testset "mean $method" begin
            mc = MeanComplianceFun(ml, s; method, nv=4)
            check_composed_pullback(mc, length(s.vars))
        end
    end
    for method in (:exact, :exact_svd, :approx)
        @testset "block $method" begin
            bc = BlockComplianceFun(ml, s; method, nv=4)
            check_composed_pullback(bc, length(s.vars))
        end
    end

    # Resampling must not change a saved pullback's probes or primal states.
    bc = BlockComplianceFun(ml, s; method=:approx, nv=4, sample_once=false)
    x = PseudoDensities(fill(0.6, length(s.vars)))
    value, pb = rrule(bc, x)
    weights = [0.4, 1.2]
    expected = copy(pb(weights)[2].x)
    bc(PseudoDensities(fill(0.4, length(s.vars))))
    @test pb(weights)[2].x ≈ expected
    @test pb(weights)[2].x ≈ expected

    nodes, elements, mats, areas, fixities, cases = load_truss_json(
        joinpath(@__DIR__, "testfile2_compact.json")
    )
    truss = TrussProblem(nodes, elements, cases["0"], fixities, mats, areas)
    truss_solver = FEASolver(DirectSolver, truss; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    check_composed_pullback(TrussStressFun(truss_solver), length(elements))
end

@testset "Element stiffness/stress pullbacks snapshot penalty/xmin state" begin
    Random.seed!(321)
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    n = length(solver.vars)

    # ElementKFun must read the solver's current penalty (including a replaced
    # penalty object) and its pullback must retain its own forward state.
    ek = ElementKFun(solver)
    x = clamp.(rand(n), 0.2, 0.9)
    old_penalty = PowerPenaltyFun(3.0)
    new_penalty = PowerPenaltyFun(2.0)
    setpenalty!(solver, new_penalty)
    ρnew = TopOpt.Utilities.get_ρ(x[1], new_penalty, solver.xmin)
    @test ek(x[1], 1) ≈ ρnew * ek.Kes_0[1]
    x0 = PseudoDensities(fill(0.6, n))
    ΔK = [randn(size(K)) for K in ek(x0)]
    _, pb = rrule(ek, x0)
    g0 = pb(ΔK)[2].x
    setpenalty!(solver, PowerPenaltyFun(1.0))
    ek(PseudoDensities(fill(0.2, n)))
    @test pb(ΔK)[2].x ≈ g0

    # ContinuumElementKσFun snapshots design, u, penalty, and xmin.
    solver.vars .= 1.0
    solver()
    u = TopOpt.Functions.DisplacementResult(copy(solver.u))
    eksig = ContinuumElementKσFun(problem, solver)
    xk = PseudoDensities(clamp.(rand(n), 0.2, 0.9))
    ΔKσ = [randn(size(K)) for K in eksig(u, xk)]
    _, pbk = rrule(eksig, u, xk)
    gk0 = pbk(ΔKσ)[3].x
    gu0 = pbk(ΔKσ)[2].u
    new_penalty = PowerPenaltyFun(2.0)
    setpenalty!(solver, new_penalty)
    ρk = TopOpt.Utilities.get_ρ(xk.x[1], new_penalty, solver.xmin)
    unpenalized = eksig(u, PseudoDensities(ones(n)))
    @test eksig(u, xk)[1] ≈ ρk * unpenalized[1]
    eksig(u, PseudoDensities(fill(0.2, n)))
    @test pbk(ΔKσ)[3].x ≈ gk0
    @test pbk(ΔKσ)[2].u ≈ gu0

    # TrussElementKσFun snapshots design, u, penalty, and xmin.
    nodes, elements, mats, areas, fixities, cases = load_truss_json(
        joinpath(@__DIR__, "testfile2_compact.json")
    )
    truss = TrussProblem(nodes, elements, cases["0"], fixities, mats, areas)
    truss_solver = FEASolver(DirectSolver, truss; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    truss_solver()
    nt = length(elements)
    ut = TopOpt.Functions.DisplacementResult(copy(truss_solver.u))
    truss_kσ = TrussElementKσFun(truss, truss_solver)
    xt = PseudoDensities(clamp.(rand(nt), 0.2, 0.9))
    ΔKt = [randn(size(K)) for K in truss_kσ(ut, xt)]
    _, pbt = rrule(truss_kσ, ut, xt)
    gt0 = pbt(ΔKt)[3].x
    gut0 = pbt(ΔKt)[2].u
    new_truss_penalty = PowerPenaltyFun(2.0)
    setpenalty!(truss_solver, new_truss_penalty)
    ρt = TopOpt.Utilities.get_ρ(xt.x[1], new_truss_penalty, truss_solver.xmin)
    unpenalized_t = truss_kσ(ut, PseudoDensities(ones(nt)))
    @test truss_kσ(ut, xt)[1] ≈ ρt * unpenalized_t[1]
    truss_kσ(ut, PseudoDensities(fill(0.2, nt)))
    @test pbt(ΔKt)[3].x ≈ gt0
    @test pbt(ΔKt)[2].u ≈ gut0
    @test old_penalty.p != new_penalty.p
end
