using Test
using TopOpt
using LinearAlgebra
using Zygote
using ChainRulesCore

function stress_pnorm_2d_problem(; nelx=4, nely=2, loads=nothing)
    grid = RectilinearGrid((Int(nelx), Int(nely)), (1.0, 1.0))
    load_spec = if loads === nothing
        [((Float64(nelx), Float64(nely ÷ 2)), (0.0, -1.0))]
    else
        loads
    end
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=load_spec,
        planestress=true,
    )
end

function stress_pnorm_3d_problem()
    grid = RectilinearGrid((2, 2, 2), (1.0, 1.0, 1.0))
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
        loads=[((2.0, 1.0, 1.0), (0.0, 0.0, -1.0))],
        planestress=false,
    )
end

@testset "StressPNormFun branches and 2D/3D gradients" begin
    problem = stress_pnorm_2d_problem()
    solver = FEASolver(DirectSolver, problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}())
    ncells = getncells(problem)
    @test_throws ArgumentError StressPNormFun(solver; p=0.0)
    @test_throws ArgumentError StressPNormFun(solver; p=-1.0)
    @test_throws ArgumentError StressPNormFun(solver; weight_exponent=-0.1)
    @test_throws ArgumentError StressPNormFun(solver; area_threshold=-0.1)

    spf = StressPNormFun(solver; p=3.0, weight_exponent=1.0, area_threshold=0.0)
    @test Nonconvex.NonconvexCore.getdim(spf) == 1
    @test occursin("p-norm von Mises stress", sprint(show, MIME("text/plain"), spf))

    ρ = fill(0.8, ncells)
    u = TopOpt.Functions.DisplacementFun(solver)(PseudoDensities(ρ))
    expected_u = TopOpt.Functions.DisplacementResult(copy(u.u))
    st = StressTensorFun(solver)
    stresses = st(expected_u)
    expected =
        (sum((ρ[i] * TopOpt.Functions.von_mises(stresses[i]))^3 for i in 1:ncells))^(1 / 3)
    @test spf(PseudoDensities(ρ)) ≈ expected rtol = 1e-10
    @test_throws DimensionMismatch TopOpt.Functions._stress_pnorm_from_u(
        spf, zeros(ncells - 1), expected_u
    )

    # Test the p == 1 and weight_exponent == 0 reverse branches.
    for kwargs in (
        (; p=1.0, weight_exponent=1.0, area_threshold=0.0),
        (; p=2.0, weight_exponent=0.0, area_threshold=0.0),
    )
        f = StressPNormFun(solver; kwargs...)
        g = Zygote.gradient(x -> f(PseudoDensities(x)), ρ)[1]
        k = findfirst(>(0.5), ρ)
        h = 1e-6
        ρ2 = copy(ρ)
        ρ2[k] += h
        ρ3 = copy(ρ)
        ρ3[k] -= h
        fd = (f(PseudoDensities(ρ2)) - f(PseudoDensities(ρ3))) / (2h)
        @test g[k] ≈ fd rtol = 1e-4 atol = 1e-7
    end

    # Thresholded elements have zero direct/adjoint sensitivity at their index.
    ρ_thr = fill(0.8, ncells)
    ρ_thr[1] = 0.05
    f_thr = StressPNormFun(solver; p=6.0, weight_exponent=1.0, area_threshold=0.1)
    u_thr = TopOpt.Functions.DisplacementFun(solver)(PseudoDensities(ρ_thr))
    st_thr = StressTensorFun(solver)
    stresses_thr = st_thr(u_thr)
    expected_thr =
        (sum((ρ_thr[i] * TopOpt.Functions.von_mises(stresses_thr[i]))^6 for i in 2:ncells))^(
            1 / 6
        )
    @test f_thr(PseudoDensities(ρ_thr)) ≈ expected_thr rtol = 1e-10
    g_thr = Zygote.gradient(x -> f_thr(PseudoDensities(x)), ρ_thr)[1]
    @test all(isfinite, g_thr)
    @test any(!iszero, g_thr[2:end])
    h = 1e-6
    ρ_thr2 = copy(ρ_thr)
    ρ_thr2[2] += h
    fd_thr = (f_thr(PseudoDensities(ρ_thr2)) - f_thr(PseudoDensities(ρ_thr))) / h
    @test g_thr[2] ≈ fd_thr rtol = 1e-3 atol = 1e-6

    # Zero-stress state exercises the zero-base / zero-sum branches.
    zero_problem = stress_pnorm_2d_problem(; loads=Tuple{Vector{Float64},Vector{Float64}}[])
    zero_solver = FEASolver(
        DirectSolver, zero_problem; xmin=0.0, penalty=LinearPenaltyFun{Float64}()
    )
    f_zero = StressPNormFun(zero_solver; p=2.0, weight_exponent=1.0, area_threshold=0.0)
    zero_ρ = fill(0.5, ncells)
    @test f_zero(PseudoDensities(zero_ρ)) == 0.0
    g_zero = Zygote.gradient(x -> f_zero(PseudoDensities(x)), zero_ρ)[1]
    @test all(iszero, g_zero)

    _, pb = ChainRulesCore.rrule(spf, PseudoDensities(ρ))
    @test pb(ChainRulesCore.ZeroTangent())[2] isa ChainRulesCore.ZeroTangent

    # 3D stress p-norm value and gradient.
    p3 = stress_pnorm_3d_problem()
    solver3 = FEASolver(DirectSolver, p3; xmin=0.0, penalty=LinearPenaltyFun{Float64}())
    f3 = StressPNormFun(solver3; p=2.0, weight_exponent=1.0, area_threshold=0.0)
    ρ3 = fill(0.7, getncells(p3))
    @test isfinite(f3(PseudoDensities(ρ3)))
    @test f3(PseudoDensities(ρ3)) > 0
    g3 = Zygote.gradient(x -> f3(PseudoDensities(x)), ρ3)[1]
    k3 = 2
    h = 1e-5
    ρ32 = copy(ρ3)
    ρ32[k3] += h
    fd3 = (f3(PseudoDensities(ρ32)) - f3(PseudoDensities(ρ3))) / h
    @test g3[k3] ≈ fd3 rtol = 1e-4 atol = 1e-7
end
