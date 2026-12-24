using Test
using TopOpt
using ForwardDiff
using Zygote
using LinearAlgebra

using TopOpt: ThresholdProjectionFun, HeavisideProjectionFun
using TopOpt.Utilities: _projection_value_and_derivative

@testset "ThresholdProjectionFun" begin
    P = ThresholdProjectionFun(8.0, 0.5)
    @test P(0.0) ≈ 0.0 atol = 1e-15
    @test P(0.5) ≈ 0.5 rtol = 1e-14
    @test P(1.0) ≈ 1.0 atol = 1e-15
    xs = range(0.0, 1.0; length=21)
    vals = P.(xs)
    @test issorted(vals)
    @test all(v -> -1e-15 <= v <= 1 + 1e-15, vals)

    # Asymmetric thresholds keep exact endpoints and match the normalized
    # tanh formula at the threshold parameter.
    Q = ThresholdProjectionFun(; beta=12.0, eta=0.25)
    qden = tanh(12.0 * 0.25) + tanh(12.0 * (1.0 - 0.25))
    @test Q(0.25) ≈ tanh(12.0 * 0.25) / qden rtol = 1e-13
    @test Q(0.0) ≈ 0.0 atol = 1e-15
    @test Q(1.0) ≈ 1.0 atol = 1e-15
    @test ThresholdProjectionFun(8.0)(0.5) ≈ 0.5 rtol = 1e-14

    # Analytic value/derivative matches ForwardDiff at interior points.
    for x in (0.05, 0.2, 0.5, 0.8, 0.95)
        val, deriv = _projection_value_and_derivative(P, x)
        @test val ≈ P(x) rtol = 1e-14
        fd = ForwardDiff.derivative(P, x)
        @test deriv ≈ fd rtol = 1e-12
        @test Zygote.gradient(P, x)[1] ≈ fd rtol = 1e-12
    end

    # β and η are mutable for continuation and update cached values.
    R = copy(P)
    R.β = 20.0
    @test R.β == 20.0
    @test R(0.5) ≈ 0.5 rtol = 1e-14
    @test R(0.02) < P(0.02)
    R.η = 0.3
    rden = tanh(20.0 * 0.3) + tanh(20.0 * (1.0 - 0.3))
    @test R(0.3) ≈ tanh(20.0 * 0.3) / rden rtol = 1e-13
    @test_throws "β must be positive" (R.β = 0.0)
    @test_throws "η must lie strictly" (R.η = 1.0)
    @test P(0.5) ≈ 0.5 rtol = 1e-14  # copy is independent

    @test_throws "β must be positive" ThresholdProjectionFun(-1.0, 0.5)
    @test_throws "η must lie strictly" ThresholdProjectionFun(4.0, 0.0)
    @test_throws "η must lie strictly" ThresholdProjectionFun(4.0, 1.0)

    # Composes with the projected density filter.
    problem = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3)
    filter = ProjectedDensityFilterFun(solver; rmin=1.5, projection=P)
    x = fill(0.5, length(solver.vars))
    ρ = filter(PseudoDensities(x))
    @test ρ isa PseudoDensities
    @test all(v -> 0.0 - 1e-12 <= v <= 1.0 + 1e-12, ρ.x)
    obj = z -> sum(filter(PseudoDensities(z)).x)
    g = Zygote.gradient(obj, x)[1]
    @test all(isfinite, g)
    d = randn(length(x))
    h = 1e-6
    fd = (obj(x .+ h .* d) - obj(x .- h .* d)) / (2h)
    @test dot(g, d) ≈ fd rtol = 1e-6
end
