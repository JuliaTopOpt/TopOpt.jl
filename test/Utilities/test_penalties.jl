using TopOpt, Test, LinearAlgebra, Zygote, ForwardDiff
using TopOpt:
    PowerPenaltyFun,
    RationalPenaltyFun,
    LinearPenaltyFun,
    SinhPenaltyFun,
    HeavisideProjectionFun,
    SigmoidProjectionFun,
    ProjectedPenaltyFun,
    PseudoDensities,
    setpenalty!,
    getpenalty,
    getprevpenalty
using TopOpt.Utilities: get_ρ_dρ, _penalty_value_and_derivative
using TopOpt.FEA: HeatTransfer

@testset "LinearPenaltyFun" begin
    lp = LinearPenaltyFun()
    @test lp isa LinearPenaltyFun{Float64}
    @test LinearPenaltyFun(Float32) isa LinearPenaltyFun{Float32}
    @test lp(0.5) == 0.5
    @test ForwardDiff.derivative(lp, 0.5) == 1.0
    @test Zygote.gradient(x -> lp(x), 0.3)[1] == 1.0

    x = PseudoDensities([0.1, 0.5, 0.9])
    px = lp(x)
    @test px isa PseudoDensities
    @test px.x ≈ x.x
    @test get_ρ_dρ(0.5, lp, 0.0) == (0.5, 1.0)
    @test _penalty_value_and_derivative(lp, 0.5) == (0.5, 1.0)

    lp_copy = copy(lp)
    @test lp_copy isa LinearPenaltyFun{Float64}
    @test lp_copy == lp
    @test_throws ArgumentError setpenalty!(lp, 2.0)
    @test_throws ArgumentError setpenalty!(lp, "bad")
end

@testset "PowerPenaltyFun" begin
    # Test construction
    pp = PowerPenaltyFun(3.0)
    @test pp.p == 3.0

    # Test application to scalar values
    @test pp(0.5) ≈ 0.5^3
    @test pp(0.0) ≈ 0.0
    @test pp(1.0) ≈ 1.0

    # Test application to PseudoDensities
    x = PseudoDensities([0.1, 0.5, 0.9])
    result = pp(x)
    @test result.x ≈ [0.1^3, 0.5^3, 0.9^3]
    @test result isa PseudoDensities

    # Test derivative with ForwardDiff
    f(x) = PowerPenaltyFun(3.0)(x)
    @test ForwardDiff.derivative(f, 0.5) ≈ 3.0 * 0.5^2
    @test ForwardDiff.derivative(f, 0.0) ≈ 0.0

    # Test derivative with Zygote
    g = x -> PowerPenaltyFun(2.0)(x)
    @test Zygote.gradient(g, 0.5)[1] ≈ 2.0 * 0.5

    # Test copy
    pp_copy = copy(pp)
    @test pp_copy.p == pp.p
    pp_copy.p = 2.0
    @test pp.p == 3.0  # Original unchanged

    # Test setpenalty!
    pp2 = PowerPenaltyFun(2.0)
    setpenalty!(pp2, 3.5)
    @test pp2.p == 3.5

    # Test different penalty values
    @test PowerPenaltyFun(1.0)(0.5) ≈ 0.5
    @test PowerPenaltyFun(2.0)(0.5) ≈ 0.25
    @test PowerPenaltyFun(3.0)(0.5) ≈ 0.125
end

@testset "setpenalty! Error Handling" begin
    # Create a minimal FEASolver for testing
    # First create a simple problem
    nels = (2, 2)
    sizes = (1.0, 1.0)
    E = 1.0
    ν = 0.3
    force = 1.0

    problem = PointLoadCantilever(nels, sizes, E, ν, force)

    # Create a solver using FEASolver with DirectSolver
    solver = FEASolver(DirectSolver, problem)

    # Test that setpenalty! throws ArgumentError for unsupported types
    # Note: Numbers are valid (update penalty value), AbstractPenalty is valid (replace penalty)
    # Invalid types include: strings, arrays, dicts, etc.
    @test_throws ArgumentError setpenalty!(solver, "string")
    @test_throws ArgumentError setpenalty!(solver, [1.0, 2.0, 3.0])
end

@testset "setpenalty! on ComplianceFun object" begin
    # Create a minimal problem and solver
    nels = (2, 2)
    sizes = (1.0, 1.0)
    E = 1.0
    ν = 0.3
    force = 1.0

    problem = PointLoadCantilever(nels, sizes, E, ν, force)

    # Create a solver using FEASolver with DirectSolver
    solver = FEASolver(DirectSolver, problem)

    # Create a ComplianceFun object with the solver
    comp = ComplianceFun(solver)

    # Test initial penalty value
    initial_penalty = getpenalty(comp)
    @test initial_penalty isa PowerPenaltyFun
    @test initial_penalty.p == 1.0  # Default penalty value

    # Store the initial penalty value for comparison
    initial_p = initial_penalty.p

    # Test setpenalty! on ComplianceFun object with a new penalty value
    new_p = 3.0
    setpenalty!(comp, new_p)

    # Verify the penalty was updated on the ComplianceFun
    updated_penalty = getpenalty(comp)
    @test updated_penalty.p == new_p

    # Verify the penalty was also updated on the underlying solver
    @test getpenalty(solver).p == new_p

    # Verify prev_penalty on solver stores the old value
    @test getprevpenalty(solver).p == initial_p
end

@testset "RationalPenaltyFun" begin
    # Test construction
    rp = RationalPenaltyFun(3.0)
    @test rp.p == 3.0

    # Test application to scalar values
    x = 0.5
    @test rp(x) ≈ x / (1.0 + rp.p * (1.0 - x))
    @test rp(0.0) ≈ 0.0
    @test rp(1.0) ≈ 1.0

    # Test application to PseudoDensities
    x = PseudoDensities([0.1, 0.5, 0.9])
    result = rp(x)
    expected = [rp(0.1), rp(0.5), rp(0.9)]
    @test result.x ≈ expected

    # Test derivative with ForwardDiff
    f(x) = RationalPenaltyFun(3.0)(x)
    df = ForwardDiff.derivative(f, 0.5)
    # Analytical derivative: (1 + p) / (1 + p(1-x))^2
    expected_df = (1.0 + 3.0) / (1.0 + 3.0 * (1.0 - 0.5))^2
    @test df ≈ expected_df

    # Test copy
    rp_copy = copy(rp)
    @test rp_copy.p == rp.p

    # Test setpenalty!
    setpenalty!(rp, 4.0)
    @test rp.p == 4.0
end

@testset "SinhPenaltyFun" begin
    # Test construction
    sp = SinhPenaltyFun(3.0)
    @test sp.p == 3.0

    # Test application to scalar values
    x = 0.5
    # sinh_penalty = sinh(p*x) / sinh(p)
    @test sp(x) ≈ sinh(3.0 * x) / sinh(3.0)
    @test sp(0.0) ≈ 0.0
    @test isapprox(sp(1.0), 1.0, atol=1e-10)

    # Test application to PseudoDensities
    x = PseudoDensities([0.1, 0.5, 0.9])
    result = sp(x)
    expected = [sp(0.1), sp(0.5), sp(0.9)]
    @test result.x ≈ expected

    # Test derivative with ForwardDiff
    f(x) = SinhPenaltyFun(3.0)(x)
    df = ForwardDiff.derivative(f, 0.5)
    # Analytical derivative: p * cosh(p*x) / sinh(p)
    expected_df = 3.0 * cosh(3.0 * 0.5) / sinh(3.0)
    @test df ≈ expected_df

    # Test copy and setpenalty!
    sp_copy = copy(sp)
    @test sp_copy.p == sp.p
    setpenalty!(sp, 2.0)
    @test sp.p == 2.0
end

@testset "HeavisideProjectionFun" begin
    # Test construction
    hp = HeavisideProjectionFun(5.0)
    @test hp.β == 5.0

    # Test projection function
    x = 0.5
    # heaviside_proj = 1 - exp(-β*x) + x*exp(-β)
    expected = 1 - exp(-5.0 * x) + x * exp(-5.0)
    @test hp(x) ≈ expected

    # Test with PseudoDensities
    x_pd = PseudoDensities([0.1, 0.5, 0.9])
    result = hp(x_pd)
    @test result.x ≈ [hp(0.1), hp(0.5), hp(0.9)]

    # Test with AbstractArray
    x_arr = [0.1, 0.5, 0.9]
    result_arr = hp(x_arr)
    @test result_arr ≈ [hp(0.1), hp(0.5), hp(0.9)]

    # Test derivative with ForwardDiff
    f(x) = HeavisideProjectionFun(5.0)(x)
    df = ForwardDiff.derivative(f, 0.5)
    # At x = 0.5, derivative should be relatively large
    @test df > 0.0

    # Test at boundaries
    @test hp(0.0) < 0.01  # Should be close to 0
    @test hp(1.0) > 0.99  # Should be close to 1

    # Test copy
    hp_copy = copy(hp)
    @test hp_copy.β == hp.β

    # Test with different β values
    hp2 = HeavisideProjectionFun(3.0)
    @test hp2.β == 3.0
    @test hp2(0.5) ≈ 1 - exp(-3.0 * 0.5) + 0.5 * exp(-3.0)
end

@testset "SigmoidProjectionFun" begin
    # Test construction
    sp = SigmoidProjectionFun(4.0)
    @test sp.β == 4.0

    # Test projection function
    x = 0.5
    # sigmoid_proj = 1 / (1 + exp((β+1)*(-x+0.5)))
    expected = 1.0 / (1.0 + exp((4.0 + 1) * (-x + 0.5)))
    @test sp(x) ≈ expected

    # Test with PseudoDensities
    x_pd = PseudoDensities([0.1, 0.5, 0.9])
    result = sp(x_pd)
    @test result.x ≈ [sp(0.1), sp(0.5), sp(0.9)]

    # Test with AbstractArray
    x_arr = [0.2, 0.5, 0.8]
    result_arr = sp(x_arr)
    @test result_arr ≈ [sp(0.2), sp(0.5), sp(0.8)]

    # Test derivative with ForwardDiff
    f(x) = SigmoidProjectionFun(4.0)(x)
    df = ForwardDiff.derivative(f, 0.5)
    # Just verify derivative is positive and finite
    @test df > 0.0
    @test isfinite(df)

    # Test at boundaries (with β=4, sigmoid doesn't saturate completely)
    @test sp(0.0) < 0.1  # Should be relatively small
    @test sp(1.0) > 0.9  # Should be relatively large

    # Test copy
    sp_copy = copy(sp)
    @test sp_copy.β == sp.β

    # Test with different β values
    sp2 = SigmoidProjectionFun(2.0)
    @test sp2.β == 2.0
    @test sp2(0.5) ≈ 1 / (1 + exp((2.0 + 1) * (-0.5 + 0.5)))
end

@testset "ProjectedPenaltyFun" begin
    # Test construction
    pp = PowerPenaltyFun(3.0)
    proj = HeavisideProjectionFun(5.0)
    pp_proj = ProjectedPenaltyFun(pp, proj)

    @test pp_proj.penalty == pp
    @test pp_proj.proj == proj

    # Test application: penalty(proj(x))
    x = 0.5
    expected = pp(proj(x))
    @test pp_proj(x) ≈ expected

    # Test with PseudoDensities
    x_pd = PseudoDensities([0.1, 0.5, 0.9])
    result = pp_proj(x_pd)
    expected_values = [pp(proj(0.1)), pp(proj(0.5)), pp(proj(0.9))]
    @test result.x ≈ expected_values

    # Test property forwarding
    @test pp_proj.p == 3.0  # Forwarded from PowerPenaltyFun

    # Test copy
    pp_proj_copy = copy(pp_proj)
    @test pp_proj_copy.p == pp_proj.p
    @test pp_proj_copy.proj.β == proj.β

    # Test setpenalty!
    setpenalty!(pp_proj, 4.0)
    @test pp_proj.p == 4.0

    # Test with different penalty/projection combinations
    rp = RationalPenaltyFun(2.0)
    sp = SigmoidProjectionFun(3.0)
    rp_sp = ProjectedPenaltyFun(rp, sp)

    x = PseudoDensities([0.2, 0.6, 0.8])
    result = rp_sp(x)
    expected = [rp(sp(0.2)), rp(sp(0.6)), rp(sp(0.8))]
    @test result.x ≈ expected

    # Test gradient
    f(x) = ProjectedPenaltyFun(PowerPenaltyFun(2.0), HeavisideProjectionFun(3.0))(x)
    g = Zygote.gradient(f, 0.5)[1]
    @test g isa Real
end

using TopOpt.Utilities: get_ρ, get_ρ_dρ, density

@testset "get_ρ - penalized density computation" begin
    # Note: TopOpt.PENALTY_BEFORE_INTERPOLATION is a compile-time preference.
    # The tests below verify the function behaves correctly for the current configuration.
    # To test the other mode, restart Julia with the preference changed.
    @info "Testing get_ρ with TopOpt.PENALTY_BEFORE_INTERPOLATION = $(TopOpt.PENALTY_BEFORE_INTERPOLATION)"

    # Test with PowerPenaltyFun
    @testset "PowerPenaltyFun" begin
        penalty = PowerPenaltyFun(3.0)
        xmin = 0.001

        # Test basic computation at x_e = 0.5
        x_e = 0.5
        result = get_ρ(x_e, penalty, xmin)

        # Manual computation based on current mode
        if TopOpt.PENALTY_BEFORE_INTERPOLATION
            # density(penalty(x_e), xmin)
            expected = density(penalty(x_e), xmin)
        else
            # penalty(density(x_e, xmin))
            expected = penalty(density(x_e, xmin))
        end
        @test result ≈ expected

        # Test edge case: x_e = 0.0
        result_0 = get_ρ(0.0, penalty, xmin)
        if TopOpt.PENALTY_BEFORE_INTERPOLATION
            expected_0 = density(penalty(0.0), xmin)
        else
            expected_0 = penalty(density(0.0, xmin))
        end
        @test result_0 ≈ expected_0

        # Test edge case: x_e = 1.0
        result_1 = get_ρ(1.0, penalty, xmin)
        if TopOpt.PENALTY_BEFORE_INTERPOLATION
            expected_1 = density(penalty(1.0), xmin)
        else
            expected_1 = penalty(density(1.0, xmin))
        end
        @test result_1 ≈ expected_1

        # Test with different xmin values
        for xmin_test in [0.0, 0.001, 0.01, 0.1]
            result_xmin = get_ρ(0.5, penalty, xmin_test)
            if TopOpt.PENALTY_BEFORE_INTERPOLATION
                expected_xmin = density(penalty(0.5), xmin_test)
            else
                expected_xmin = penalty(density(0.5, xmin_test))
            end
            @test result_xmin ≈ expected_xmin
        end

        # Test with different penalty values
        for p in [1.0, 2.0, 3.0, 5.0]
            penalty_p = PowerPenaltyFun(p)
            result_p = get_ρ(0.5, penalty_p, xmin)
            if TopOpt.PENALTY_BEFORE_INTERPOLATION
                expected_p = density(penalty_p(0.5), xmin)
            else
                expected_p = penalty_p(density(0.5, xmin))
            end
            @test result_p ≈ expected_p
        end
    end

    # Test with RationalPenaltyFun
    @testset "RationalPenaltyFun" begin
        penalty = RationalPenaltyFun(3.0)
        xmin = 0.001

        x_e = 0.5
        result = get_ρ(x_e, penalty, xmin)

        if TopOpt.PENALTY_BEFORE_INTERPOLATION
            expected = density(penalty(x_e), xmin)
        else
            expected = penalty(density(x_e, xmin))
        end
        @test result ≈ expected

        # Test edge cases
        @test get_ρ(0.0, penalty, xmin) ≈ (
            if TopOpt.PENALTY_BEFORE_INTERPOLATION
                density(penalty(0.0), xmin)
            else
                penalty(density(0.0, xmin))
            end
        )
        @test get_ρ(1.0, penalty, xmin) ≈ (
            if TopOpt.PENALTY_BEFORE_INTERPOLATION
                density(penalty(1.0), xmin)
            else
                penalty(density(1.0, xmin))
            end
        )
    end

    # Test with SinhPenaltyFun
    @testset "SinhPenaltyFun" begin
        penalty = SinhPenaltyFun(3.0)
        xmin = 0.001

        x_e = 0.5
        result = get_ρ(x_e, penalty, xmin)

        if TopOpt.PENALTY_BEFORE_INTERPOLATION
            expected = density(penalty(x_e), xmin)
        else
            expected = penalty(density(x_e, xmin))
        end
        @test result ≈ expected

        # Test edge cases
        @test get_ρ(0.0, penalty, xmin) ≈ (
            if TopOpt.PENALTY_BEFORE_INTERPOLATION
                density(penalty(0.0), xmin)
            else
                penalty(density(0.0, xmin))
            end
        )
        @test get_ρ(1.0, penalty, xmin) ≈ (
            if TopOpt.PENALTY_BEFORE_INTERPOLATION
                density(penalty(1.0), xmin)
            else
                penalty(density(1.0, xmin))
            end
        )
    end

    # Test with ProjectedPenaltyFun
    @testset "ProjectedPenaltyFun" begin
        base_penalty = PowerPenaltyFun(3.0)
        proj = HeavisideProjectionFun(5.0)
        penalty = ProjectedPenaltyFun(base_penalty, proj)
        xmin = 0.001

        x_e = 0.5
        result = get_ρ(x_e, penalty, xmin)

        if TopOpt.PENALTY_BEFORE_INTERPOLATION
            expected = density(penalty(x_e), xmin)
        else
            expected = penalty(density(x_e, xmin))
        end
        @test result ≈ expected

        # Test with different base penalties
        rp_base = RationalPenaltyFun(2.0)
        rp_proj = ProjectedPenaltyFun(rp_base, proj)
        result_rp = get_ρ(0.5, rp_proj, xmin)
        if TopOpt.PENALTY_BEFORE_INTERPOLATION
            expected_rp = density(rp_proj(0.5), xmin)
        else
            expected_rp = rp_proj(density(0.5, xmin))
        end
        @test result_rp ≈ expected_rp
    end

    # Test output type
    @testset "Output type" begin
        penalty = PowerPenaltyFun(3.0)
        xmin = 0.001
        x_e = 0.5

        result = get_ρ(x_e, penalty, xmin)
        @test result isa Float64

        # Test with Float32
        penalty_f32 = PowerPenaltyFun(3.0f0)
        xmin_f32 = 0.001f0
        x_e_f32 = 0.5f0

        result_f32 = get_ρ(x_e_f32, penalty_f32, xmin_f32)
        @test result_f32 isa Float32
    end

    # Test mathematical properties
    @testset "Mathematical properties" begin
        penalty = PowerPenaltyFun(3.0)
        xmin = 0.001

        # For any valid input, result should be between xmin and penalty(1.0) (or vice versa)
        for x_e in [0.0, 0.25, 0.5, 0.75, 1.0]
            result = get_ρ(x_e, penalty, xmin)
            # Result should be in reasonable range
            @test result >= min(xmin, penalty(xmin))
            @test result <= max(penalty(1.0), 1.0)
        end

        # Test monotonicity: higher x_e should give higher result (for typical penalties)
        # Note: This may not hold for all penalty/projection combinations
        x1, x2 = 0.3, 0.7
        r1 = get_ρ(x1, penalty, xmin)
        r2 = get_ρ(x2, penalty, xmin)
        @test r1 < r2  # PowerPenaltyFun should preserve ordering
    end

    # Test consistency with manual computation
    @testset "Consistency with manual computation" begin
        penalty = PowerPenaltyFun(2.0)
        xmin = 0.01
        x_e = 0.6

        ρ_computed = get_ρ(x_e, penalty, xmin)

        # Manual step-by-step computation
        if TopOpt.PENALTY_BEFORE_INTERPOLATION
            # First apply penalty, then density interpolation
            penalized = penalty(x_e)  # x_e^p
            ρ_manual = density(penalized, xmin)  # penalized * (1 - xmin) + xmin
        else
            # First apply density interpolation, then penalty
            interpolated = density(x_e, xmin)  # x_e * (1 - xmin) + xmin
            ρ_manual = penalty(interpolated)  # interpolated^p
        end

        @test ρ_computed ≈ ρ_manual
    end
end

@testset "get_ρ_dρ - penalized density with derivative" begin
    @info "Testing get_ρ_dρ with TopOpt.PENALTY_BEFORE_INTERPOLATION = $(TopOpt.PENALTY_BEFORE_INTERPOLATION)"

    @testset "PowerPenaltyFun derivatives" begin
        penalty = PowerPenaltyFun(3.0)
        xmin = 0.001

        # Test at x_e = 0.5
        x_e = 0.5
        ρ_val, dρ = get_ρ_dρ(x_e, penalty, xmin)

        # Verify the value matches get_ρ
        @test ρ_val ≈ get_ρ(x_e, penalty, xmin)

        # Verify derivative using finite differences
        ε = 1e-8
        ρ_plus = get_ρ(x_e + ε, penalty, xmin)
        ρ_minus = get_ρ(x_e - ε, penalty, xmin)
        fd_derivative = (ρ_plus - ρ_minus) / (2 * ε)

        @test dρ ≈ fd_derivative rtol = 1e-5

        # Test at other points
        for x_test in [0.1, 0.3, 0.7, 0.9]
            ρ_val_t, dρ_t = get_ρ_dρ(x_test, penalty, xmin)

            ρ_plus_t = get_ρ(x_test + ε, penalty, xmin)
            ρ_minus_t = get_ρ(x_test - ε, penalty, xmin)
            fd_derivative_t = (ρ_plus_t - ρ_minus_t) / (2 * ε)

            @test dρ_t ≈ fd_derivative_t rtol = 1e-5
        end
    end

    @testset "RationalPenaltyFun derivatives" begin
        penalty = RationalPenaltyFun(3.0)
        xmin = 0.001

        x_e = 0.5
        ρ_val, dρ = get_ρ_dρ(x_e, penalty, xmin)

        @test ρ_val ≈ get_ρ(x_e, penalty, xmin)

        ε = 1e-8
        ρ_plus = get_ρ(x_e + ε, penalty, xmin)
        ρ_minus = get_ρ(x_e - ε, penalty, xmin)
        fd_derivative = (ρ_plus - ρ_minus) / (2 * ε)

        @test dρ ≈ fd_derivative rtol = 1e-5
    end

    @testset "SinhPenaltyFun derivatives" begin
        penalty = SinhPenaltyFun(3.0)
        xmin = 0.001

        x_e = 0.5
        ρ_val, dρ = get_ρ_dρ(x_e, penalty, xmin)

        @test ρ_val ≈ get_ρ(x_e, penalty, xmin)

        ε = 1e-8
        ρ_plus = get_ρ(x_e + ε, penalty, xmin)
        ρ_minus = get_ρ(x_e - ε, penalty, xmin)
        fd_derivative = (ρ_plus - ρ_minus) / (2 * ε)

        @test dρ ≈ fd_derivative rtol = 1e-5
    end

    @testset "ProjectedPenaltyFun derivatives" begin
        base_penalty = PowerPenaltyFun(3.0)
        proj = HeavisideProjectionFun(5.0)
        penalty = ProjectedPenaltyFun(base_penalty, proj)
        xmin = 0.001

        x_e = 0.5
        ρ_val, dρ = get_ρ_dρ(x_e, penalty, xmin)

        @test ρ_val ≈ get_ρ(x_e, penalty, xmin)

        ε = 1e-8
        ρ_plus = get_ρ(x_e + ε, penalty, xmin)
        ρ_minus = get_ρ(x_e - ε, penalty, xmin)
        fd_derivative = (ρ_plus - ρ_minus) / (2 * ε)

        @test dρ ≈ fd_derivative rtol = 1e-5
    end

    @testset "Edge case derivatives" begin
        penalty = PowerPenaltyFun(3.0)
        xmin = 0.001

        # Test at boundaries
        for x_e in [0.0, 1.0]
            ρ_val, dρ = get_ρ_dρ(x_e, penalty, xmin)
            @test ρ_val ≈ get_ρ(x_e, penalty, xmin)
            @test isfinite(dρ)
        end

        # Test with xmin = 0.0
        ρ_val, dρ = get_ρ_dρ(0.5, penalty, 0.0)
        @test ρ_val ≈ get_ρ(0.5, penalty, 0.0)
        @test isfinite(dρ)
    end
end

@testset "getprevpenalty" begin
    # Create a simple problem for testing
    nels = (2, 2)
    sizes = (1.0, 1.0)
    E = 1.0
    ν = 0.3
    force = 1.0

    problem = PointLoadCantilever(nels, sizes, E, ν, force)

    @testset "Initial state - prev_penalty equals penalty" begin
        # Test with DirectSolver
        solver = FEASolver(DirectSolver, problem)
        # Compare p values, not struct equality (they are different objects)
        @test getprevpenalty(solver).p == getpenalty(solver).p
        @test getprevpenalty(solver) isa PowerPenaltyFun

        # Test with CGAssemblySolver
        solver_cg = FEASolver(CGAssemblySolver, problem)
        @test getprevpenalty(solver_cg).p == getpenalty(solver_cg).p

        # Test with CGMatrixFreeSolver
        solver_mf = FEASolver(CGMatrixFreeSolver, problem)
        @test getprevpenalty(solver_mf).p == getpenalty(solver_mf).p
    end

    @testset "After setpenalty! with number - prev_penalty stores old value" begin
        solver = FEASolver(DirectSolver, problem)

        # Get initial penalty
        initial_penalty = getpenalty(solver)
        initial_p = initial_penalty.p

        # Set new penalty value
        new_p = 3.0
        setpenalty!(solver, new_p)

        # Check that prev_penalty stores the old value
        @test getprevpenalty(solver).p == initial_p
        @test getpenalty(solver).p == new_p
        @test getprevpenalty(solver) != getpenalty(solver)
    end

    @testset "After setpenalty! with AbstractPenalty - prev_penalty stores old penalty object" begin
        solver = FEASolver(DirectSolver, problem)

        # Store reference to initial penalty
        old_penalty = getpenalty(solver)
        old_p = old_penalty.p

        # Create and set a new penalty object
        new_penalty = PowerPenaltyFun(5.0)
        setpenalty!(solver, new_penalty)

        # prev_penalty should be a copy of the old penalty, not the same object
        prev = getprevpenalty(solver)
        @test prev.p == old_p
        @test getpenalty(solver) == new_penalty
        @test getpenalty(solver) !== old_penalty  # Different object
    end

    @testset "Multiple consecutive setpenalty! calls" begin
        solver = FEASolver(DirectSolver, problem)

        # First update
        setpenalty!(solver, 2.0)
        prev_after_1 = getprevpenalty(solver).p
        curr_after_1 = getpenalty(solver).p

        @test prev_after_1 == 1.0  # Default PowerPenaltyFun has p=1
        @test curr_after_1 == 2.0

        # Second update
        setpenalty!(solver, 3.0)
        prev_after_2 = getprevpenalty(solver).p
        curr_after_2 = getpenalty(solver).p

        @test prev_after_2 == 2.0
        @test curr_after_2 == 3.0
    end

    @testset "Immutability - modifying current penalty doesn't affect previous" begin
        solver = FEASolver(DirectSolver, problem)

        # Set initial penalty
        setpenalty!(solver, 2.0)

        # Store reference to prev_penalty
        prev_before = getprevpenalty(solver)
        prev_p_before = prev_before.p

        # Modify current penalty directly
        getpenalty(solver).p = 99.0

        # prev_penalty should be unchanged
        @test getprevpenalty(solver).p == prev_p_before
    end

    @testset "Different penalty types" begin
        # Test with RationalPenaltyFun
        rp = RationalPenaltyFun(2.0)
        solver = FEASolver(DirectSolver, problem; penalty=rp)

        @test getprevpenalty(solver) isa RationalPenaltyFun
        @test getprevpenalty(solver).p == 2.0

        setpenalty!(solver, 3.0)
        @test getprevpenalty(solver).p == 2.0
        @test getpenalty(solver).p == 3.0

        # Test with SinhPenaltyFun
        sp = SinhPenaltyFun(1.5)
        solver2 = FEASolver(DirectSolver, problem; penalty=sp)

        @test getprevpenalty(solver2) isa SinhPenaltyFun
        setpenalty!(solver2, 2.5)
        @test getprevpenalty(solver2).p == 1.5
        @test getpenalty(solver2).p == 2.5

        # Test with ProjectedPenaltyFun
        pp = ProjectedPenaltyFun(PowerPenaltyFun(2.0), HeavisideProjectionFun(5.0))
        solver3 = FEASolver(DirectSolver, problem; penalty=pp)

        @test getprevpenalty(solver3) isa ProjectedPenaltyFun
        @test getprevpenalty(solver3).p == 2.0

        setpenalty!(solver3, 4.0)
        @test getprevpenalty(solver3).p == 2.0
        @test getpenalty(solver3).p == 4.0
    end

    @testset "Custom prev_penalty initialization" begin
        # Create solver with custom prev_penalty
        custom_prev = PowerPenaltyFun(5.0)
        solver = FEASolver(DirectSolver, problem; prev_penalty=custom_prev)

        @test getprevpenalty(solver).p == 5.0
        # After initialization with custom prev_penalty, it should be different from current
        @test getprevpenalty(solver) != getpenalty(solver)
    end

    @testset "Different physics types" begin
        # LinearElasticity (default from problem type)
        solver_struct = FEASolver(DirectSolver, problem)
        @test getprevpenalty(solver_struct).p == getpenalty(solver_struct).p

        # HeatTransfer (explicit physics type)
        solver_heat = FEASolver(HeatTransfer, DirectSolver, problem)
        @test getprevpenalty(solver_heat).p == getpenalty(solver_heat).p

        # Test setpenalty! with HeatTransfer
        setpenalty!(solver_heat, 2.0)
        @test getprevpenalty(solver_heat).p == 1.0
        @test getpenalty(solver_heat).p == 2.0
    end
end

struct _AuditPenaltyFun <: TopOpt.Utilities.AbstractPenalty{Float64} end
(::_AuditPenaltyFun)(x::Real) = x^2
struct _AuditProjectionFun <: TopOpt.Utilities.AbstractProjection end
(::_AuditProjectionFun)(x::Real) = x + x^2
struct _AuditImmutablePenalty{T} <: TopOpt.Utilities.AbstractPenalty{T}
    p::T
end

@testset "Penalty and projection branch coverage" begin
    using TopOpt.Utilities:
        get_ρ,
        get_ρ_dρ,
        density,
        _penalty_value_and_derivative,
        _projection_value_and_derivative,
        _restore_fields!,
        _restore_penalty!

    @testset "Mutable property setters and copy" begin
        sp = SinhPenaltyFun(2.0)
        @test sp.p == 2.0
        @test sp(0.5) ≈ sinh(1.0) / sinh(2.0)
        sp.p = 3.0
        @test sp.p == 3.0
        @test sp.inv_sinh_p ≈ inv(sinh(3.0))
        @test sp(0.5) ≈ sinh(1.5) / sinh(3.0)
        sp.inv_sinh_p = 0.25
        @test sp.inv_sinh_p == 0.25
        @test sp(0.0) == 0.0
        sp.p = 2.5
        @test sp.p == 2.5 && sp.inv_sinh_p ≈ inv(sinh(2.5))
        sp.inv_sinh_p = 0.25
        @test sp.inv_sinh_p == 0.25
        @test_throws ArgumentError setproperty!(sp, :unknown, 1.0)
        sp_copy = copy(sp)
        @test sp_copy isa SinhPenaltyFun
        @test sp_copy.p == 2.5
        @test sp_copy !== sp
        @test_throws ArgumentError SinhPenaltyFun{Float64}(0.0)
        @test_throws ArgumentError SinhPenaltyFun(0.0)

        hp = HeavisideProjectionFun(5.0)
        @test hp.e ≈ exp(-5.0)
        hp.β = 2.0
        @test hp.β == 2.0
        @test hp.e ≈ exp(-2.0)
        hp.e = 0.1
        @test hp.e == 0.1
        @test_throws ArgumentError setproperty!(hp, :unknown, 1.0)
        hp_copy = copy(hp)
        @test hp_copy isa HeavisideProjectionFun
        @test hp_copy.β == 2.0 && hp_copy !== hp

        sg = SigmoidProjectionFun(4.0)
        @test sg.slope == 5.0
        sg.β = 1.0
        @test sg.β == 1.0
        @test sg.slope == 2.0
        sg.slope = 3.0
        @test sg.slope == 3.0
        @test_throws ArgumentError setproperty!(sg, :unknown, 1.0)
        sg_copy = copy(sg)
        @test sg_copy isa SigmoidProjectionFun
        @test sg_copy.β == 1.0 && sg_copy !== sg

        pp = ProjectedPenaltyFun(PowerPenaltyFun(2.0), HeavisideProjectionFun(4.0))
        pp_copy = copy(pp)
        @test pp_copy isa ProjectedPenaltyFun
        @test pp_copy.penalty !== pp.penalty
        @test pp_copy.proj !== pp.proj
        @test pp_copy.penalty.p == 2.0
        @test pp_copy.proj.β == 4.0
    end

    @testset "Analytic penalty and projection derivatives" begin
        x = 0.37
        for p in (
            PowerPenaltyFun(3.0),
            RationalPenaltyFun(2.0),
            SinhPenaltyFun(3.0),
            ProjectedPenaltyFun(PowerPenaltyFun(2.0), HeavisideProjectionFun(4.0)),
            ProjectedPenaltyFun(SinhPenaltyFun(2.0), SigmoidProjectionFun(4.0)),
        )
            val, dv = _penalty_value_and_derivative(p, x)
            @test val ≈ p(x)
            @test dv ≈ ForwardDiff.derivative(p, x) rtol = 1e-10
            # Mixed Float32/Float64 inputs promote to Float64.
            val32, dv32 = _penalty_value_and_derivative(p, 0.37f0)
            @test val32 isa Float64
            @test dv32 isa Float64
            @test isfinite(val32) && isfinite(dv32)
        end
        p32 = PowerPenaltyFun{Float32}(3.0f0)
        v32, d32 = _penalty_value_and_derivative(p32, 0.37f0)
        @test v32 isa Float32 && d32 isa Float32
        for proj in (HeavisideProjectionFun(4.0), SigmoidProjectionFun(4.0))
            val, dv = _projection_value_and_derivative(proj, x)
            @test val ≈ proj(x)
            @test dv ≈ ForwardDiff.derivative(proj, x) rtol = 1e-10
        end
        # Fallback methods use ForwardDiff on custom penalty/projection types.
        val, dv = _penalty_value_and_derivative(_AuditPenaltyFun(), x)
        @test val ≈ x^2
        @test dv ≈ 2x
        val, dv = _projection_value_and_derivative(_AuditProjectionFun(), x)
        @test val ≈ x + x^2
        @test dv ≈ 1 + 2x
    end

    @testset "get_ρ and get_ρ_dρ consistency" begin
        xmin = 0.05
        for p in (
            PowerPenaltyFun(3.0),
            RationalPenaltyFun(2.0),
            SinhPenaltyFun(3.0),
            ProjectedPenaltyFun(PowerPenaltyFun(2.0), HeavisideProjectionFun(4.0)),
            ProjectedPenaltyFun(PowerPenaltyFun(2.0), SigmoidProjectionFun(4.0)),
        )
            for x in (0.2, 0.5, 0.85)
                rho, drho = get_ρ_dρ(x, p, xmin)
                @test rho ≈ get_ρ(x, p, xmin)
                h = 1e-6
                fd = (get_ρ(x + h, p, xmin) - get_ρ(x - h, p, xmin)) / (2h)
                @test drho ≈ fd rtol = 1e-5 atol = 1e-8
            end
        end
        # Mixed precision inputs promote consistently.
        rho32, drho32 = get_ρ_dρ(0.5f0, PowerPenaltyFun(3.0), 0.05f0)
        @test rho32 isa Float64 || rho32 isa Float32
        @test isfinite(rho32) && isfinite(drho32)
        @test get_ρ(0.5, PowerPenaltyFun(3.0), 0.05) ≈ (
            if TopOpt.PENALTY_BEFORE_INTERPOLATION
                density(PowerPenaltyFun(3.0)(0.5), 0.05)
            else
                PowerPenaltyFun(3.0)(density(0.5, 0.05))
            end
        )
    end

    @testset "_restore_penalty! and _restore_fields!" begin
        dst = PowerPenaltyFun(1.0)
        src = PowerPenaltyFun(4.0)
        @test _restore_penalty!(dst, src) === dst
        @test dst.p == 4.0
        @test dst !== src

        dst_s = SinhPenaltyFun(1.0)
        src_s = SinhPenaltyFun(3.0)
        @test _restore_fields!(dst_s, src_s) === dst_s
        @test dst_s.p == 3.0
        @test dst_s.inv_sinh_p ≈ inv(sinh(3.0))

        dst_h = HeavisideProjectionFun(1.0)
        src_h = HeavisideProjectionFun(5.0)
        @test _restore_fields!(dst_h, src_h) === dst_h
        @test dst_h.β == 5.0
        @test dst_h.e ≈ exp(-5.0)

        dst_sg = SigmoidProjectionFun(1.0)
        src_sg = SigmoidProjectionFun(5.0)
        @test _restore_fields!(dst_sg, src_sg) === dst_sg
        @test dst_sg.β == 5.0 && dst_sg.slope == 6.0

        dst_p = ProjectedPenaltyFun(PowerPenaltyFun(1.0), HeavisideProjectionFun(2.0))
        src_p = ProjectedPenaltyFun(PowerPenaltyFun(3.0), HeavisideProjectionFun(4.0))
        @test _restore_fields!(dst_p, src_p) === dst_p
        @test dst_p.penalty.p == 3.0
        @test dst_p.proj.β == 4.0 && dst_p.proj.e ≈ exp(-4.0)
        dst_p2 = ProjectedPenaltyFun(PowerPenaltyFun(1.0), HeavisideProjectionFun(2.0))
        src_p2 = ProjectedPenaltyFun(PowerPenaltyFun(3.0), SigmoidProjectionFun(4.0))
        @test_throws ArgumentError _restore_fields!(dst_p2, src_p2)

        @test_throws ArgumentError _restore_fields!(
            PowerPenaltyFun(1.0), RationalPenaltyFun(1.0)
        )
        imm = _AuditImmutablePenalty(2.0)
        @test _restore_fields!(imm, _AuditImmutablePenalty(2.0)) === imm
        @test_throws ArgumentError _restore_fields!(imm, _AuditImmutablePenalty(3.0))
    end
end

@testset "SinhPenaltyFun p=0 property guard" begin
    sp = SinhPenaltyFun(2.0)
    @test_throws ArgumentError (sp.p = 0.0)
    @test sp.p == 2.0
    @test sp.inv_sinh_p ≈ inv(sinh(2.0))
end
