using TopOpt, Test, LinearAlgebra, FiniteDifferences
using TopOpt: PowerPenaltyFun
using TopOpt.Utilities: get_ρ, get_ρ_dρ, density, sumdiag, compliance, ProjectedPenaltyFun

module DebugHygieneAudit
using TopOpt.Utilities: @debug
const calls = Ref(0)
run_debug() = (@debug (calls[] += 1); nothing)
end

@testset "Utilities audit regressions" begin
    @testset "@debug macro hygiene" begin
        old = TopOpt.DEBUG[]
        try
            TopOpt.DEBUG[] = false
            DebugHygieneAudit.run_debug()
            @test DebugHygieneAudit.calls[] == 0
            TopOpt.DEBUG[] = true
            DebugHygieneAudit.run_debug()
            @test DebugHygieneAudit.calls[] == 1
        finally
            TopOpt.DEBUG[] = old
        end
    end

    @testset "sumdiag dynamic fallback" begin
        K = [1.0 2.0; 3.0 4.0]
        @test sumdiag(K) ≈ 5.0
        @test sumdiag(Symmetric(K)) ≈ 5.0
        @test sumdiag(Matrix{Float32}(I, 3, 3)) ≈ 3.0f0
    end

    @testset "compliance generic indexing" begin
        Ke = [2.0 1.0; 1.0 2.0]
        u = [0.0, 1.0, 2.0, 0.0]
        dofs = view([1, 2], :)
        @test compliance(Ke, u, dofs) ≈ 2.0
        dofs_sub = view([0, 2, 3, 0], 2:3)
        @test compliance(Ke, u, dofs_sub) ≈ 14.0
        @test_throws DimensionMismatch compliance(Ke, u, [1])
    end

    @testset "mixed precision get_ρ / get_ρ_dρ" begin
        for (xe, pen, xmin) in (
            (0.5, PowerPenaltyFun(3.0f0), 0.001),
            (0.5f0, PowerPenaltyFun(3.0), 0.001f0),
            (0.5, PowerPenaltyFun(3.0f0), 0.001f0),
        )
            ρ = get_ρ(xe, pen, xmin)
            @test ρ isa Real
            @test isfinite(ρ)
            ρ_ref = get_ρ(Float64(xe), PowerPenaltyFun(Float64(pen.p)), Float64(xmin))
            @test ρ ≈ ρ_ref rtol = 1e-6
            val, dρ = get_ρ_dρ(xe, pen, xmin)
            @test val ≈ ρ rtol = 1e-6
            h = 1e-5
            fd = (get_ρ(xe + h, pen, xmin) - get_ρ(xe - h, pen, xmin)) / (2h)
            @test dρ ≈ fd rtol = 1e-4 atol = 1e-6
            @test all(isfinite, (val, dρ))
        end
        @test get_ρ(0.5f0, PowerPenaltyFun(3.0f0), 0.001f0) isa Float32
        @test get_ρ(0.5, PowerPenaltyFun(3.0f0), 0.001f0) isa Float64
    end

    @testset "ProjectedPenaltyFun setpenalty! delegates and validates" begin
        pp = ProjectedPenaltyFun(PowerPenaltyFun(2.0), HeavisideProjectionFun(5.0))
        setpenalty!(pp, 3)
        @test pp.p == 3.0
        @test pp.penalty.p == 3.0
        @test_throws ArgumentError setpenalty!(pp, "bad")
        @test_throws ArgumentError setpenalty!(pp.penalty, "bad")
        @test_throws ArgumentError setpenalty!(PowerPenaltyFun(2.0), "bad")
    end
end
