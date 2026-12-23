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

@testset "Utilities audit fixes: cached constants and restore" begin
    SinhPenaltyFun = TopOpt.SinhPenaltyFun
    HeavisideProjectionFun = TopOpt.HeavisideProjectionFun
    SigmoidProjectionFun = TopOpt.SigmoidProjectionFun
    _restore_penalty! = TopOpt.Utilities._restore_penalty!
    s = SinhPenaltyFun(3.0)
    @test s.inv_sinh_p ≈ inv(sinh(3.0))
    @test s(0.4) ≈ sinh(3.0 * 0.4) / sinh(3.0)
    s.p = 2.0
    @test s.inv_sinh_p ≈ inv(sinh(2.0))
    @test s(0.4) ≈ sinh(2.0 * 0.4) / sinh(2.0)
    h = HeavisideProjectionFun(5.0)
    @test h.e ≈ exp(-5.0)
    @test h(0.3) ≈ 1 - exp(-5.0 * 0.3) + 0.3 * exp(-5.0)
    h.β = 2.0
    @test h.e ≈ exp(-2.0)
    @test h(0.3) ≈ 1 - exp(-2.0 * 0.3) + 0.3 * exp(-2.0)
    sg = SigmoidProjectionFun(4.0)
    @test sg.slope == 5.0
    sg.β = 1.0
    @test sg.slope == 2.0
    @test sg(0.25) ≈ 1 / (1 + exp(2.0 * (-0.25 + 0.5)))

    p = PowerPenaltyFun(3.0)
    snap = copy(p)
    p.p = 7.0
    @test _restore_penalty!(p, snap) === p
    @test p.p == 3.0
    pp = ProjectedPenaltyFun(PowerPenaltyFun(2.0), HeavisideProjectionFun(5.0))
    snap_pp = copy(pp)
    pp.p = 4.0
    pp.proj.β = 9.0
    _restore_penalty!(pp, snap_pp)
    @test pp.p == 2.0
    @test pp.proj.β == 5.0
    @test pp.proj.e ≈ exp(-5.0)
end

@testset "Utilities branch coverage: cached diagonals and PseudoDensities" begin
    RaggedArray = TopOpt.RaggedArray
    PseudoDensities = TopOpt.PseudoDensities
    ElementMatrix = TopOpt.TopOptProblems.ElementMatrix
    meandiag = TopOpt.Utilities.meandiag

    ra = RaggedArray(Vector{Vector{Float64}}([[1.0, 2.0], Float64[], [3.0]]))
    @test ra.offsets == [1, 3, 3, 4]
    @test ra.values == [1.0, 2.0, 3.0]
    @test ra[1] == [1.0, 2.0]
    @test isempty(ra[2])
    @test ra[3] == [3.0]

    # Stored meandiag branch on ElementMatrix and Symmetric wrappers.
    em = ElementMatrix([1.0 0.5; 0.5 2.0], trues(2))
    @test sumdiag(em) ≈ 3.0
    @test meandiag(em) ≈ 1.5
    @test sumdiag(Symmetric(em)) ≈ 3.0
    @test meandiag(Symmetric(em)) ≈ 1.5
    Kdense = [1.0 2.0; 3.0 4.0]
    @test sumdiag(Kdense) ≈ 5.0
    @test meandiag(Kdense) ≈ 2.5
    @test meandiag(Symmetric(Kdense)) ≈ 2.5
    @test meandiag(Matrix{Float32}(I, 2, 2)) ≈ 1.0f0

    # PseudoDensities accessors and similar helpers.
    pd = PseudoDensities([1.0, 2.0, 3.0])
    @test length(pd) == 3
    @test size(pd) == (3,)
    @test axes(pd) == (Base.OneTo(3),)
    @test axes(pd, 1) == Base.OneTo(3)
    @test sum(pd) == 6.0
    @test pd[1] == 1.0
    @test pd[CartesianIndex(2)] == 2.0
    @test Base.IndexStyle(typeof(pd)) === Base.IndexStyle(Vector{Float64})
    @test TopOpt._similar_dims_to_ints((Base.OneTo(3), 2)) == (3, 2)
    s = similar(typeof(pd), Float32, (2, 2))
    @test s isa PseudoDensities
    @test eltype(s) == Float32
    @test size(s) == (2, 2)
    @test similar(typeof(pd), (2, 3)) isa PseudoDensities
    pv = PseudoDensities(view(ones(4), 1:3))
    sv = similar(typeof(pv), (2, 2))
    @test size(sv) == (2, 2)
    # Non-Array storage falls back to a dense Array on similar.
    @test TopOpt._similar_pseudo_storage(Vector{Float32}, Float64, (2, 2)) isa
        Matrix{Float64}
    # Broadcasting similar path and index-style dispatch.
    bd = PseudoDensities{true,false,false}([1.0, 2.0])
    bc = Base.broadcasted(+, pd, 1.0)
    sb = similar(bc, Float64)
    @test sb isa PseudoDensities
    @test size(sb) == (3,)
    @test bd isa PseudoDensities
end
