using Test
using TopOpt
using LinearAlgebra
using ForwardDiff
using Zygote
using TopOpt.TopOptProblems: getplanestress
using TopOpt.Functions: DisplacementResult, StressTensorFun, von_mises

@testset "Plane stress and plane strain support" begin
    @testset "problem trait and constructors" begin
        p_ps = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
        p_pe = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
        @test getplanestress(p_ps)
        @test !getplanestress(p_pe)

        for make in (
            flag -> HalfMBB((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=flag),
            flag -> LBeam(
                Float64; length=4, height=4, upperslab=2, lowerslab=2, planestress=flag
            ),
            flag -> TieBeam(Float64; refine=1, planestress=flag),
        )
            @test getplanestress(make(true))
            @test !getplanestress(make(false))
        end
    end

    @testset "2D stiffness uses selected constitutive law" begin
        p_ps = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
        p_pe = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
        K_ps = Matrix(ElementFEAInfo(p_ps, 2).Kes[1])
        K_pe = Matrix(ElementFEAInfo(p_pe, 2).Kes[1])
        @test maximum(abs.(K_ps - K_pe)) > 1e-3

        # Both laws share the shear modulus and coincide when ν = 0.
        p0_ps = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.0, 1.0; planestress=true)
        p0_pe = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.0, 1.0)
        @test Matrix(ElementFEAInfo(p0_ps, 2).Kes[1]) ≈
            Matrix(ElementFEAInfo(p0_pe, 2).Kes[1]) atol = 1e-12
    end

    @testset "stress tensor plane stress versus plane strain" begin
        p_ps = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
        p_pe = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
        s_ps = FEASolver(DirectSolver, p_ps; xmin=0.0)
        s_pe = FEASolver(DirectSolver, p_pe; xmin=0.0)
        fill!(s_ps.vars, 1.0)
        fill!(s_pe.vars, 1.0)
        s_ps()
        s_pe()

        st_ps = StressTensorFun(s_ps)
        st_pe = StressTensorFun(s_pe)
        σ_ps = st_ps(DisplacementResult(copy(s_ps.u)))
        σ_pe = st_pe(DisplacementResult(copy(s_pe.u)))

        @test all(σ -> abs(σ[3, 3]) <= 1e-12, σ_ps)
        @test any(σ -> abs(σ[3, 3]) > 1e-6, σ_pe)
        for σ in σ_ps
            vm_plane_stress = sqrt(
                σ[1, 1]^2 - σ[1, 1] * σ[2, 2] + σ[2, 2]^2 + 3 * σ[1, 2]^2
            )
            @test von_mises(σ) ≈ vm_plane_stress atol = 1e-10
        end
    end

    @testset "plane-stress stress tensor rrule" begin
        p_ps = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
        solver = FEASolver(DirectSolver, p_ps; xmin=0.0)
        fill!(solver.vars, 1.0)
        solver()
        st = StressTensorFun(solver)
        # Use a nonzero field so ForwardDiff does not skip zero entries in the
        # stress-map dot products.
        u0 = randn(length(solver.u))
        Δstress = [randn(3, 3) for _ in 1:getncells(p_ps)]
        loss(u) = sum(
            sum(
                Δstress[i][r, c] * st(DisplacementResult(u))[i][r, c] for r in 1:3,
                c in 1:3
            ) for i in eachindex(Δstress)
        )
        g_zygote = Zygote.gradient(loss, u0)[1]
        g_fd = ForwardDiff.gradient(loss, u0)
        @test g_zygote ≈ g_fd rtol = 1e-8
    end
end
