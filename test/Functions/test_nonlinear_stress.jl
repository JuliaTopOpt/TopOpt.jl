using Test
using TopOpt
using LinearAlgebra
using StaticArrays
using Zygote

function _nl_stress_fd(f, x; h=1e-6)
    g = zeros(length(x))
    for i in eachindex(x)
        xp = copy(x)
        xm = copy(x)
        xp[i] += h
        xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2h)
    end
    return g
end

function _nl_stress_setup(; model=StVenantKirchhoff(1.0, 0.3; planestress=true))
    p = PointLoadCantilever((2, 2), (0.5, 0.5), 1.0, 0.3, 1e-4; planestress=true)
    s = NonlinearFEASolver(
        p; model, load_steps=1, newton_tol=1e-10, penalty=PowerPenaltyFun(2.0), xmin=0.01
    )
    x = [0.55, 0.78, 0.62, 0.91]
    return p, s, x
end

@testset "Nonlinear continuum stress measures" begin
    @testset "stress_measure and tensor gradients" begin
        F = [1.08 0.04; -0.02 0.96]
        F3 = [F zeros(2, 1); zeros(1, 2) [1.0]]
        for model in (
            StVenantKirchhoff(1.0, 0.3),
            NeoHookean(0.5, 1.2),
            MooneyRivlin(0.4, 0.15, 1.2),
            Yeoh(0.4, 0.05, 0.01, 1.2),
            ArrudaBoyce(0.5, 2.5, 1.2),
        )
            P3 = first_piola_stress(model, F3)
            @test stress_measure(model, F; measure=:piola) ≈ P3 atol = 1e-12
            @test stress_measure(model, F; measure=:first_piola) ≈ P3 atol = 1e-12
            S = stress_measure(model, F; measure=:pk2)
            @test S ≈ F3 \ P3 atol = 1e-11
            E = stress_measure(model, F; measure=:green_lagrange)
            @test E ≈ (F3' * F3 - I) / 2 atol = 1e-12
            @test stress_measure(model, F; measure=:green) ≈ E atol = 1e-12
            σ = stress_measure(model, F; measure=:cauchy)
            @test σ ≈ (P3 * F3') / det(F3) atol = 1e-12
        end
        @test_throws "measure must be" stress_measure(
            NeoHookean(0.5, 1.2), F; measure=:unknown
        )
    end

    @testset "NonlinearStressTensorFun gradients" begin
        p, s, x = _nl_stress_setup()
        xd = PseudoDensities(x)
        W = [sin(i + 2j) for i in 1:3, j in 1:3]
        for measure in (:piola, :cauchy, :pk2, :green_lagrange)
            f = NonlinearStressTensorFun(s; measure)
            σs = f(xd)
            @test length(σs) == getncells(p)
            @test all(A -> size(A) == (3, 3) && all(isfinite, A), σs)
            if measure !== :piola
                @test all(A -> isapprox(A, transpose(A); atol=1e-10), σs)
            end
            objective = z -> sum(sum(W .* A) for A in f(PseudoDensities(z)))
            g = Zygote.gradient(objective, x)[1]
            @test g ≈ _nl_stress_fd(objective, x) rtol = 1e-5 atol = 1e-8
            @test all(isfinite, g)
        end
        @test_throws "continuum problems" NonlinearStressTensorFun(
            begin
                truss = TrussProblem(
                    Dict(1 => SVector(-1.0, 0.0), 2 => SVector(1.0, 0.0)),
                    Dict(1 => (1, 2)),
                    Dict(2 => SVector(0.0, -1.0)),
                    Dict(1 => SVector(true, true)),
                    TrussFEAMaterial(1.0, 0.3),
                    TrussFEACrossSec(1.0),
                )
                NonlinearFEASolver(truss)
            end,
        )
    end

    @testset "NonlinearVonMisesStressFun and p-norm constraints" begin
        p, s, x = _nl_stress_setup()
        xd = PseudoDensities(x)
        vm = NonlinearVonMisesStressFun(s; measure=:cauchy)
        vals = vm(xd)
        @test length(vals) == getncells(p)
        @test all(isfinite, vals)
        obj = z -> sum(vm(PseudoDensities(z)))
        g = Zygote.gradient(obj, x)[1]
        @test g ≈ _nl_stress_fd(obj, x) rtol = 1e-5 atol = 1e-8

        vm_relaxed = NonlinearVonMisesStressFun(s; measure=:cauchy, stress_exponent=0.5)
        @test vm_relaxed(xd) ≈ [0.01 + 0.99 * xi for xi in x] .^ 0.5 .* vals rtol = 1e-12
        obj_r = z -> sum(vm_relaxed(PseudoDensities(z)))
        gr = Zygote.gradient(obj_r, x)[1]
        @test gr ≈ _nl_stress_fd(obj_r, x) rtol = 1e-5 atol = 1e-8

        pn = NonlinearStressPNormFun(
            s; measure=:cauchy, p=4.0, weight_exponent=1.0, area_threshold=0.0
        )
        @test pn(xd) ≈ sum((x .* vals) .^ 4)^(1 / 4) rtol = 1e-12
        obj_pn = z -> pn(PseudoDensities(z))
        gpn = Zygote.gradient(obj_pn, x)[1]
        @test gpn ≈ _nl_stress_fd(obj_pn, x) rtol = 1e-5 atol = 1e-8

        pn_thresh = NonlinearStressPNormFun(
            s; measure=:cauchy, p=4.0, weight_exponent=0.5, area_threshold=0.6
        )
        obj_thresh = z -> pn_thresh(PseudoDensities(z))
        gthresh = Zygote.gradient(obj_thresh, x)[1]
        @test gthresh ≈ _nl_stress_fd(obj_thresh, x) rtol = 1e-5 atol = 1e-8
        @test_throws "p must be positive" NonlinearStressPNormFun(s; p=0.0)
        @test_throws "weight_exponent must be nonnegative" NonlinearStressPNormFun(
            s; weight_exponent=-1.0
        )
        @test_throws "area_threshold must be nonnegative" NonlinearStressPNormFun(
            s; area_threshold=-0.1
        )
    end

    @testset "Plane-stress nonlinear stress measure" begin
        model = PlaneStressHyperelastic(NeoHookean(0.5, 1.2))
        p, s, x = _nl_stress_setup(; model)
        f = NonlinearStressTensorFun(s; measure=:cauchy)
        σs = f(PseudoDensities(x))
        @test all(A -> abs(A[3, 3]) < 1e-8, σs)
        @test all(A -> all(isfinite, A), σs)
    end
end
