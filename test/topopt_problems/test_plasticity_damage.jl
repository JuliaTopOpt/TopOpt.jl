using Test
using LinearAlgebra
using TopOpt
using TopOpt.TopOptProblems:
    HyperelasticDamage,
    J2DeformationPlasticity,
    first_piola_stress,
    material_tangent,
    strain_energy_density,
    stress_measure,
    truss_axial_force_scalar

function _material_fd_tangent(model, F; h=1e-6)
    n = length(F)
    A = zeros(eltype(F), n, n)
    for j in 1:n
        Fp = copy(F)
        Fm = copy(F)
        Fp[j] += h
        Fm[j] -= h
        A[:, j] = vec(first_piola_stress(model, Fp) - first_piola_stress(model, Fm)) / (2h)
    end
    return A
end

@testset "J2 deformation plasticity" begin
    E, ν = 1.3, 0.3
    G = E / (2 * (1 + ν))
    K = E / (3 * (1 - 2ν))

    @testset "Constructor validation" begin
        @test_throws "E must be positive" J2DeformationPlasticity(0.0, 0.3, 1.0)
        @test_throws "ν must satisfy" J2DeformationPlasticity(1.0, 0.5, 1.0)
        @test_throws "ν must satisfy" J2DeformationPlasticity(1.0, -1.0, 1.0)
        @test_throws "yield_stress must be positive" J2DeformationPlasticity(1.0, 0.3, 0.0)
        @test_throws "hardening_modulus must be nonnegative" J2DeformationPlasticity(
            1.0, 0.3, 1.0; hardening_modulus=-0.1
        )
        @test_throws "E must be positive" J2DeformationPlasticity(
            E=NaN, ν=0.3, yield_stress=1.0
        )
        m = J2DeformationPlasticity(E=E, ν=ν, yield_stress=0.1, hardening_modulus=0.2)
        @test m.G ≈ G
        @test m.K ≈ K
        @test m.yield_stress == 0.1
        @test m.hardening_modulus == 0.2
    end

    @testset "Elastic limit equals St. Venant-Kirchhoff" begin
        model = J2DeformationPlasticity(E, ν, 1e6; hardening_modulus=2.5)
        stvk = StVenantKirchhoff(E, ν)
        for F in
            ([1.05 0.02; -0.01 0.98], [1.1 0.03 -0.01; 0.02 0.97 0.01; -0.01 0.02 1.04])
            @test strain_energy_density(model, F) ≈ strain_energy_density(stvk, F) rtol =
                1e-12 atol = 1e-14
            @test first_piola_stress(model, F) ≈ first_piola_stress(stvk, F) rtol = 1e-12 atol =
                1e-14
            @test material_tangent(model, F) ≈ material_tangent(stvk, F) rtol = 1e-11 atol =
                1e-13
        end
    end

    @testset "Yield, hardening, and consistent tangent" begin
        model = J2DeformationPlasticity(E, ν, 0.05; hardening_modulus=0.2)
        softer = J2DeformationPlasticity(E, ν, 0.05; hardening_modulus=0.0)
        stiffer = J2DeformationPlasticity(E, ν, 0.05; hardening_modulus=1.0)
        elastic = J2DeformationPlasticity(E, ν, 1e6)
        F = [1.05 0.06; 0.02 0.95]
        P = first_piola_stress(model, F)
        P_elastic = first_piola_stress(elastic, F)
        @test abs(P[1, 1] - P[2, 2]) < abs(P_elastic[1, 1] - P_elastic[2, 2])
        @test abs((
            first_piola_stress(stiffer, F)[1, 1] - first_piola_stress(stiffer, F)[2, 2]
        )) > abs((
            first_piola_stress(softer, F)[1, 1] - first_piola_stress(softer, F)[2, 2]
        ))

        for (name, state) in (
            ("elastic", [1.001 0.0; 0.0 1.0]),
            ("yielded", F),
            ("yielded 3D", [1.04 0.02 -0.01; 0.01 0.98 0.015; -0.02 0.01 1.02]),
        )
            A = material_tangent(model, state)
            @test norm(A - transpose(A)) < 1e-10 * norm(A)
            @test A ≈ _material_fd_tangent(model, state) rtol = 1e-5 atol = 1e-7
            @test all(isfinite, A)
            @test name isa String
        end
        # The energy is recoverable from the first Piola stress.
        F2 = [1.02 0.015; -0.01 0.99]
        h = 1e-6
        W_ref = strain_energy_density(model, F2)
        dF = [0.01 0.02; -0.015 0.005]
        dW_fd =
            (
                strain_energy_density(model, F2 .+ h .* dF) -
                strain_energy_density(model, F2 .- h .* dF)
            ) / (2h)
        @test dW_fd ≈ dot(first_piola_stress(model, F2), dF) rtol = 1e-6
        @test isfinite(W_ref)
        @test strain_energy_density(model, Matrix{Float64}(I, 2, 2)) ≈ 0 atol = 1e-14
    end

    @testset "Plane-strain embedding and plane-stress wrapper" begin
        model = J2DeformationPlasticity(E, ν, 0.05; hardening_modulus=0.2)
        F2 = [1.04 0.02; 0.01 0.98]
        F3 = [F2 zeros(2, 1); zeros(1, 2) [1.0]]
        inds = [1, 2, 4, 5]
        @test strain_energy_density(model, F2) ≈ strain_energy_density(model, F3) rtol =
            1e-12
        @test first_piola_stress(model, F2) ≈ first_piola_stress(model, F3)[1:2, 1:2] rtol =
            1e-12
        @test material_tangent(model, F2) ≈ material_tangent(model, F3)[inds, inds] rtol =
            1e-11

        model_ps = PlaneStressHyperelastic(model)
        @test abs(stress_measure(model_ps, F2; measure=:piola)[3, 3]) < 1e-10
        @test norm(material_tangent(model_ps, F2) - _material_fd_tangent(model_ps, F2)) /
              norm(material_tangent(model_ps, F2)) < 1e-5
        for measure in (:piola, :cauchy, :pk2, :green_lagrange)
            @test all(isfinite, stress_measure(model_ps, F2; measure))
        end
        @test_throws "det(F) > 0" first_piola_stress(model, Diagonal([1.0, -1.0]))
        @test_throws "2D plane strain and 3D" first_piola_stress(model, ones(1, 1))
    end
end

@testset "Hyperelastic damage" begin
    E, ν = 1.3, 0.3
    base = StVenantKirchhoff(E, ν)
    model = HyperelasticDamage(base; critical_energy=0.05, max_damage=0.8)

    @testset "Constructor validation" begin
        @test_throws "critical_energy must be positive" HyperelasticDamage(
            base; critical_energy=0.0
        )
        @test_throws "critical_energy must be positive" HyperelasticDamage(base, NaN)
        @test_throws "max_damage must lie strictly" HyperelasticDamage(
            base; critical_energy=0.1, max_damage=0.0
        )
        @test_throws "max_damage must lie strictly" HyperelasticDamage(
            base; critical_energy=0.1, max_damage=1.0
        )
        @test_throws "TrussStVenantKirchhoff" HyperelasticDamage(
            TrussStVenantKirchhoff(1.0); critical_energy=0.1
        )
        @test_throws "wrap PlaneStressHyperelastic around the damaged model" HyperelasticDamage(
            PlaneStressHyperelastic(NeoHookean(0.5, 1.2)); critical_energy=0.1
        )
        m1 = HyperelasticDamage(base, 0.1; max_damage=0.5)
        @test m1.critical_energy == 0.1
        @test m1.max_damage == 0.5
        @test m1.model === base
    end

    @testset "Energy, stress, and consistent softening tangent" begin
        F0 = Matrix{Float64}(I, 2, 2)
        @test strain_energy_density(model, F0) ≈ 0 atol = 1e-14
        @test norm(first_piola_stress(model, F0)) ≈ 0 atol = 1e-14
        A0 = material_tangent(model, F0)
        @test A0 ≈ material_tangent(base, F0) rtol = 1e-12

        F = [1.06 0.02; -0.01 0.97]
        W0 = strain_energy_density(base, F)
        W = strain_energy_density(model, F)
        P0 = first_piola_stress(base, F)
        A0 = material_tangent(base, F)
        P = first_piola_stress(model, F)
        A = material_tangent(model, F)
        @test W0 > 0
        @test W < W0
        @test norm(P) < norm(P0)
        md = model.max_damage
        ce = model.critical_energy
        expo = exp(-W0 / ce)
        f = (1 - md) + md * expo
        dprime = md / ce * expo
        @test W ≈ (1 - md) * W0 + md * ce * (1 - expo) rtol = 1e-12
        @test P ≈ f .* P0 rtol = 1e-12
        expected_A = f .* A0 .- dprime .* (vec(P0) * transpose(vec(P0)))
        @test A ≈ expected_A rtol = 1e-12
        @test norm(A - transpose(A)) < 1e-10 * norm(A)
        @test A ≈ _material_fd_tangent(model, F) rtol = 1e-5 atol = 1e-7

        # The effective energy is the potential of the damaged stress.
        h = 1e-6
        dF = [0.02 -0.01; 0.015 0.01]
        dW_fd =
            (
                strain_energy_density(model, F .+ h .* dF) -
                strain_energy_density(model, F .- h .* dF)
            ) / (2h)
        @test dW_fd ≈ dot(P, dF) rtol = 1e-6
    end

    @testset "Composition with plane stress and stress measures" begin
        damage_then_ps = PlaneStressHyperelastic(
            HyperelasticDamage(NeoHookean(0.5, 1.2); critical_energy=0.1)
        )
        F = [1.05 0.02; -0.01 0.98]
        P = first_piola_stress(damage_then_ps, F)
        @test abs(stress_measure(damage_then_ps, F; measure=:piola)[3, 3]) < 1e-10
        @test all(isfinite, P)
        @test material_tangent(damage_then_ps, F) ≈ _material_fd_tangent(damage_then_ps, F) rtol =
            1e-5 atol = 1e-7
        for measure in (:piola, :cauchy, :pk2, :green_lagrange)
            @test all(isfinite, stress_measure(damage_then_ps, F; measure))
        end
        # A 3D continuum base can also drive the scalar 1D truss stress.
        bar = HyperelasticDamage(NeoHookean(0.5, 1.2); critical_energy=0.1)
        @test isfinite(truss_axial_force_scalar(bar, 1.05))
    end
end
