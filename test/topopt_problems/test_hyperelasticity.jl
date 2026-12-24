using Test
using LinearAlgebra
using TopOpt

# Independent reference for the compressible St. Venant–Kirchhoff model
# (Bathe 1996, §6.5; Holzapfel 2000, §6.5). The test computes W, P, and the
# material tangent from the Green–Lagrange strain directly.
function _stvk_reference_W(F, λ, μ)
    C = transpose(F) * F
    E = (C - I) / 2
    return λ / 2 * tr(E)^2 + μ * tr(E * E)
end
function _stvk_reference_P(F, λ, μ)
    C = transpose(F) * F
    E = (C - I) / 2
    S = λ * tr(E) * I + 2μ * E
    return F * S
end
function _stvk_reference_A(F, λ, μ)
    dim = size(F, 1)
    C = transpose(F) * F
    E = (C - I) / 2
    S = λ * tr(E) * I + 2μ * E
    A = zeros(eltype(F), dim^2, dim^2)
    for k in 1:dim, L in 1:dim
        # ∂S/∂F_{kL} = λ F_{kL} I + μ (F L^T + F L?)
        # Using E_AB = (F_mA F_mB - δ_AB)/2:
        # ∂S_AB/∂F_kL = λ δ_AB F_kL + μ (F_kA? ...)
        # Explicitly: ∂S_AB/∂F_kL =
        #   λ δ_AB F_kL + μ (δ_AL F_kB + δ_BL F_kA)
        dS = zeros(eltype(F), dim, dim)
        for A_idx in 1:dim, B_idx in 1:dim
            δAB = A_idx == B_idx ? one(eltype(F)) : zero(eltype(F))
            δAL = A_idx == L ? one(eltype(F)) : zero(eltype(F))
            δBL = B_idx == L ? one(eltype(F)) : zero(eltype(F))
            dS[A_idx, B_idx] =
                λ * δAB * F[k, L] + μ * (δAL * F[k, B_idx] + δBL * F[k, A_idx])
        end
        for i in 1:dim, J in 1:dim
            row = (J - 1) * dim + i
            for A_idx in 1:dim
                A[row, (L - 1) * dim + k] += F[i, A_idx] * dS[A_idx, J]
            end
            if i == k
                A[row, (L - 1) * dim + k] += S[J, L]
            end
        end
    end
    return A
end

function _fd_jacobian(f, x; h=1e-6)
    y0 = f(x)
    if y0 isa Number
        J = zeros(typeof(y0), 1, length(x))
        for j in eachindex(x)
            xp = copy(x)
            xm = copy(x)
            xp[j] += h
            xm[j] -= h
            J[1, j] = (f(xp) - f(xm)) / (2h)
        end
        return J
    end
    J = zeros(eltype(y0), length(y0), length(x))
    for j in eachindex(x)
        xp = copy(x)
        xm = copy(x)
        xp[j] += h
        xm[j] -= h
        J[:, j] = (f(xp) - f(xm)) / (2h)
    end
    return J
end

function _model_list()
    E, ν = 1.3, 0.3
    λ = E * ν / ((1 + ν) * (1 - 2ν))
    μ = E / (2 * (1 + ν))
    return [
        (StVenantKirchhoff(E, ν), StVenantKirchhoff{Float64}(λ, μ), "StVK"),
        (NeoHookean(0.5, 1.2), NeoHookean(0.5, 1.2), "neo-Hookean"),
        (MooneyRivlin(0.4, 0.15, 1.2), MooneyRivlin(0.4, 0.15, 1.2), "Mooney–Rivlin"),
        (Yeoh(0.4, 0.05, 0.01, 1.2), Yeoh(0.4, 0.05, 0.01, 1.2), "Yeoh"),
        (ArrudaBoyce(0.5, 2.5, 1.2), ArrudaBoyce(0.5, 2.5, 1.2), "Arruda–Boyce"),
    ]
end

@testset "Hyperelastic constitutive models" begin
    @testset "Reference state and objectivity" begin
        F0 = Matrix{Float64}(I, 3, 3)
        θ = 0.37
        R = [
            cos(θ) -sin(θ) 0.0
            sin(θ) cos(θ) 0.0
            0.0 0.0 1.0
        ]
        F = [
            1.25 0.12 -0.05
            0.03 0.92 0.08
            -0.04 0.02 1.08
        ]
        for (model, _, name) in _model_list()
            @test strain_energy_density(model, F0) ≈ 0 rtol = 1e-12 atol = 1e-12
            @test norm(first_piola_stress(model, F0)) ≈ 0 atol = 1e-12
            A0 = material_tangent(model, F0)
            @test A0 ≈ transpose(A0) rtol = 1e-10 atol = 1e-12
            # At F = I the six in-plane/symmetric modes are positive, while the
            # three infinitesimal rigid-rotation modes have zero second variation.
            @test minimum(eigvals(Symmetric(A0))) >= -1e-10
            @test count(λ -> λ > 1e-8, eigvals(Symmetric(A0))) == 6
            # Material frame indifference (objectivity): W(RF) = W(F),
            # P(RF) = R P(F) for a rigid rotation R.
            @test strain_energy_density(model, R * F) ≈ strain_energy_density(model, F) rtol =
                1e-10
            @test first_piola_stress(model, R * F) ≈ R * first_piola_stress(model, F) rtol =
                1e-10 atol = 1e-11
            @test isfinite(strain_energy_density(model, F))
            @test name isa String
        end
    end

    @testset "St. Venant–Kirchhoff reference formulas" begin
        E, ν = 1.3, 0.3
        λ = E * ν / ((1 + ν) * (1 - 2ν))
        μ = E / (2 * (1 + ν))
        model = StVenantKirchhoff(E, ν)
        for F in (
            [1.4 0.0; 0.0 1.0],
            [1.05 0.2; -0.1 0.95],
            [0.8 0.1 0.0; 0.02 1.2 0.05; 0.0 -0.03 1.1],
        )
            dim = size(F, 1)
            F3 = dim == 2 ? [F zeros(2, 1); zeros(1, 2) [1.0]] : F
            @test strain_energy_density(model, F) ≈ _stvk_reference_W(F3, λ, μ) rtol = 1e-12
            @test first_piola_stress(model, F) ≈ _stvk_reference_P(F3, λ, μ)[1:dim, 1:dim] rtol =
                1e-11 atol = 1e-12
            Aref = _stvk_reference_A(F3, λ, μ)
            A = material_tangent(model, F)
            # The 2D plane-strain tangent is the in-plane block of the embedded 3D tangent.
            inds = [1, 2, 4, 5]
            Ablock = dim == 2 ? Aref[inds, inds] : Aref
            @test A ≈ Ablock rtol = 1e-10 atol = 1e-11
        end
        # Plane-stress in-plane Lamé constant differs from plane strain.
        model_ps = StVenantKirchhoff(E, ν; planestress=true)
        @test model_ps.λ ≈ E * ν / (1 - ν^2)
        @test model_ps.μ ≈ μ
        F = [1.1 0.0; 0.0 1.0]
        @test strain_energy_density(model_ps, F) != strain_energy_density(model, F)
        @test StVenantKirchhoff(E, ν, Val(:Eν)).λ ≈ λ
    end

    @testset "Stress is the first derivative of energy" begin
        F = [1.18 0.08 -0.02; 0.04 0.94 0.03; -0.01 0.02 1.07]
        T = eltype(F)
        v = vec(F)
        for (model, _, name) in _model_list()
            W = z -> strain_energy_density(model, reshape(z, 3, 3))
            P_fd = _fd_jacobian(W, v)[1, :]
            P = vec(first_piola_stress(model, F))
            @test P ≈ P_fd rtol = 1e-6 atol = 1e-7
            A_fd = _fd_jacobian(z -> vec(first_piola_stress(model, reshape(z, 3, 3))), v)
            A = material_tangent(model, F)
            @test A ≈ A_fd rtol = 1e-6 atol = 1e-7
            @test A ≈ transpose(A) rtol = 1e-10 atol = 1e-12
            @test isfinite(strain_energy_density(model, F))
            @test name isa String
        end
    end

    @testset "Closed-form energies of compressible models" begin
        F = [1.3 0.1 -0.05; 0.02 0.96 0.04; -0.03 0.01 1.12]
        C = transpose(F) * F
        J = det(F)
        I1bar = tr(C) * J^(-2 / 3)
        I2bar = 0.5 * (I1bar^2 - tr(C * C) * J^(-4 / 3))
        μ, κ = 0.5, 1.2
        @test strain_energy_density(NeoHookean(μ, κ), F) ≈
            μ / 2 * (I1bar - 3) + κ / 2 * (J - 1)^2 rtol = 1e-12
        C10, C01 = 0.4, 0.15
        @test strain_energy_density(MooneyRivlin(C10, C01, κ), F) ≈
            C10 * (I1bar - 3) + C01 * (I2bar - 3) + κ / 2 * (J - 1)^2 rtol = 1e-12
        C10y, C20y, C30y = 0.4, 0.05, 0.01
        @test strain_energy_density(Yeoh(C10y, C20y, C30y, κ), F) ≈
            C10y * (I1bar - 3) +
              C20y * (I1bar - 3)^2 +
              C30y * (I1bar - 3)^3 +
              κ / 2 * (J - 1)^2 rtol = 1e-12
        λm = 2.5
        coeffs = (1 / 2, 1 / 20, 11 / 1050, 19 / 7000, 519 / 673750)
        expected_ab =
            sum(i -> μ * coeffs[i] / λm^(2i - 2) * (I1bar^i - 3^i), 1:5) + κ / 2 * (J - 1)^2
        @test strain_energy_density(ArrudaBoyce(μ, λm, κ), F) ≈ expected_ab rtol = 1e-12
    end

    @testset "Plane-strain embedding and dimension guards" begin
        model = NeoHookean(0.5, 1.2)
        F2 = [1.1 0.05; 0.02 0.95]
        F3 = [F2 zeros(2, 1); zeros(1, 2) [1.0]]
        @test strain_energy_density(model, F2) ≈ strain_energy_density(model, F3) rtol =
            1e-12
        @test first_piola_stress(model, F2) ≈ first_piola_stress(model, F3)[1:2, 1:2] rtol =
            1e-12
        inds = [1, 2, 4, 5]
        @test material_tangent(model, F2) ≈ material_tangent(model, F3)[inds, inds] rtol =
            1e-11
        @test_throws "F must be square" first_piola_stress(model, ones(2, 3))
        @test_throws "support 2D plane strain and 3D" first_piola_stress(model, ones(1, 1))
        @test_throws "det(F) > 0" strain_energy_density(model, Diagonal([1.0, -1.0]))
        @test_throws "det(F) > 0" strain_energy_density(
            StVenantKirchhoff(1.0, 0.3), [0.0 1.0; 1.0 0.0]
        )
    end

    @testset "Finite-strain plane-stress condensation" begin
        F2 = [1.10 0.05; 0.02 0.95]
        for base in (
            StVenantKirchhoff(1.0, 0.3),
            NeoHookean(0.5, 1.2),
            MooneyRivlin(0.4, 0.15, 1.2),
            Yeoh(0.4, 0.05, 0.01, 1.2),
            ArrudaBoyce(0.5, 2.5, 1.2),
        )
            model = PlaneStressHyperelastic(base)
            F3 = TopOpt.TopOptProblems._plane_stress_F3(model, F2)
            P3, A3 = TopOpt.TopOptProblems._hyperelastic_derivatives(base, F3)
            @test abs(P3[3, 3]) < 1e-9
            P, A = TopOpt.TopOptProblems._hyperelastic_derivatives(model, F2)
            @test P ≈ P3[1:2, 1:2] rtol = 1e-10
            @test strain_energy_density(model, F2) ≈ strain_energy_density(base, F3) rtol =
                1e-10
            h = 1e-6
            A_fd = zeros(4, 4)
            for j in 1:4
                Fp = copy(F2)
                Fm = copy(F2)
                Fp[j] += h
                Fm[j] -= h
                Pp, _ = TopOpt.TopOptProblems._hyperelastic_derivatives(model, Fp)
                Pm, _ = TopOpt.TopOptProblems._hyperelastic_derivatives(model, Fm)
                A_fd[:, j] = (vec(Pp) - vec(Pm)) / (2h)
            end
            @test A ≈ A_fd rtol = 1e-6 atol = 1e-7
        end
        @test_throws "continuum hyperelastic model" PlaneStressHyperelastic(
            TrussStVenantKirchhoff(1.0)
        )
        @test_throws "cannot wrap another plane-stress model" PlaneStressHyperelastic(
            PlaneStressHyperelastic(NeoHookean(0.5, 1.2))
        )
        @test_throws "2D deformation gradient" TopOpt.TopOptProblems._plane_stress_F3(
            PlaneStressHyperelastic(NeoHookean(0.5, 1.2)), ones(3, 3)
        )
    end

    @testset "Constructor and input validation" begin
        @test_throws "E must be positive" StVenantKirchhoff(0.0, 0.3)
        @test_throws "ν must satisfy" StVenantKirchhoff(1.0, 0.5)
        @test_throws "ν must satisfy" StVenantKirchhoff(1.0, -1.0)
        @test_throws "shear modulus μ" NeoHookean(0.0, 1.0)
        @test_throws "bulk modulus κ" NeoHookean(1.0, -1.0)
        @test_throws "C₁₀ + C₀₁ > 0" MooneyRivlin(0.0, 0.0, 1.0)
        @test_throws "C₁₀ must be positive" Yeoh(0.0, 0.0, 0.0, 1.0)
        @test_throws "locking stretch" ArrudaBoyce(1.0, 0.0, 1.0)
        @test_throws "E must be positive" TrussStVenantKirchhoff(0.0)
        @test_throws "bulk modulus κ" NeoHookean(0.5, NaN)
    end
end

@testset "St. Venant–Kirchhoff truss material" begin
    E = 2.4
    model = TrussStVenantKirchhoff(E)
    for λ in (0.85, 0.98, 1.0, 1.03, 1.22)
        Wref = E / 2 * ((λ^2 - 1) / 2)^2
        Pref = E / 2 * λ * (λ^2 - 1)
        Tref = E / 2 * (3λ^2 - 1)
        @test strain_energy_density(model, λ) ≈ Wref rtol = 1e-12
        @test truss_axial_force_scalar(model, λ) ≈ Pref rtol = 1e-12
        @test truss_axial_tangent_scalar(model, λ) ≈ Tref rtol = 1e-12
        h = 1e-6
        @test truss_axial_force_scalar(model, λ) ≈
            (strain_energy_density(model, λ + h) - strain_energy_density(model, λ - h)) /
              (2h) rtol = 1e-7 atol = 1e-8
        @test truss_axial_tangent_scalar(model, λ) ≈
            (
            truss_axial_force_scalar(model, λ + h) - truss_axial_force_scalar(model, λ - h)
        ) / (2h) rtol = 1e-7 atol = 1e-8
    end
    # Small-strain limit: N/A ≈ E ε for λ = 1 + ε.
    ε = 1e-5
    @test truss_axial_force_scalar(model, 1 + ε) / ε ≈ E rtol = 2e-5
    @test_throws "stretch λ must be positive" strain_energy_density(model, 0.0)
    @test_throws "stretch λ must be positive" truss_axial_force_scalar(model, -1.0)

    # Generic hyperelastic truss fallback: dW/dλ along diag(λ, 1, 1).
    nh = NeoHookean(0.5, 1.2)
    λ = 1.1
    h = 1e-6
    @test truss_axial_force_scalar(nh, λ) ≈
        (
        strain_energy_density(nh, Diagonal([λ + h, 1.0, 1.0])) -
        strain_energy_density(nh, Diagonal([λ - h, 1.0, 1.0]))
    ) / (2h) rtol = 1e-7 atol = 1e-8
    @test truss_axial_tangent_scalar(nh, λ) ≈
        (truss_axial_force_scalar(nh, λ + h) - truss_axial_force_scalar(nh, λ - h)) / (2h) rtol =
        1e-7 atol = 1e-8
end
