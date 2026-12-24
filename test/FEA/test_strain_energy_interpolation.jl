using Test
using TopOpt
using LinearAlgebra
using Zygote
using Random
using StaticArrays
using SparseArrays

using TopOpt: StrainEnergyInterpolation

@testset "Strain-energy interpolation" begin
    @testset "Parameters and switch" begin
        default = StrainEnergyInterpolation()
        @test default isa StrainEnergyInterpolation{Float64}
        @test default.beta == 500.0
        @test default.eta == 0.01
        custom = StrainEnergyInterpolation(; beta=100, eta=0.2)
        @test custom.beta == 100.0
        @test custom.eta == 0.2
        @test_throws "beta must be positive" StrainEnergyInterpolation(; beta=0)
        @test_throws "beta must be positive" StrainEnergyInterpolation(; beta=Inf)
        @test_throws "eta must lie strictly" StrainEnergyInterpolation(; eta=0)
        @test_throws "eta must lie strictly" StrainEnergyInterpolation(; eta=1)

        sei = StrainEnergyInterpolation(; beta=40, eta=0.5)
        γ0, d0 = TopOpt.FEA._strain_energy_switch(0.0, sei)
        γη, dη = TopOpt.FEA._strain_energy_switch(sei.eta, sei)
        γ1, d1 = TopOpt.FEA._strain_energy_switch(1.0, sei)
        @test γ0 ≈ 0 atol = 1e-15
        @test γη ≈ 0.5 rtol = 1e-13
        @test γ1 ≈ 1 atol = 1e-15
        @test all(>=(0), (d0, dη, d1))
        h = 1e-6
        γp, _ = TopOpt.FEA._strain_energy_switch(0.5 + h, sei)
        γm, _ = TopOpt.FEA._strain_energy_switch(0.5 - h, sei)
        _, d = TopOpt.FEA._strain_energy_switch(0.5, sei)
        @test d ≈ (γp - γm) / (2h) rtol = 1e-8 atol = 1e-12
    end

    @testset "Solver formulation and tangent" begin
        grid = RectilinearGrid((2, 2), (2.0, 1.0))
        problem = ElasticityProblem(
            grid,
            1.0,
            0.3;
            supports=[(x -> x[1] ≈ 0.0, 1:2)],
            loads=[((2.0, 1.0), (0.0, -1e-4))],
            planestress=true,
        )
        solver = NonlinearFEASolver(
            problem;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            penalty=PowerPenaltyFun(3.0),
            xmin=1e-9,
            load_steps=4,
            newton_tol=1e-10,
            strain_energy_interpolation=true,
        )
        @test solver.strain_energy_interpolation isa StrainEnergyInterpolation
        @test length(solver.element_linear_tangents) == 4
        @test solver.element_energy_switch == ones(4)

        # Invalid / unsupported interpolation specifications fail fast.
        @test_throws "strain_energy_interpolation must be" NonlinearFEASolver(
            problem; strain_energy_interpolation=:not_a_setting
        )
        @test_throws "NamedTuple must have fields" NonlinearFEASolver(
            problem; strain_energy_interpolation=(beta=10,)
        )
        nodes = Dict(
            1 => SVector{2}(-1.0, 0.0), 2 => SVector{2}(1.0, 0.0), 3 => SVector{2}(0.0, 1.0)
        )
        elems = Dict(1 => (1, 3), 2 => (2, 3))
        loads = Dict(3 => SVector{2}(0.0, -0.1))
        supports = Dict(1 => SVector{2}(true, true), 2 => SVector{2}(true, true))
        truss = TrussProblem(
            nodes, elems, loads, supports, TrussFEAMaterial(1.0, 0.3), TrussFEACrossSec(1.0)
        )
        @test_throws "only implemented for continuum" NonlinearFEASolver(
            truss; strain_energy_interpolation=true
        )

        # Mixed solid/void design: the full residual tangent must match finite
        # differences, including the design-dependent energy switch.
        rng = MersenneTwister(3)
        x = [1.0, 0.25, 0.15, 0.02]
        solver.vars .= x
        u = 0.01 .* randn(rng, length(solver.u))
        u[solver.fixed_dofs] .= 0.0
        r, K = TopOpt.FEA._nonlinear_residual_and_tangent!(solver, u, 0.7)
        r = copy(r)
        K = Matrix(K)
        H = zeros(size(K))
        h = 1e-6
        for j in eachindex(u)
            up = copy(u)
            um = copy(u)
            up[j] += h
            um[j] -= h
            rp, _ = TopOpt.FEA._nonlinear_residual_and_tangent!(
                solver, up, 0.7; assemble_tangent=false
            )
            rp = copy(rp)
            rm, _ = TopOpt.FEA._nonlinear_residual_and_tangent!(
                solver, um, 0.7; assemble_tangent=false
            )
            rm = copy(rm)
            H[:, j] = (rp - rm) / (2h)
        end
        @test K ≈ H rtol = 1e-7 atol = 1e-9
        @test minimum(solver.element_energy_switch) < 0.05
        @test maximum(solver.element_energy_switch) > 0.99

        # Solid limit: with all densities one, the interpolation is inactive.
        plain = NonlinearFEASolver(
            problem;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            penalty=PowerPenaltyFun(3.0),
            xmin=1e-9,
            load_steps=4,
            newton_tol=1e-10,
        )
        solver.vars .= 1.0
        plain.vars .= 1.0
        r_sei, K_sei = TopOpt.FEA._nonlinear_residual_and_tangent!(solver, u, 0.7)
        r_plain, K_plain = TopOpt.FEA._nonlinear_residual_and_tangent!(plain, u, 0.7)
        @test copy(r_sei) ≈ copy(r_plain) rtol = 1e-12 atol = 1e-14
        @test Matrix(K_sei) ≈ Matrix(K_plain) rtol = 1e-12 atol = 1e-14
        @test all(x -> isapprox(x, 1.0; atol=1e-12), solver.element_energy_switch)

        # NAND compliance gradient includes the residual design derivative from
        # the strain-energy switch.
        solver.vars .= x
        comp = NonlinearComplianceFun(solver)
        val = comp(PseudoDensities(x))
        @test isfinite(val)
        g = Zygote.gradient(z -> comp(PseudoDensities(z)), x)[1]
        gfd = zeros(length(x))
        hfd = 1e-5
        for j in eachindex(x)
            xp = copy(x)
            xm = copy(x)
            xp[j] += hfd
            xm[j] -= hfd
            gfd[j] = (comp(PseudoDensities(xp)) - comp(PseudoDensities(xm))) / (2hfd)
        end
        @test g ≈ gfd rtol = 1e-5 atol = 1e-8

        # SAND residual/tangent forward and reverse rules include the switch.
        rf = NonlinearResidualFun(solver; reduced=false, load_factor=1.0)
        tf = NonlinearTangentFun(solver; reduced=false, load_factor=1.0)
        r_sand = copy(rf(u, PseudoDensities(x)))
        K_sand = tf(u, PseudoDensities(x))
        solver.vars .= x
        r_solver, K_solver = TopOpt.FEA._nonlinear_residual_and_tangent!(solver, u, 1.0)
        @test r_sand ≈ copy(r_solver) rtol = 1e-12
        @test K_sand ≈ Matrix(K_solver) rtol = 1e-12
        w = randn(rng, length(u))
        gsand_u = Zygote.gradient(z -> sum(w .* rf(z, PseudoDensities(x))), u)[1]
        gsand_x = Zygote.gradient(z -> sum(w .* rf(u, PseudoDensities(z))), x)[1]
        fu = zeros(length(u))
        fx = zeros(length(x))
        for j in eachindex(u)
            up = copy(u)
            um = copy(u)
            up[j] += h
            um[j] -= h
            fu[j] =
                (
                    sum(w .* rf(up, PseudoDensities(x))) -
                    sum(w .* rf(um, PseudoDensities(x)))
                ) / (2h)
        end
        for j in eachindex(x)
            xp = copy(x)
            xm = copy(x)
            xp[j] += h
            xm[j] -= h
            fx[j] =
                (
                    sum(w .* rf(u, PseudoDensities(xp))) -
                    sum(w .* rf(u, PseudoDensities(xm)))
                ) / (2h)
        end
        @test gsand_u ≈ fu rtol = 1e-5 atol = 1e-9
        @test gsand_x ≈ fx rtol = 1e-5 atol = 1e-9

        W = randn(rng, length(u), length(u))
        W = W + transpose(W)
        @test copy(tf(u, PseudoDensities(x))) ≈
            Matrix(TopOpt.FEA._nonlinear_residual_and_tangent!(solver, u, 1.0)[2]) rtol =
            1e-12
        gtan_u = Zygote.gradient(z -> sum(W .* tf(z, PseudoDensities(x))), u)[1]
        gtan_x = Zygote.gradient(z -> sum(W .* tf(u, PseudoDensities(z))), x)[1]
        tfu = zeros(length(u))
        tfx = zeros(length(x))
        for j in eachindex(u)
            up = copy(u)
            um = copy(u)
            up[j] += h
            um[j] -= h
            tfu[j] =
                (
                    sum(W .* tf(up, PseudoDensities(x))) -
                    sum(W .* tf(um, PseudoDensities(x)))
                ) / (2h)
        end
        for j in eachindex(x)
            xp = copy(x)
            xm = copy(x)
            xp[j] += h
            xm[j] -= h
            tfx[j] =
                (
                    sum(W .* tf(u, PseudoDensities(xp))) -
                    sum(W .* tf(u, PseudoDensities(xm)))
                ) / (2h)
        end
        @test gtan_u ≈ tfu rtol = 1e-4 atol = 1e-8
        @test gtan_x ≈ tfx rtol = 1e-4 atol = 1e-8

        # Strain-energy interpolation is rejected where the stress measure has
        # not been interpolated yet.
        @test_throws "does not yet support strain_energy_interpolation" NonlinearStressTensorFun(
            solver
        )
    end

    @testset "Stability derivative with interpolation" begin
        grid = RectilinearGrid((2, 2), (2.0, 1.0))
        problem = ElasticityProblem(
            grid,
            1.0,
            0.3;
            supports=[(x -> x[1] ≈ 0.0, 1:2)],
            loads=[((2.0, 1.0), (0.0, -1e-4))],
            planestress=true,
        )
        solver = NonlinearFEASolver(
            problem;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            penalty=PowerPenaltyFun(3.0),
            xmin=1e-9,
            load_steps=4,
            newton_tol=1e-10,
            strain_energy_interpolation=true,
        )
        x = [0.9, 0.3, 0.2, 0.1]
        fun = NonlinearStabilityFun(solver; modes=1, aggregate=:ks, margin=0.0)
        fun(PseudoDensities(x))
        g = Zygote.gradient(z -> fun(PseudoDensities(z)), x)[1]
        gfd = zeros(length(x))
        h = 1e-5
        for j in eachindex(x)
            xp = copy(x)
            xm = copy(x)
            xp[j] += h
            xm[j] -= h
            gfd[j] = (fun(PseudoDensities(xp)) - fun(PseudoDensities(xm))) / (2h)
        end
        @test g ≈ gfd rtol = 1e-5 atol = 1e-8
    end
end
