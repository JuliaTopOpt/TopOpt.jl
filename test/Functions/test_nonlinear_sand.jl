using Test
using TopOpt
using LinearAlgebra
using Zygote
using ChainRulesCore
using StaticArrays
using Random

function _sand_centered_fd(f, x; h=1e-6)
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

function _sand_setup(; force=1e-4, nels=(2, 2), load_steps=1, springs=[])
    p = PointLoadCantilever(nels, (0.5, 0.5), 1.0, 0.3, force; planestress=true)
    s = NonlinearFEASolver(
        p;
        model=StVenantKirchhoff(1.0, 0.3; planestress=true),
        load_steps=load_steps,
        newton_tol=1e-11,
        penalty=PowerPenaltyFun(2.0),
        xmin=0.01,
        springs=springs,
    )
    x = [0.55, 0.78, 0.62, 0.91]
    s.vars .= x
    s()
    return p, s, x
end

@testset "Nonlinear SAND building blocks" begin
    @testset "Element residual and assembly" begin
        p, s, x = _sand_setup()
        xd = PseudoDensities(x)
        erf = ElementResidualFun(s)
        etf = ElementTangentFun(s)
        arf = AssembleResidualFun(p)
        atf = AssembleTangentFun(p)
        @test sprint(show, MIME("text/plain"), erf) ==
            "TopOpt nonlinear element residual function\n"
        @test sprint(show, MIME("text/plain"), etf) ==
            "TopOpt nonlinear element tangent function\n"
        @test sprint(show, MIME("text/plain"), arf) ==
            "TopOpt nonlinear global residual assembly function\n"
        @test sprint(show, MIME("text/plain"), atf) ==
            "TopOpt nonlinear global tangent assembly function\n"

        res = erf(s.u, xd)
        R = arf(res)
        f_ext = TopOpt.Functions._nonlinear_external_load(s, x, Float64)
        @test R ≈ s.residual .+ s.load_factor .* f_ext rtol = 1e-10 atol = 1e-12
        @test length(res) == length(x)
        @test all(r -> length(r) == size(p.metadata.cell_dofs, 1), res)
        @test erf(TopOpt.Functions.DisplacementResult(s.u), xd) ≈ res

        Kes = etf(s.u, xd)
        @test atf(Kes) ≈ s.tangent rtol = 1e-12 atol = 1e-14
        @test length(Kes) == length(x)

        # Assembly reverse rules.
        r1 = zeros(size(p.metadata.cell_dofs, 1))
        r2 = zeros(size(p.metadata.cell_dofs, 1))
        for i in eachindex(r1)
            r1[i] = 0.3 + 0.1i
            r2[i] = -0.2 + 0.05i
        end
        residuals = [r1, r2, r1, r2]
        wr = [sin(1.0 + i) for i in 1:length(s.u)]
        f_assembled = z -> dot(wr, arf(z))
        g_res = Zygote.gradient(f_assembled, residuals)[1]
        cell_dofs = p.metadata.cell_dofs
        for e in eachindex(residuals)
            @test g_res[e] ≈ [wr[cell_dofs[i, e]] for i in eachindex(g_res[e])]
        end

        rng = MersenneTwister(1)
        nloc = size(cell_dofs, 1)
        mats = [randn(rng, nloc, nloc) for _ in eachindex(x)]
        n = length(s.u)
        Wmat = [sin(1.0 + i) + cos(1.0 + j) for i in 1:n, j in 1:n]
        f_atf = z -> sum(Wmat .* Matrix(atf(z)))
        g_mats = Zygote.gradient(f_atf, mats)[1]
        for e in eachindex(mats)
            expected = [Wmat[cell_dofs[i, e], cell_dofs[j, e]] for i in 1:nloc, j in 1:nloc]
            @test g_mats[e] ≈ expected
        end

        # Element residual reverse rules for state and design.
        f_rx = z -> sum(sum(abs2, r) for r in erf(s.u, PseudoDensities(z)))
        gx = Zygote.gradient(f_rx, x)[1]
        @test gx ≈ _sand_centered_fd(f_rx, x) rtol = 1e-6 atol = 1e-8
        u = s.u .+ 0.001 .* sin.(1:length(s.u))
        u[s.fixed_dofs] .= 0
        f_ru = z -> sum(sum(abs2, r) for r in erf(z, xd))
        gu = Zygote.gradient(f_ru, u)[1]
        @test gu ≈ _sand_centered_fd(f_ru, u) rtol = 1e-6 atol = 1e-8
        # DisplacementResult wrapper is accepted by the callable.
        @test erf(TopOpt.Functions.DisplacementResult(u), xd) ≈ erf(u, xd)

        # Element tangent reverse rules: weight by a non-translational matrix
        # because the tangent annihilates uniform translations.
        W = [sin(i + j) for i in 1:size(r1, 1), j in 1:size(r1, 1)]
        f_tx = z -> sum(sum(W .* K) for K in ElementTangentFun(s)(u, PseudoDensities(z)))
        gtx = Zygote.gradient(f_tx, x)[1]
        @test gtx ≈ _sand_centered_fd(f_tx, x) rtol = 1e-5 atol = 1e-7
        f_tu = z -> sum(sum(W .* K) for K in ElementTangentFun(s)(z, xd))
        gtu = Zygote.gradient(f_tu, u)[1]
        @test gtu ≈ _sand_centered_fd(f_tu, u) rtol = 1e-5 atol = 1e-7

        @test_throws DimensionMismatch erf(s.u, PseudoDensities(ones(3)))
        @test_throws DimensionMismatch etf(ones(length(s.u) + 1), xd)
    end

    @testset "Global residual and tangent with free-DOF reduction" begin
        p, s, x = _sand_setup()
        xd = PseudoDensities(x)
        rf = NonlinearResidualFun(s)
        tf = NonlinearTangentFun(s)
        su = s.u[s.free_dofs]
        @test sprint(show, MIME("text/plain"), rf) ==
            "TopOpt nonlinear global residual function\n"
        @test sprint(show, MIME("text/plain"), tf) ==
            "TopOpt nonlinear global tangent function\n"
        @test norm(rf(su, xd)) < 1e-8
        @test rf(xd, su) ≈ rf(su, xd)
        @test tf(su, xd) ≈ Matrix(s.tangent[s.free_dofs, s.free_dofs]) rtol = 1e-11
        @test tf(xd, su) ≈ tf(su, xd)

        # Non-equilibrium state for meaningful finite-difference checks.
        su_pert = su .+ 0.002 .* sin.(1:length(su))
        gx = Zygote.gradient(z -> sum(abs2, rf(su_pert, PseudoDensities(z))), x)[1]
        gx_fd = _sand_centered_fd(z -> sum(abs2, rf(su_pert, PseudoDensities(z))), x)
        @test gx ≈ gx_fd rtol = 1e-6 atol = 1e-8
        gu = Zygote.gradient(z -> sum(abs2, rf(z, xd)), su_pert)[1]
        gu_fd = _sand_centered_fd(z -> sum(abs2, rf(z, xd)), su_pert)
        @test gu ≈ gu_fd rtol = 1e-6 atol = 1e-8
        # Swapped argument order uses the same reverse rules.
        gx_sw = Zygote.gradient(z -> sum(abs2, rf(PseudoDensities(z), su_pert)), x)[1]
        @test gx_sw ≈ gx_fd rtol = 1e-6 atol = 1e-8
        gu_sw = Zygote.gradient(z -> sum(abs2, rf(xd, z)), su_pert)[1]
        @test gu_sw ≈ gu_fd rtol = 1e-6 atol = 1e-8

        Wt = [sin(i + 2j) for i in 1:length(su), j in 1:length(su)]
        gtx = Zygote.gradient(z -> sum(Wt .* tf(su_pert, PseudoDensities(z))), x)[1]
        gtx_fd = _sand_centered_fd(z -> sum(Wt .* tf(su_pert, PseudoDensities(z))), x)
        @test gtx ≈ gtx_fd rtol = 1e-5 atol = 1e-7
        gtu = Zygote.gradient(z -> sum(Wt .* tf(z, xd)), su_pert)[1]
        gtu_fd = _sand_centered_fd(z -> sum(Wt .* tf(z, xd)), su_pert)
        @test gtu ≈ gtu_fd rtol = 1e-5 atol = 1e-7
        gtx_sw = Zygote.gradient(z -> sum(Wt .* tf(PseudoDensities(z), su_pert)), x)[1]
        @test gtx_sw ≈ gtx_fd rtol = 1e-5 atol = 1e-7

        # Full-state mode matches the solver residual and tangent directly.
        rf_full = NonlinearResidualFun(s; reduced=false)
        tf_full = NonlinearTangentFun(s; reduced=false)
        @test rf_full(s.u, xd) ≈ s.residual rtol = 1e-9 atol = 1e-12
        @test tf_full(s.u, xd) ≈ Matrix(s.tangent) rtol = 1e-11
        @test length(rf_full(s.u, xd)) == length(s.u)
        u_pert = s.u .+ 0.001 .* sin.(1:length(s.u))
        u_pert[s.fixed_dofs] .= 0
        gxf = Zygote.gradient(z -> sum(abs2, rf_full(u_pert, PseudoDensities(z))), x)[1]
        gxf_fd = _sand_centered_fd(z -> sum(abs2, rf_full(u_pert, PseudoDensities(z))), x)
        @test gxf ≈ gxf_fd rtol = 1e-6 atol = 1e-8

        @test_throws DimensionMismatch rf(ones(length(su) - 1), xd)
        @test_throws DimensionMismatch rf_full(ones(length(s.u) - 1), xd)
        @test_throws DimensionMismatch tf(ones(length(su) - 1), xd)
        @test_throws "PseudoDensities for both" rf(xd, xd)
        @test_throws "PseudoDensities for both" tf(xd, xd)
        @test_throws "load_factor must be finite" NonlinearResidualFun(s; load_factor=NaN)
        @test_throws "load_factor must be finite" NonlinearTangentFun(s; load_factor=Inf)
    end

    @testset "NonlinearSANDProblem and NAND agreement" begin
        p, s, x = _sand_setup()
        xd = PseudoDensities(x)
        p_sand = NonlinearSANDProblem(s)
        @test sprint(show, MIME("text/plain"), p_sand) == "TopOpt nonlinear SAND problem\n"
        su = s.u[s.free_dofs]
        @test norm(sand_residual(p_sand, xd, su)) < 1e-8
        @test norm(sand_residual(p_sand, su, xd)) < 1e-8
        @test sand_tangent(p_sand, xd, su) ≈ sand_tangent(p_sand, su, xd)
        @test sand_tangent(p_sand, xd, su) ≈ Matrix(s.tangent[s.free_dofs, s.free_dofs]) rtol =
            1e-11
        @test p_sand(xd, su) ≈ sand_residual(p_sand, xd, su)
        @test p_sand(su, xd) ≈ sand_residual(p_sand, xd, su)
        @test_throws "PseudoDensities for both" p_sand(xd, xd)
        @test_throws "PseudoDensities for both" sand_residual(p_sand, xd, xd)
        @test_throws "PseudoDensities for both" sand_tangent(p_sand, xd, xd)
        @test expand_state(p_sand, su) ≈ s.u rtol = 1e-12
        @test_throws DimensionMismatch expand_state(p_sand, ones(length(su) + 1))
        @test_throws "load_factor must be finite" NonlinearSANDProblem(s; load_factor=Inf)

        # Fixed values scale with load_factor in the expanded state.
        grid = RectilinearGrid((2, 2), (1.0, 1.0))
        bp = ElasticityProblem(
            grid,
            1.0,
            0.3;
            supports=[(x -> abs(x[1]) <= 1e-9, 1, 0.1)],
            loads=[],
            planestress=true,
        )
        bs = NonlinearFEASolver(bp; load_steps=1)
        bp_sand = NonlinearSANDProblem(bs; load_factor=2.0)
        full = expand_state(bp_sand, ones(length(bp_sand.free_dofs)))
        for (dof, val) in zip(bp_sand.fixed_dofs, bp_sand.fixed_values)
            if !iszero(val)
                @test full[dof] ≈ 2.0 * val
            end
        end

        # SAND residual Newton recovery of the equilibrium state for fixed x.
        rf = NonlinearResidualFun(s)
        tf = NonlinearTangentFun(s)
        u_newton = zeros(length(su))
        for _ in 1:15
            r = rf(u_newton, xd)
            norm(r) < 1e-11 && break
            K = tf(u_newton, xd)
            Δ = -(Matrix(K) \ collect(r))
            u_newton .+= Δ
        end
        @test norm(rf(u_newton, xd)) < 1e-10
        @test u_newton ≈ su rtol = 1e-10 atol = 1e-12
        @test expand_state(p_sand, u_newton) ≈ s.u rtol = 1e-10 atol = 1e-12
    end

    @testset "Nonlinear SAND on the two-bar truss (Bathe 1996)" begin
        a, h, E, A = 1.0, 1.0, 2.0, 1.0
        v_expected = -0.35
        L0 = hypot(a, h)
        L = hypot(a, h + v_expected)
        stretch = L / L0
        axial = E / 2 * stretch * (stretch^2 - 1)
        Pload = -2A * axial * (h + v_expected) / L
        nodes = Dict(
            1 => SVector{2}(-a, 0.0), 2 => SVector{2}(a, 0.0), 3 => SVector{2}(0.0, h)
        )
        elems = Dict(1 => (1, 3), 2 => (2, 3))
        loads = Dict(3 => SVector{2}(0.0, -Pload))
        supports = Dict(1 => SVector{2}(true, true), 2 => SVector{2}(true, true))
        problem = TrussProblem(
            nodes, elems, loads, supports, TrussFEAMaterial(E, 0.3), TrussFEACrossSec(A)
        )
        solver = NonlinearFEASolver(
            problem; load_steps=20, newton_tol=1e-10, penalty=PowerPenaltyFun(1.0), xmin=0.0
        )
        x = ones(2)
        solver.vars .= x
        solver()
        xd = PseudoDensities(x)
        su = solver.u[solver.free_dofs]
        rf = NonlinearResidualFun(solver)
        tf = NonlinearTangentFun(solver)
        @test norm(rf(su, xd)) < 1e-8
        rf_full = NonlinearResidualFun(solver; reduced=false)
        @test rf_full(solver.u, xd) ≈ solver.residual rtol = 1e-9 atol = 1e-12
        @test tf(su, xd) ≈ Matrix(solver.tangent[solver.free_dofs, solver.free_dofs])
        @test expand_state(NonlinearSANDProblem(solver), su) ≈ solver.u rtol = 1e-12

        su_pert = su .+ 1e-3 .* [1.0, -0.5]
        x_pert = [0.85, 1.1]
        gx = Zygote.gradient(z -> sum(abs2, rf(su_pert, PseudoDensities(z))), x_pert)[1]
        gx_fd = _sand_centered_fd(z -> sum(abs2, rf(su_pert, PseudoDensities(z))), x_pert)
        @test gx ≈ gx_fd rtol = 1e-6 atol = 1e-8
        gu = Zygote.gradient(z -> sum(abs2, rf(z, xd)), su_pert)[1]
        gu_fd = _sand_centered_fd(z -> sum(abs2, rf(z, xd)), su_pert)
        @test gu ≈ gu_fd rtol = 1e-6 atol = 1e-8
    end

    @testset "Springs in residual and tangent" begin
        p, s, x = _sand_setup(;
            springs=[(
                Int(
                    PointLoadCantilever(
                        (2, 2), (0.5, 0.5), 1.0, 0.3, 1e-4; planestress=true
                    ).force_dof,
                ),
                0.01,
            )],
        )
        xd = PseudoDensities(x)
        rf = NonlinearResidualFun(s)
        tf = NonlinearTangentFun(s)
        su = s.u[s.free_dofs]
        @test norm(rf(su, xd)) < 1e-8
        @test tf(su, xd) ≈ Matrix(s.tangent[s.free_dofs, s.free_dofs]) rtol = 1e-11
    end
end
