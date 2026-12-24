using Test
using TopOpt
using LinearAlgebra
using SparseArrays
using Zygote
using ChainRulesCore
using StaticArrays
using Random
using TopOpt.Utilities: getpenalty, getprevpenalty

function _stab_centered_fd(f, x; h=1e-6)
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

function _stab_continuum_setup(; force=1e-4, load_steps=1)
    p = PointLoadCantilever((2, 2), (0.5, 0.5), 1.0, 0.3, force; planestress=true)
    s = NonlinearFEASolver(
        p;
        model=StVenantKirchhoff(1.0, 0.3; planestress=true),
        load_steps=load_steps,
        newton_tol=1e-10,
        penalty=PowerPenaltyFun(2.0),
        xmin=0.01,
    )
    x = [0.55, 0.78, 0.62, 0.91]
    s.vars .= x
    s()
    return p, s, x
end

function _truss_member_aggregate_reference(aggregate, ratios, gamma, margin)
    if aggregate === :ks
        maxr = maximum(ratios)
        exps = exp.(gamma .* (ratios .- maxr))
        return maxr + log(sum(exps)) / gamma
    elseif aggregate === :max
        return maximum(ratios)
    else
        throw(ArgumentError("unsupported reference aggregate"))
    end
end

function _two_bar_problem(load_magnitude; a=1.0, h=1.0, E=2.0, A=1.0)
    nodes = Dict(1 => SVector{2}(-a, 0.0), 2 => SVector{2}(a, 0.0), 3 => SVector{2}(0.0, h))
    elems = Dict(1 => (1, 3), 2 => (2, 3))
    loads = Dict(3 => SVector{2}(0.0, -load_magnitude))
    supports = Dict(1 => SVector{2}(true, true), 2 => SVector{2}(true, true))
    return TrussProblem(
        nodes, elems, loads, supports, TrussFEAMaterial(E, 0.3), TrussFEACrossSec(A)
    )
end

@testset "Nonlinear stability and buckling" begin
    @testset "NAND equilibrium stability (eigenvalue aggregation)" begin
        p, s, x = _stab_continuum_setup()
        xd = PseudoDensities(x)
        fun = NonlinearStabilityFun(s; modes=1, aggregate=:min, margin=0.0)
        @test sprint(show, MIME("text/plain"), fun) ==
            "TopOpt nonlinear stability function\n"
        @test NonconvexCore.getdim(fun) == 1
        val = fun(xd)
        K = tangent_matrix(s)
        λmin = minimum(eigvals(K))
        @test fun.eigenvalues[1] ≈ λmin rtol = 1e-9
        @test val ≈ -λmin rtol = 1e-9
        @test val < 0
        φ = fun.eigenvectors[:, 1]
        @test all(iszero, φ[s.fixed_dofs])
        φ_free = φ[s.free_dofs]
        @test norm(K * φ_free - λmin * φ_free) / max(norm(φ_free), 1e-12) < 1e-8
        @test length(fun.grad) == length(x)
        @test all(isfinite, fun.grad)
        gx = Zygote.gradient(z -> fun(PseudoDensities(z)), x)[1]
        gfd = _stab_centered_fd(z -> fun(PseudoDensities(z)), x)
        @test gx ≈ gfd rtol = 1e-5 atol = 1e-7
        @test val + 1.0 > 0
        unstable = NonlinearStabilityFun(s; modes=1, aggregate=:min, margin=10.0)
        @test unstable(xd) > 0

        ks = NonlinearStabilityFun(s; modes=2, aggregate=:ks, margin=0.0, ks_gamma=30.0)
        vks = ks(xd)
        λ1, λ2 = ks.eigenvalues
        @test vks ≈ -λ1 + log(1 + exp(-30.0 * (λ2 - λ1))) / 30.0 rtol = 1e-8
        gxks = Zygote.gradient(z -> ks(PseudoDensities(z)), x)[1]
        gfdks = _stab_centered_fd(z -> ks(PseudoDensities(z)), x)
        @test gxks ≈ gfdks rtol = 1e-5 atol = 1e-7

        pn = NonlinearStabilityFun(s; modes=2, aggregate=:pnorm, margin=1.0, p_norm=4.0)
        vpn = pn(xd)
        expected = sum(max(1.0 - l, 0.0)^4 for l in pn.eigenvalues)^(1 / 4)
        @test vpn ≈ expected rtol = 1e-10
        gxpn = Zygote.gradient(z -> pn(PseudoDensities(z)), x)[1]
        gxfdpn = _stab_centered_fd(z -> pn(PseudoDensities(z)), x)
        @test gxpn ≈ gxfdpn rtol = 1e-5 atol = 1e-7

        # Pullback uses the gradient from its own forward evaluation and accepts
        # scalar cotangent scaling.
        out, pb = ChainRulesCore.rrule(fun, PseudoDensities(x))
        fun(PseudoDensities(fill(0.3, length(x))))
        @test pb(2.0)[2].x ≈ 2.0 .* gx rtol = 1e-10 atol = 1e-12

        @test getpenalty(fun).p == 2.0
        @test setpenalty!(fun, 3.0) === s
        @test getpenalty(fun).p == 3.0
        @test getprevpenalty(fun).p == 2.0
        @test_throws DimensionMismatch fun(PseudoDensities(ones(3)))
        @test_throws "modes must be" NonlinearStabilityFun(s; modes=0)
        @test_throws "modes must be" NonlinearStabilityFun(s; modes=100)
        @test_throws "aggregate must be" NonlinearStabilityFun(s; aggregate=:bad)
        @test_throws "scale must be" NonlinearStabilityFun(s; scale=0.0)
        @test_throws "ks_gamma must be" NonlinearStabilityFun(s; ks_gamma=-1.0)
        @test_throws "p_norm must be" NonlinearStabilityFun(s; p_norm=0.0)
        @test_throws "pseudo_mass_exponent" NonlinearStabilityFun(
            s; pseudo_mass=true, pseudo_mass_exponent=0.0
        )
        @test_throws "mass_floor must be" NonlinearStabilityFun(
            s; pseudo_mass=true, mass_floor=0.0
        )
        @test_throws "load_factor must be" NonlinearStabilityFun(s; load_factor=0.0)
        @test_throws "solid_threshold" NonlinearStabilityFun(s; solid_threshold=0.0)
    end

    @testset "Pseudo-mass filtering and mode diagnostics (Zhang et al. 2023)" begin
        p = PointLoadCantilever((4, 2), (0.5, 0.5), 1.0, 0.3, 1e-4; planestress=true)
        n = getncells(p)
        x = fill(0.9, n)
        grid = p.ch.dh.grid
        for e in 1:n
            nodes = grid.cells[e].nodes
            cx = sum(grid.nodes[i].x[1] for i in nodes) / length(nodes)
            cx > 1.4 && (x[e] = 0.1)
        end
        s = NonlinearFEASolver(
            p;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            load_steps=1,
            newton_tol=1e-10,
            penalty=PowerPenaltyFun(3.0),
            xmin=1e-3,
        )
        d_raw = stability_diagnostics(s, PseudoDensities(x); modes=3, aggregate=:ks)
        d_filtered = stability_diagnostics(
            s,
            PseudoDensities(x);
            modes=3,
            aggregate=:ks,
            pseudo_mass=true,
            pseudo_mass_exponent=4.0,
            mass_floor=1e-8,
        )
        @test d_raw.eigenvalues[1] > 0
        @test d_filtered.eigenvalues[1] > 10 * d_raw.eigenvalues[1]
        @test d_raw.solid_energy_fraction[1] < 0.1
        @test d_raw.is_spurious[1]
        @test d_filtered.solid_energy_fraction[1] > 0.9
        @test !d_filtered.is_spurious[1]
        @test d_raw.void_energy_fraction ≈ 1.0 .- d_raw.solid_energy_fraction
        @test length(d_raw.gradient) == n
        @test all(isfinite, d_raw.gradient)

        # Pseudo-mass sensitivity, NAND and SAND.
        fun_p = NonlinearStabilityFun(
            s;
            modes=1,
            aggregate=:ks,
            margin=0.0,
            pseudo_mass=true,
            pseudo_mass_exponent=4.0,
            mass_floor=1e-8,
        )
        xp = clamp.(x, 0.2, 0.9)
        fun_p(PseudoDensities(xp))
        gxp = Zygote.gradient(z -> fun_p(PseudoDensities(z)), xp)[1]
        gxfd = _stab_centered_fd(z -> fun_p(PseudoDensities(z)), xp; h=1e-5)
        @test gxp ≈ gxfd rtol = 1e-4 atol = 1e-6
    end

    @testset "Sparse and generalized eigenpairs" begin
        rng = MersenneTwister(42)
        n = 40
        B = randn(rng, n, n)
        K = sparse(Matrix(Symmetric(B' * B + n * I)))
        vals, vecs = TopOpt.Functions._smallest_eigenpairs(K, nothing, 3)
        E = eigen(Symmetric(Matrix(K)))
        @test vals ≈ E.values[1:3] rtol = 1e-8 atol = 1e-9
        @test norm(K * vecs - vecs * Diagonal(vals)) < 1e-7
        M = 1.0 .+ rand(rng, n)
        valsm, vecsm = TopOpt.Functions._smallest_eigenpairs(K, M, 2)
        Ed = eigen(Symmetric(Matrix(K)), Symmetric(Diagonal(M)))
        @test valsm ≈ Ed.values[1:2] rtol = 1e-8 atol = 1e-9
        for j in 1:2
            v = vecsm[:, j]
            @test norm(K * v - valsm[j] .* (M .* v)) < 1e-7
            @test dot(v, M .* v) ≈ 1.0 rtol = 1e-10
        end
    end

    @testset "Sparse NAND stability path" begin
        p = PointLoadCantilever((6, 4), (0.5, 0.5), 1.0, 0.3, 1e-4; planestress=true)
        s = NonlinearFEASolver(
            p;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            load_steps=5,
            newton_tol=1e-10,
            penalty=PowerPenaltyFun(2.0),
            xmin=0.01,
        )
        @test length(s.free_dofs) >= 32
        x = fill(0.8, getncells(p))
        fun = NonlinearStabilityFun(s; modes=2, aggregate=:ks)
        val = fun(PseudoDensities(x))
        @test isfinite(val)
        @test fun.eigenvalues ≈ eigvals(tangent_matrix(s))[1:2] rtol = 1e-7
        @test all(isfinite, fun.grad)
    end

    @testset "SAND stability and PSD tangent matrix constraint" begin
        p, s, x = _stab_continuum_setup()
        xd = PseudoDensities(x)
        su = s.u[s.free_dofs] .+ 0.001 .* sin.(1:length(s.free_dofs))
        ssf = SANDStabilityFun(s; modes=1, aggregate=:ks, margin=0.0)
        @test sprint(show, MIME("text/plain"), ssf) ==
            "TopOpt SAND nonlinear stability function\n"
        @test NonconvexCore.getdim(ssf) == 1
        v1 = ssf(su, xd)
        @test ssf(xd, su) ≈ v1
        @test_throws "PseudoDensities for both" ssf(xd, xd)
        @test length(ssf.eigenvalues) == 1
        @test length(ssf.eigenvectors) == length(s.u)

        gxs = Zygote.gradient(z -> ssf(su, PseudoDensities(z)), x)[1]
        gxsfd = _stab_centered_fd(z -> ssf(su, PseudoDensities(z)), x)
        @test gxs ≈ gxsfd rtol = 1e-5 atol = 1e-7
        gus = Zygote.gradient(z -> ssf(z, xd), su)[1]
        gusfd = _stab_centered_fd(z -> ssf(z, xd), su)
        @test gus ≈ gusfd rtol = 1e-5 atol = 1e-7
        gus_sw = Zygote.gradient(z -> ssf(xd, z), su)[1]
        @test gus_sw ≈ gusfd rtol = 1e-5 atol = 1e-7

        # At equilibrium the SAND and NAND scalars agree for the same solver.
        ssf_eq = SANDStabilityFun(s; modes=2, aggregate=:ks, margin=0.01)
        nand_eq = NonlinearStabilityFun(s; modes=2, aggregate=:ks, margin=0.01)
        v_sand = ssf_eq(s.u[s.free_dofs], xd)
        v_nand = nand_eq(xd)
        @test v_sand ≈ v_nand rtol = 1e-8

        tsf = TangentStabilityFun(s; margin=0.5, equilibrium=false)
        mat = tsf(su, xd)
        @test mat ≈ NonlinearTangentFun(s; reduced=true)(su, xd) - 0.5 * I atol = 1e-10
        @test mat ≈ transpose(mat) atol = 1e-12
        @test tsf(xd, su) ≈ mat
        @test_throws "PseudoDensities for both" tsf(xd, xd)
        Wt = [sin(i + 2j) for i in 1:length(su), j in 1:length(su)]
        gtx = Zygote.gradient(z -> sum(Wt .* tsf(su, PseudoDensities(z))), x)[1]
        gtxfd = _stab_centered_fd(z -> sum(Wt .* tsf(su, PseudoDensities(z))), x)
        @test gtx ≈ gtxfd rtol = 1e-5 atol = 1e-7
        gtu = Zygote.gradient(z -> sum(Wt .* tsf(z, xd)), su)[1]
        gtufd = _stab_centered_fd(z -> sum(Wt .* tsf(z, xd)), su)
        @test gtu ≈ gtufd rtol = 1e-5 atol = 1e-7

        tsn = TangentStabilityFun(s; margin=0.5, equilibrium=true)
        matn = tsn(xd)
        @test matn ≈ Matrix(s.tangent[s.free_dofs, s.free_dofs]) - 0.5 * I atol = 1e-10
        Wn = Wt
        gtxn = Zygote.gradient(z -> sum(Wn .* tsn(PseudoDensities(z))), x)[1]
        gtxnfd = _stab_centered_fd(z -> sum(Wn .* tsn(PseudoDensities(z))), x)
        @test gtxn ≈ gtxnfd rtol = 1e-5 atol = 1e-7

        # Pseudo-mass matrix constraint has the expected shift.
        tsp = TangentStabilityFun(
            s;
            margin=0.2,
            equilibrium=true,
            pseudo_mass=true,
            pseudo_mass_exponent=4.0,
            mass_floor=1e-8,
        )
        mp = tsp(xd)
        @test size(mp) == (length(s.free_dofs), length(s.free_dofs))
        @test mp ≈ transpose(mp) atol = 1e-12
        gtxp = Zygote.gradient(z -> sum(Wn .* tsp(PseudoDensities(z))), x)[1]
        gtxpfd = _stab_centered_fd(z -> sum(Wn .* tsp(PseudoDensities(z))), x)
        @test gtxp ≈ gtxpfd rtol = 1e-5 atol = 1e-7

        @test_throws "aggregate must be" SANDStabilityFun(s; aggregate=:bad)
        @test_throws "mode" SANDStabilityFun(s; modes=100)
        @test_throws "equilibrium=false is in SAND form" TangentStabilityFun(
            s; equilibrium=false
        )(
            xd
        )
        @test_throws "equilibrium=true is a NAND function" TangentStabilityFun(
            s; equilibrium=true
        )(
            su, xd
        )
        @test_throws "aggregate must be" NonlinearStabilityFun(s; aggregate=:bad)
    end

    @testset "Continuum compressed column stability (Euler benchmark)" begin
        # A cantilever column of length 5 and width 1, plane stress E=1, ν=0.3.
        # At P=0.005 below the Euler load (~0.0082) the tangent is positive
        # definite; at P=0.012 above it the tangent has a negative eigenvalue and
        # the stability constraint becomes violated.
        grid = RectilinearGrid((2, 10), (0.5, 0.5))
        function column_solver(P)
            prob = ElasticityProblem(
                grid,
                1.0,
                0.3;
                supports=[(x -> abs(x[2]) <= 1e-9, 1:2)],
                loads=[((0.5, 5.0), (0.0, -P))],
                planestress=true,
            )
            sol = NonlinearFEASolver(
                prob;
                model=StVenantKirchhoff(1.0, 0.3; planestress=true),
                load_steps=10,
                newton_tol=1e-9,
                penalty=PowerPenaltyFun(1.0),
                xmin=0.0,
            )
            fill!(sol.vars, 1.0)
            return sol
        end
        stable_solver = column_solver(0.005)
        stable_solver()
        ncol = length(stable_solver.vars)
        stable_fun = NonlinearStabilityFun(stable_solver; modes=1, aggregate=:min)
        @test stable_fun(PseudoDensities(ones(ncol))) < 0
        @test stable_fun.eigenvalues[1] ≈ minimum(eigvals(tangent_matrix(stable_solver))) rtol =
            1e-8
        unstable_solver = column_solver(0.012)
        unstable_solver()
        unstable_fun = NonlinearStabilityFun(unstable_solver; modes=1, aggregate=:min)
        @test unstable_fun(PseudoDensities(ones(ncol))) > 0
        @test unstable_fun.eigenvalues[1] < 0
    end

    @testset "Truss member Euler buckling (Li et al. 2017)" begin
        problem = _two_bar_problem(0.05)
        solver = NonlinearFEASolver(
            problem; load_steps=5, newton_tol=1e-10, penalty=PowerPenaltyFun(1.0), xmin=0.0
        )
        x = [0.9, 1.1]
        solver.vars .= x
        solver()
        EI = 0.01
        member = TrussMemberBucklingFun(
            solver; bending_stiffness=EI, aggregate=:ks, margin=1.0, ks_gamma=30.0
        )
        @test sprint(show, MIME("text/plain"), member) ==
            "TopOpt nonlinear truss member buckling function\n"
        @test NonconvexCore.getdim(member) == 1
        val = member(PseudoDensities(x))
        @test val ≈ _truss_member_aggregate_reference(:ks, member.ratios, 30.0, 1.0) - 1.0 rtol =
            1e-10
        @test all(member.axial_forces .< 0)
        @test all(member.capacities .> 0)
        # Euler capacity of a pin-ended bar (K_eff = 1), L0 = sqrt(2).
        @test all(c -> isapprox(c, π^2 * EI / 2.0; rtol=1e-10), member.capacities)
        @test member.ratios ≈ -member.axial_forces ./ member.capacities rtol = 1e-10
        gx = Zygote.gradient(z -> member(PseudoDensities(z)), x)[1]
        gfd = _stab_centered_fd(z -> member(PseudoDensities(z)), x)
        @test gx ≈ gfd rtol = 1e-4 atol = 1e-6
        @test gx[1] != gx[2]

        # Radius of gyration and effective length factor paths.
        E, A, r = 2.0, 1.0, 0.1
        member_r = TrussMemberBucklingFun(
            solver;
            radius_of_gyration=r,
            effective_length_factor=0.7,
            aggregate=:max,
            margin=1.0,
        )
        member_r(PseudoDensities(x))
        @test all(
            c -> isapprox(c, π^2 * E * A * r^2 / (0.7 * sqrt(2))^2; rtol=1e-10),
            member_r.capacities,
        )
        @test member_r.value ≈ maximum(member_r.ratios) - 1.0 rtol = 1e-10
        member_p = TrussMemberBucklingFun(
            solver; bending_stiffness=EI, aggregate=:pnorm, margin=1.0, p_norm=4.0
        )
        vp = member_p(PseudoDensities(x))
        @test vp ≈ sum(r -> r^4, member_p.ratios)^(1 / 4) - 1.0 rtol = 1e-10
        @test getpenalty(member).p == 1.0
        @test setpenalty!(member, 2.0) === solver
        @test getpenalty(member).p == 2.0
        @test getprevpenalty(member).p == 1.0

        @test_throws "only defined for TrussProblem" TrussMemberBucklingFun(
            _stab_continuum_setup()[2]; bending_stiffness=EI
        )
        @test_throws "requires bending_stiffness" TrussMemberBucklingFun(solver)
        @test_throws "not both" TrussMemberBucklingFun(
            solver; bending_stiffness=EI, radius_of_gyration=0.1
        )
        @test_throws "bending_stiffness entries must be positive" TrussMemberBucklingFun(
            solver; bending_stiffness=0.0
        )
        @test_throws "bending_stiffness has length" TrussMemberBucklingFun(
            solver; bending_stiffness=[0.01, 0.02, 0.03]
        )
        @test_throws "aggregate must be" TrussMemberBucklingFun(
            solver; bending_stiffness=EI, aggregate=:bad
        )
        @test_throws "effective_length_factor" TrussMemberBucklingFun(
            solver; bending_stiffness=EI, effective_length_factor=0.0
        )
    end

    @testset "Nonlinear critical-load continuation and constraint" begin
        a, h, E, A = 1.0, 1.0, 2.0, 1.0
        L0 = hypot(a, h)
        # Two-bar toggle under unit downward reference load. The equilibrium
        # branch has a limit point at the maximum of P(v) below.
        function pload(v)
            L = hypot(a, h + v)
            lam = L / L0
            Pa = E / 2 * lam * (lam^2 - 1)
            return -2A * Pa * (h + v) / L
        end
        vgrid = range(-h + 0.02, 0.0; length=20_001)
        Pmax = maximum(pload.(vgrid))
        problem = _two_bar_problem(1.0)
        solver = NonlinearFEASolver(
            problem; load_steps=1, newton_tol=1e-10, penalty=PowerPenaltyFun(1.0), xmin=0.0
        )
        x = ones(2)
        solver.vars .= x
        result = nonlinear_critical_load(
            solver;
            initial_step=0.1,
            min_step=1e-4,
            tol=1e-5,
            max_bisections=30,
            max_steps=500,
        )
        @test result.converged
        @test result.load_factor_lower <= result.load_factor <= result.load_factor_upper
        @test result.load_factor ≈ Pmax rtol = 2e-4
        @test result.eigenvalue > 0
        @test result.iterations > 0
        @test solver.load_factor ≈ result.load_factor_lower atol = 1e-8

        cfun = NonlinearCriticalLoadFun(
            solver;
            required_factor=result.load_factor + 0.05,
            initial_step=0.1,
            min_step=1e-4,
            tol=1e-5,
            max_bisections=30,
            max_steps=500,
        )
        @test sprint(show, MIME("text/plain"), cfun) ==
            "TopOpt nonlinear critical-load constraint function\n"
        @test NonconvexCore.getdim(cfun) == 1
        cv = cfun(PseudoDensities(x))
        @test cv > 0
        @test cfun.critical_load ≈ result.load_factor rtol = 1e-3
        @test cfun.value == cfun.required_factor - cfun.critical_load
        cfeas = NonlinearCriticalLoadFun(
            solver; required_factor=0.1, initial_step=0.1, min_step=1e-4, tol=1e-4
        )
        @test cfeas(PseudoDensities(x)) < 0
        # Critical-load sensitivity is symmetric for the symmetric two-bar
        # benchmark (the centered-difference pullback is finite and equal).
        gcrit = Zygote.gradient(z -> cfun(PseudoDensities(z)), x)[1]
        @test length(gcrit) == 2
        @test all(isfinite, gcrit)
        @test gcrit[1] ≈ gcrit[2] rtol = 2e-2
        # Fold sensitivity agrees with centered finite differences at tighter
        # continuation tolerance.
        cfun_fd = NonlinearCriticalLoadFun(
            solver;
            required_factor=result.load_factor + 0.05,
            initial_step=0.1,
            min_step=1e-6,
            tol=1e-7,
            max_bisections=50,
            max_steps=1000,
        )
        hfd = 1e-4
        xp = [1.0 + hfd, 1.0]
        xm = [1.0 - hfd, 1.0]
        fd = (cfun_fd(PseudoDensities(xp)) - cfun_fd(PseudoDensities(xm))) / (2hfd)
        @test gcrit[1] ≈ fd rtol = 2e-3
        # Continuous dependence on a symmetric design perturbation.
        @test_throws "initial_step must be positive" nonlinear_critical_load(
            solver; initial_step=-0.1
        )
    end
end
