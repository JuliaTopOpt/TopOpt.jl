using Enzyme
using EnzymeCore
using TopOpt
using TopOpt.Functions
using TopOpt.CheqFilters
using TopOpt.LevelSet
using TopOpt.Utilities
using ADTypes: AutoEnzyme
using DifferentiationInterface
const DI = DifferentiationInterface
using LinearAlgebra: dot
using NonconvexCore
using Random: Random
using SparseArrays: sparse
using Test
using Zygote

const ENZ = AutoEnzyme(; mode=Enzyme.Reverse, function_annotation=EnzymeCore.Const)
const ENZ_RA = AutoEnzyme(;
    mode=Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation=EnzymeCore.Const
)

function _check_enzyme_vs_zygote(f, x; backend=ENZ, rtol=1e-10, atol=1e-12)
    gz = Zygote.gradient(f, x)[1]
    ge = DI.gradient(f, backend, x)
    @test all(isfinite, ge)
    @test ge ≈ gz rtol = rtol atol = atol
    return ge
end

@testset "TopOptEnzymeCoreExt" begin
    @test Base.get_extension(TopOpt, :TopOptEnzymeCoreExt) !== nothing

    Random.seed!(42)

    problem = PointLoadCantilever((6, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(2.0))
    n = length(solver.vars)
    x = clamp.(0.3 .+ 0.5 .* rand(n), 0.1, 0.9)
    px = PseudoDensities(x)
    w = randn(n)

    @testset "Return-type inference for scalar solver functors" begin
        comp = ComplianceFun(solver)
        @test Base.return_types(comp, (typeof(px),)) == Any[Float64]

        F_ml = sparse(
            hcat(solver.elementinfo.fixedload, 2.0 .* solver.elementinfo.fixedload)
        )
        ml_prob = MultiLoad(problem, F_ml)
        ml_sol = FEASolver(DirectSolver, ml_prob; xmin=0.001, penalty=PowerPenaltyFun(2.0))
        mc = MeanComplianceFun(ml_prob, ml_sol; method=:exact)
        @test Base.return_types(mc, (typeof(px),)) == Any[Float64]

        heat_prob = HeatConductionProblem(
            (4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 1.0)
        )
        heat_sol = FEASolver(
            DirectSolver, heat_prob; xmin=0.001, penalty=PowerPenaltyFun(2.0)
        )
        tc = ThermalComplianceFun(heat_sol)
        @test Base.return_types(tc, (typeof(px),)) == Any[Float64]

        spf = StressPNormFun(solver; p=3.0)
        @test Base.return_types(spf, (typeof(px),)) == Any[Float64]
    end

    @testset "Native zero-rule differentiation of pure-Julia TopOpt operators" begin
        vol = VolumeFun(solver)
        _check_enzyme_vs_zygote(z -> vol(PseudoDensities(z)), x)

        for kernel in (:two_stage, :cone, :gaussian, :constant)
            flt = DensityFilterFun(solver; rmin=2.0, kernel)
            _check_enzyme_vs_zygote(z -> dot(w, flt(PseudoDensities(z)).x), x)
        end

        bf = BilateralDensityFilterFun(solver; rmin=2.0)
        _check_enzyme_vs_zygote(z -> dot(w, bf(PseudoDensities(z)).x), x)

        for op in (:dilate, :erode, :open, :close)
            mf = MorphologyFilterFun(solver; rmin=2.0, operation=op, β=4.0)
            _check_enzyme_vs_zygote(z -> dot(w, mf(PseudoDensities(z)).x), x)
        end

        proj = HeavisideProjectionFun(5.0)
        _check_enzyme_vs_zygote(z -> dot(w, proj(PseudoDensities(z)).x), x; backend=ENZ_RA)

        pflt = ProjectedDensityFilterFun(
            solver; rmin=2.0, projection=HeavisideProjectionFun(4.0)
        )
        _check_enzyme_vs_zygote(z -> dot(w, pflt(PseudoDensities(z)).x), x; backend=ENZ_RA)

        per = PerimeterFun(solver)
        _check_enzyme_vs_zygote(z -> per(PseudoDensities(z)), x)

        black = falses(n)
        white = falses(n)
        black[1:2] .= true
        white[3:4] .= true
        fep = FixedElementProjectorFun(n, black, white)
        x_free = clamp.(0.3 .+ 0.5 .* rand(n - 4), 0.1, 0.9)
        _check_enzyme_vs_zygote(zf -> dot(w, fep(zf)), x_free)

        bs = BSplineDensityMap(problem; spans=(3, 2))
        x_bs = clamp.(0.3 .+ 0.5 .* rand(design_dimension(bs)), 0.1, 0.9)
        _check_enzyme_vs_zygote(z -> dot(w, bs(z).x), x_bs)

        cap = CapsuleDensityMap(problem; nfeatures=2, interface_width=0.5)
        x_cap = clamp.(0.3 .+ 0.5 .* rand(design_dimension(cap)), 0.1, 0.9)
        _check_enzyme_vs_zygote(z -> dot(w, cap(z).x), x_cap)

        mmc = MorphableComponentDensityMap(problem; ncomponents=2)
        x_mmc = [1.5, 1.0, 0.8, 0.3, 0.3, 0.2, 4.0, 2.0, 0.8, 0.3, 0.3, -0.3]
        _check_enzyme_vs_zygote(z -> dot(w, mmc(z).x), x_mmc; backend=ENZ_RA)

        ls = LevelSetAreaFractionsFun(problem)
        phi = randn(ls.n_nodes)
        _check_enzyme_vs_zygote(z -> dot(w, ls(z).x), phi)

        srep = SymmetricDensityRepresentation(problem; axes=1)
        x_sym = clamp.(0.3 .+ 0.5 .* rand(design_dimension(srep)), 0.1, 0.9)
        _check_enzyme_vs_zygote(z -> dot(w, srep(z).x), x_sym)

        # StressTensorFun matches its analytic rrule even when Dirichlet DOFs are zero.
        solver.vars .= x
        solver()
        u0 = copy(solver.u)
        st = StressTensorFun(solver)
        _check_enzyme_vs_zygote(
            u -> sum(sum, st(TopOpt.Functions.DisplacementResult(u))), u0
        )
    end

    @testset "Custom mutating user filter composed with ComplianceFun" begin
        comp = ComplianceFun(solver)
        function mutating_filter(z)
            y = similar(z)
            for i in eachindex(z)
                left = i > firstindex(z) ? z[i - 1] : z[i]
                right = i < lastindex(z) ? z[i + 1] : z[i]
                y[i] = 0.25 * left + 0.5 * z[i] + 0.25 * right
            end
            return PseudoDensities(y)
        end
        obj = z -> comp(mutating_filter(z))
        ge = DI.gradient(obj, ENZ, x)
        # Verify against centered finite differences (Zygote cannot trace mutation).
        h = 1e-6
        gfd = similar(x)
        for i in eachindex(x)
            xp = copy(x)
            xm = copy(x)
            xp[i] += h
            xm[i] -= h
            gfd[i] = (obj(xp) - obj(xm)) / (2h)
        end
        @test ge ≈ gfd rtol = 1e-5 atol = 1e-7
    end

    @testset "Solver, adjoint, heuristic, and PDE-filter EnzymeRules" begin
        comp = ComplianceFun(solver)
        disp = DisplacementFun(solver)
        spf = StressPNormFun(solver; p=3.0)
        sf = SensFilterFun(solver; rmin=2.0)
        hf = DensityFilterFun(solver; rmin=2.0, kernel=:helmholtz)

        w_disp = randn(length(disp(px).u))

        _check_enzyme_vs_zygote(z -> comp(PseudoDensities(z)), x)
        _check_enzyme_vs_zygote(
            z -> comp(PseudoDensities(z)) + 0.7 * comp(PseudoDensities(0.8 .* z)), x
        )
        _check_enzyme_vs_zygote(z -> dot(w_disp, disp(PseudoDensities(z)).u), x)
        _check_enzyme_vs_zygote(
            z ->
                dot(w_disp, disp(PseudoDensities(z)).u) +
                0.7 * dot(w_disp, disp(PseudoDensities(0.8 .* z)).u),
            x,
        )
        _check_enzyme_vs_zygote(z -> spf(PseudoDensities(z)), x)
        _check_enzyme_vs_zygote(z -> comp(sf(PseudoDensities(z))), x)
        _check_enzyme_vs_zygote(z -> comp(hf(PseudoDensities(z))), x)

        # ElementKFun & AssembleKFun
        ek = ElementKFun(solver)
        ak = AssembleKFun(problem)
        W = randn(size(ak.K))
        _check_enzyme_vs_zygote(z -> sum(sum, ek(PseudoDensities(z))), x)
        _check_enzyme_vs_zygote(z -> dot(W, Matrix(ak(ek(PseudoDensities(z))))), x)

        # Thermal compliance & temperature
        heat_prob = HeatConductionProblem(
            (6, 4), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 1.0)
        )
        heat_sol = FEASolver(
            DirectSolver, heat_prob; xmin=0.001, penalty=PowerPenaltyFun(2.0)
        )
        tc = ThermalComplianceFun(heat_sol)
        tf = TemperatureFun(heat_sol)
        w_temp = randn(length(tf(px).data))
        _check_enzyme_vs_zygote(z -> tc(PseudoDensities(z)), x)
        _check_enzyme_vs_zygote(z -> dot(w_temp, tf(PseudoDensities(z)).data), x)

        # Multi-load MeanComplianceFun & BlockComplianceFun
        F_ml = sparse(
            hcat(solver.elementinfo.fixedload, 2.0 .* solver.elementinfo.fixedload)
        )
        ml_prob = MultiLoad(problem, F_ml)
        ml_sol = FEASolver(DirectSolver, ml_prob; xmin=0.001, penalty=PowerPenaltyFun(2.0))
        mc = MeanComplianceFun(ml_prob, ml_sol; method=:exact)
        bc = BlockComplianceFun(ml_prob, ml_sol; method=:exact)
        w_bc = randn(length(bc(px)))
        _check_enzyme_vs_zygote(z -> mc(PseudoDensities(z)), x)
        _check_enzyme_vs_zygote(z -> dot(w_bc, bc(PseudoDensities(z))), x)

        # EigenfrequencyFun
        eig_prob = ElasticityProblem(
            RectilinearGrid((4, 2), (1.0, 1.0)),
            1.0,
            0.3;
            supports=[(pt -> abs(pt[1]) <= 1e-9, 1:2)],
            planestress=true,
        )
        eig_sol = FEASolver(
            DirectSolver, eig_prob; xmin=0.001, penalty=PowerPenaltyFun(2.0)
        )
        eigf = EigenfrequencyFun(eig_sol; mode=1)
        xeig = clamp.(0.3 .+ 0.5 .* rand(length(eig_sol.vars)), 0.1, 0.9)
        _check_enzyme_vs_zygote(z -> eigf(PseudoDensities(z)), xeig)
    end

    @testset "Nonlinear and 2-argument SAND EnzymeRules" begin
        nl_prob = PointLoadCantilever((2, 2), (0.5, 0.5), 1.0, 0.3, 1e-4; planestress=true)
        nl_model = StVenantKirchhoff(1.0, 0.3; planestress=true)
        nl_sol = NonlinearFEASolver(
            nl_prob;
            model=nl_model,
            load_steps=1,
            newton_tol=1e-10,
            penalty=PowerPenaltyFun(2.0),
            xmin=0.01,
        )
        xnl = [0.55, 0.78, 0.62, 0.91]
        pxnl = PseudoDensities(xnl)

        nl_comp = NonlinearComplianceFun(nl_sol)
        nl_disp = NonlinearDisplacementFun(nl_sol)
        u_nl = nl_disp(pxnl)
        w_nld = randn(length(u_nl.u))

        _check_enzyme_vs_zygote(z -> nl_comp(PseudoDensities(z)), xnl)
        _check_enzyme_vs_zygote(z -> dot(w_nld, nl_disp(PseudoDensities(z)).u), xnl)

        out_dof = nl_sol.free_dofs[end]
        out_disp = OutputDisplacementFun(nl_sol; output_dofs=[out_dof])
        _check_enzyme_vs_zygote(z -> out_disp(PseudoDensities(z)), xnl)

        nl_spn = NonlinearStressPNormFun(
            nl_sol; measure=:cauchy, p=3.0, weight_exponent=1.0, area_threshold=0.0
        )
        _check_enzyme_vs_zygote(z -> nl_spn(PseudoDensities(z)), xnl)

        # 2-argument SAND residual w.r.t. both x and u
        rf = NonlinearResidualFun(nl_sol)
        su = nl_sol.u[nl_sol.free_dofs] .+ 1e-3 .* sin.(1:length(nl_sol.free_dofs))
        _check_enzyme_vs_zygote(z -> sum(abs2, rf(su, PseudoDensities(z))), xnl)
        _check_enzyme_vs_zygote(u -> sum(abs2, rf(u, pxnl)), su)

        # ElementResidualFun + AssembleResidualFun
        erf = ElementResidualFun(nl_sol)
        arf = AssembleResidualFun(nl_prob)
        u_full = copy(nl_sol.u)
        u_full[nl_sol.free_dofs] .+= 1e-3
        _check_enzyme_vs_zygote(z -> sum(abs2, arf(erf(u_full, PseudoDensities(z)))), xnl)
    end

    @testset "BESO with nonlinear filter uses active NonconvexCore AD backend" begin
        p_beso = PointLoadCantilever((6, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        s_beso = FEASolver(DirectSolver, p_beso; xmin=0.001)
        comp = ComplianceFun(s_beso)
        vol = VolumeFun(s_beso)
        bflt = BilateralDensityFilterFun(s_beso; rmin=2.0)

        old_backend = NonconvexCore.get_ad_backend()
        try
            NonconvexCore.set_ad_backend!(ENZ)
            beso = BESO(comp, vol, 0.5, bflt; maxiter=3, tol=0.1, p=1.0)
            res = beso(fill(0.5, length(s_beso.vars)))
            @test isfinite(res.objval)
        finally
            NonconvexCore.set_ad_backend!(old_backend)
        end
    end
end
