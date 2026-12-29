using Enzyme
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

const REV = Enzyme.Reverse
const REV_RA = Enzyme.set_runtime_activity(Enzyme.Reverse)

# Call Enzyme directly with stateless top-level functions and explicit `Const`
# context arguments (no closures or `function_annotation=Const` needed).
function _check_enzyme_vs_zygote(f, x, ctx...; mode=REV, rtol=1e-10, atol=1e-12)
    gz = Zygote.gradient(z -> f(z, ctx...), x)[1]
    dx = Enzyme.make_zero(x)
    Enzyme.autodiff(mode, f, Active, Duplicated(copy(x), dx), map(Const, ctx)...)
    @test all(isfinite, dx)
    @test dx ≈ gz rtol = rtol atol = atol
    return dx
end

_eval_pd(z, op) = op(PseudoDensities(z))
_eval_pd_twice(z, op) = op(PseudoDensities(z)) + 0.7 * op(PseudoDensities(0.8 .* z))
_eval_pd_dot(z, op, w) = dot(w, op(PseudoDensities(z)).x)
_eval_vec_dot(z, op, w) = dot(w, op(z))
_eval_rep_dot(z, op, w) = dot(w, op(z).x)
_eval_disp_dot(z, op, w) = dot(w, op(PseudoDensities(z)).u)
function _eval_disp_dot_twice(z, op, w)
    return dot(w, op(PseudoDensities(z)).u) + 0.7 * dot(w, op(PseudoDensities(0.8 .* z)).u)
end
_eval_temp_dot(z, op, w) = dot(w, op(PseudoDensities(z)).data)
_eval_vec_pd_dot(z, op, w) = dot(w, op(PseudoDensities(z)))
_eval_composed_pd(z, outer, inner) = outer(inner(PseudoDensities(z)))
_eval_stress_sum(u, st) = sum(sum, st(TopOpt.Functions.DisplacementResult(u)))
_eval_ek_sum(z, ek) = sum(sum, ek(PseudoDensities(z)))
_eval_ak_dot(z, ak, ek, W) = dot(W, Matrix(ak(ek(PseudoDensities(z)))))
_eval_sand_x(z, rf, u) = sum(abs2, rf(u, PseudoDensities(z)))
_eval_sand_u(u, rf, px) = sum(abs2, rf(u, px))
_eval_elem_res_x(z, arf, erf, u) = sum(abs2, arf(erf(u, PseudoDensities(z))))

function _mutating_filter_comp(z, comp)
    y = similar(z)
    for i in eachindex(z)
        left = i > firstindex(z) ? z[i - 1] : z[i]
        right = i < lastindex(z) ? z[i + 1] : z[i]
        y[i] = 0.25 * left + 0.5 * z[i] + 0.25 * right
    end
    return comp(PseudoDensities(y))
end

@testset "Enzyme support" begin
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
        _check_enzyme_vs_zygote(_eval_pd, x, vol)

        for kernel in (:two_stage, :cone, :gaussian, :constant)
            flt = DensityFilterFun(solver; rmin=2.0, kernel)
            _check_enzyme_vs_zygote(_eval_pd_dot, x, flt, w)
        end

        bf = BilateralDensityFilterFun(solver; rmin=2.0)
        _check_enzyme_vs_zygote(_eval_pd_dot, x, bf, w)

        for op in (:dilate, :erode, :open, :close)
            mf = MorphologyFilterFun(solver; rmin=2.0, operation=op, β=4.0)
            _check_enzyme_vs_zygote(_eval_pd_dot, x, mf, w)
        end

        proj = HeavisideProjectionFun(5.0)
        _check_enzyme_vs_zygote(_eval_pd_dot, x, proj, w; mode=REV_RA)

        pflt = ProjectedDensityFilterFun(
            solver; rmin=2.0, projection=HeavisideProjectionFun(4.0)
        )
        _check_enzyme_vs_zygote(_eval_pd_dot, x, pflt, w; mode=REV_RA)

        per = PerimeterFun(solver)
        _check_enzyme_vs_zygote(_eval_pd, x, per)

        black = falses(n)
        white = falses(n)
        black[1:2] .= true
        white[3:4] .= true
        fep = FixedElementProjectorFun(n, black, white)
        x_free = clamp.(0.3 .+ 0.5 .* rand(n - 4), 0.1, 0.9)
        _check_enzyme_vs_zygote(_eval_vec_dot, x_free, fep, w)

        bs = BSplineDensityMap(problem; spans=(3, 2))
        x_bs = clamp.(0.3 .+ 0.5 .* rand(design_dimension(bs)), 0.1, 0.9)
        _check_enzyme_vs_zygote(_eval_rep_dot, x_bs, bs, w)

        cap = CapsuleDensityMap(problem; nfeatures=2, interface_width=0.5)
        x_cap = clamp.(0.3 .+ 0.5 .* rand(design_dimension(cap)), 0.1, 0.9)
        _check_enzyme_vs_zygote(_eval_rep_dot, x_cap, cap, w)

        mmc = MorphableComponentDensityMap(problem; ncomponents=2)
        x_mmc = [1.5, 1.0, 0.8, 0.3, 0.3, 0.2, 4.0, 2.0, 0.8, 0.3, 0.3, -0.3]
        _check_enzyme_vs_zygote(_eval_rep_dot, x_mmc, mmc, w; mode=REV_RA)

        ls = LevelSetAreaFractionsFun(problem)
        phi = randn(ls.n_nodes)
        _check_enzyme_vs_zygote(_eval_rep_dot, phi, ls, w)

        srep = SymmetricDensityRepresentation(problem; axes=1)
        x_sym = clamp.(0.3 .+ 0.5 .* rand(design_dimension(srep)), 0.1, 0.9)
        _check_enzyme_vs_zygote(_eval_rep_dot, x_sym, srep, w)

        # StressTensorFun matches its analytic rrule even when Dirichlet DOFs are zero.
        solver.vars .= x
        solver()
        u0 = copy(solver.u)
        st = StressTensorFun(solver)
        _check_enzyme_vs_zygote(_eval_stress_sum, u0, st)
    end

    @testset "Custom mutating user filter composed with ComplianceFun" begin
        comp = ComplianceFun(solver)
        ge = Enzyme.make_zero(x)
        Enzyme.autodiff(
            REV, _mutating_filter_comp, Active, Duplicated(copy(x), ge), Const(comp)
        )
        # Verify against centered finite differences (Zygote cannot trace mutation).
        h = 1e-6
        gfd = similar(x)
        for i in eachindex(x)
            xp = copy(x)
            xm = copy(x)
            xp[i] += h
            xm[i] -= h
            gfd[i] =
                (_mutating_filter_comp(xp, comp) - _mutating_filter_comp(xm, comp)) / (2h)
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

        _check_enzyme_vs_zygote(_eval_pd, x, comp)
        _check_enzyme_vs_zygote(_eval_pd_twice, x, comp)
        _check_enzyme_vs_zygote(_eval_disp_dot, x, disp, w_disp)
        _check_enzyme_vs_zygote(_eval_disp_dot_twice, x, disp, w_disp)
        _check_enzyme_vs_zygote(_eval_pd, x, spf)
        _check_enzyme_vs_zygote(_eval_composed_pd, x, comp, sf)
        _check_enzyme_vs_zygote(_eval_composed_pd, x, comp, hf)

        # ElementKFun & AssembleKFun
        ek = ElementKFun(solver)
        ak = AssembleKFun(problem)
        W = randn(size(ak.K))
        _check_enzyme_vs_zygote(_eval_ek_sum, x, ek)
        _check_enzyme_vs_zygote(_eval_ak_dot, x, ak, ek, W)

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
        _check_enzyme_vs_zygote(_eval_pd, x, tc)
        _check_enzyme_vs_zygote(_eval_temp_dot, x, tf, w_temp)

        # Multi-load MeanComplianceFun & BlockComplianceFun
        F_ml = sparse(
            hcat(solver.elementinfo.fixedload, 2.0 .* solver.elementinfo.fixedload)
        )
        ml_prob = MultiLoad(problem, F_ml)
        ml_sol = FEASolver(DirectSolver, ml_prob; xmin=0.001, penalty=PowerPenaltyFun(2.0))
        mc = MeanComplianceFun(ml_prob, ml_sol; method=:exact)
        bc = BlockComplianceFun(ml_prob, ml_sol; method=:exact)
        w_bc = randn(length(bc(px)))
        _check_enzyme_vs_zygote(_eval_pd, x, mc)
        _check_enzyme_vs_zygote(_eval_vec_pd_dot, x, bc, w_bc)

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
        _check_enzyme_vs_zygote(_eval_pd, xeig, eigf)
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

        _check_enzyme_vs_zygote(_eval_pd, xnl, nl_comp)
        _check_enzyme_vs_zygote(_eval_disp_dot, xnl, nl_disp, w_nld)

        out_dof = nl_sol.free_dofs[end]
        out_disp = OutputDisplacementFun(nl_sol; output_dofs=[out_dof])
        _check_enzyme_vs_zygote(_eval_pd, xnl, out_disp)

        nl_spn = NonlinearStressPNormFun(
            nl_sol; measure=:cauchy, p=3.0, weight_exponent=1.0, area_threshold=0.0
        )
        _check_enzyme_vs_zygote(_eval_pd, xnl, nl_spn)

        # 2-argument SAND residual w.r.t. both x and u
        rf = NonlinearResidualFun(nl_sol)
        su = nl_sol.u[nl_sol.free_dofs] .+ 1e-3 .* sin.(1:length(nl_sol.free_dofs))
        _check_enzyme_vs_zygote(_eval_sand_x, xnl, rf, su)
        _check_enzyme_vs_zygote(_eval_sand_u, su, rf, pxnl)

        # ElementResidualFun + AssembleResidualFun
        erf = ElementResidualFun(nl_sol)
        arf = AssembleResidualFun(nl_prob)
        u_full = copy(nl_sol.u)
        u_full[nl_sol.free_dofs] .+= 1e-3
        _check_enzyme_vs_zygote(_eval_elem_res_x, xnl, arf, erf, u_full)
    end

    @testset "DifferentiationInterface bare AutoEnzyme() and BESO" begin
        comp = ComplianceFun(solver)
        flt = DensityFilterFun(solver; rmin=2.0)
        vol = VolumeFun(solver)

        # Bare AutoEnzyme() works with zero function_annotation when contexts are
        # passed via DI.Constant.
        val_e, g_e = DI.value_and_gradient(
            _eval_composed_pd, AutoEnzyme(), x, DI.Constant(comp), DI.Constant(flt)
        )
        g_z = Zygote.gradient(z -> comp(flt(PseudoDensities(z))), x)[1]
        @test val_e ≈ comp(flt(px))
        @test g_e ≈ g_z rtol = 1e-10

        val_v, g_v = DI.value_and_gradient(_eval_pd, AutoEnzyme(), x, DI.Constant(vol))
        @test val_v ≈ vol(px)
        @test g_v ≈ Zygote.gradient(z -> vol(PseudoDensities(z)), x)[1] rtol = 1e-10

        # BESO with a nonlinear filter works under bare AutoEnzyme().
        p_beso = PointLoadCantilever((6, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        s_beso = FEASolver(DirectSolver, p_beso; xmin=0.001)
        comp_b = ComplianceFun(s_beso)
        vol_b = VolumeFun(s_beso)
        bflt = BilateralDensityFilterFun(s_beso; rmin=2.0)

        old_backend = NonconvexCore.get_ad_backend()
        try
            NonconvexCore.set_ad_backend!(AutoEnzyme())
            beso = BESO(comp_b, vol_b, 0.5, bflt; maxiter=3, tol=0.1, p=1.0)
            res = beso(fill(0.5, length(s_beso.vars)))
            @test isfinite(res.objval)
        finally
            NonconvexCore.set_ad_backend!(old_backend)
        end
    end
end
