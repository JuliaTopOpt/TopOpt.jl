using Test
using TopOpt
using LinearAlgebra
using Zygote
using ChainRulesCore
using Random
using StaticArrays
using TopOpt.Utilities: getpenalty, getprevpenalty

function _nl_centered_fd(f, x; h=1e-6)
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

function _nonlinear_test_setup(; force=1e-4, nels=(2, 2), load_steps=1)
    problem = PointLoadCantilever(nels, (0.5, 0.5), 1.0, 0.3, force; planestress=true)
    model = StVenantKirchhoff(1.0, 0.3; planestress=true)
    solver = NonlinearFEASolver(
        problem;
        model,
        load_steps=load_steps,
        newton_tol=1e-10,
        penalty=PowerPenaltyFun(2.0),
        xmin=0.01,
    )
    x = [0.55, 0.78, 0.62, 0.91]
    return problem, solver, x
end

@testset "Nonlinear NAND functions" begin
    @testset "NonlinearDisplacementFun and DisplacementFun dispatch" begin
        problem, solver, x = _nonlinear_test_setup()
        disp = DisplacementFun(solver)
        @test disp isa NonlinearDisplacementFun
        @test disp isa TopOpt.Functions.AbstractFunction
        xd = PseudoDensities(x)
        u = disp(xd)
        @test u isa TopOpt.Functions.DisplacementResult
        @test u.u ≈ solver.u rtol = 1e-12
        @test disp.fevals == 1
        @test sprint(show, MIME("text/plain"), disp) ==
            "TopOpt nonlinear displacement function\n"

        # Arbitrary output cotangent, including a nonzero entry on a fixed DOF
        # (fixed displacements are independent of the design and must be ignored).
        w = [(-1.0)^i * (0.3 + 0.1i) for i in 1:length(solver.u)]
        w[solver.fixed_dofs] .= 7.0
        f = z -> begin
            uu = DisplacementFun(solver)(PseudoDensities(z))
            dot(w, uu.u)
        end
        gz = Zygote.gradient(f, x)[1]
        gfd = _nl_centered_fd(f, x)
        @test gz ≈ gfd rtol = 1e-5 atol = 1e-8
        @test all(isfinite, gz)

        # Pullback remains tied to the forward design after another solve.
        u0, pb = ChainRulesCore.rrule(disp, PseudoDensities(x))
        disp(PseudoDensities(fill(0.3, length(x))))
        tangent = pb(TopOpt.Functions.DisplacementResult(w))[2]
        @test tangent.x ≈ gz rtol = 1e-9 atol = 1e-10

        @test_throws DimensionMismatch disp(PseudoDensities(ones(3)))
        bounded = NonlinearDisplacementFun(solver; maxfevals=0)
        @test_throws "maximum number of function evaluations" bounded(xd)
    end

    @testset "NonlinearComplianceFun" begin
        problem, solver, x = _nonlinear_test_setup()
        comp = NonlinearComplianceFun(solver)
        xd = PseudoDensities(x)
        val = comp(xd)
        @test val ≈ dot(solver.load_factor .* solver.external_load, solver.u) rtol = 1e-12
        @test comp.value == val
        grad0 = copy(comp.grad)
        @test length(comp.grad) == length(x)
        @test all(isfinite, comp.grad)
        @test NonconvexCore.getdim(comp) == 1
        @test sprint(show, MIME("text/plain"), comp) ==
            "TopOpt nonlinear compliance function\n"

        gz = Zygote.gradient(z -> NonlinearComplianceFun(solver)(PseudoDensities(z)), x)[1]
        gfd = _nl_centered_fd(z -> comp(PseudoDensities(z)), x)
        @test gz ≈ gfd rtol = 1e-5 atol = 1e-8
        @test gz ≈ grad0 rtol = 1e-12

        # The pullback uses the gradient from its own forward evaluation.
        out, pb = ChainRulesCore.rrule(comp, PseudoDensities(x))
        comp(PseudoDensities(fill(0.25, length(x))))
        grad_tangent = pb(2.0)[2]
        @test grad_tangent.x ≈ 2.0 .* gz rtol = 1e-10 atol = 1e-12

        # Small-strain limit approaches the linear ComplianceFun.
        p_small = PointLoadCantilever((2, 2), (0.5, 0.5), 1.0, 0.3, 1e-5; planestress=true)
        lin = FEASolver(DirectSolver, p_small; penalty=PowerPenaltyFun(2.0), xmin=0.01)
        lin_comp = ComplianceFun(lin)
        lin_val = lin_comp(PseudoDensities(x))
        nl = NonlinearFEASolver(
            p_small;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            load_steps=1,
            newton_tol=1e-12,
            penalty=PowerPenaltyFun(2.0),
            xmin=0.01,
        )
        nl_val = NonlinearComplianceFun(nl)(PseudoDensities(x))
        @test nl_val ≈ lin_val rtol = 2e-4

        @test getpenalty(comp).p == 2.0
        @test setpenalty!(comp, 3.0) === solver
        @test getpenalty(comp).p == 3.0
        @test getprevpenalty(comp).p == 2.0
        @test_throws DimensionMismatch comp(PseudoDensities(ones(3)))
    end

    @testset "CompliantMechanismFun linear and nonlinear" begin
        problem, solver, x = _nonlinear_test_setup()
        out_dof = Int(problem.force_dof)
        cm = CompliantMechanismFun(solver; output_dofs=[out_dof])
        xd = PseudoDensities(x)
        u = DisplacementFun(solver)(xd)
        val = cm(xd)
        @test val ≈ -u.u[out_dof] rtol = 1e-12
        @test NonconvexCore.getdim(cm) == 1
        @test sprint(show, MIME("text/plain"), cm) ==
            "TopOpt compliant mechanism function\n"

        gz = Zygote.gradient(z -> cm(PseudoDensities(z)), x)[1]
        gfd = _nl_centered_fd(z -> cm(PseudoDensities(z)), x)
        @test gz ≈ gfd rtol = 1e-5 atol = 1e-8

        # Weighted, scaled, and sign-flipped objective.
        cm_weighted = CompliantMechanismFun(
            solver;
            output_dofs=[out_dof, out_dof],
            output_weights=[1.0, 0.5],
            sign=1.0,
            scale=2.0,
        )
        @test cm_weighted(xd) ≈ 0.75 * u.u[out_dof] rtol = 1e-12
        gw = Zygote.gradient(z -> cm_weighted(PseudoDensities(z)), x)[1]
        gfdw = _nl_centered_fd(z -> cm_weighted(PseudoDensities(z)), x)
        @test gw ≈ gfdw rtol = 1e-5 atol = 1e-8

        # Pullback state snapshot.
        _, pb = ChainRulesCore.rrule(cm, PseudoDensities(x))
        cm(PseudoDensities(fill(0.2, length(x))))
        tangent = pb(1.0)[2]
        @test tangent.x ≈ gz rtol = 1e-10 atol = 1e-12

        # Linear solver uses the same function and adjoint composition.
        lin_solver = FEASolver(
            DirectSolver, problem; penalty=PowerPenaltyFun(2.0), xmin=0.01
        )
        cm_lin = CompliantMechanismFun(lin_solver; output_dofs=out_dof)
        @test cm_lin(PseudoDensities(x)) ≈ -DisplacementFun(lin_solver)(xd).u[out_dof] rtol =
            1e-12
        glin = Zygote.gradient(z -> cm_lin(PseudoDensities(z)), x)[1]
        glin_fd = _nl_centered_fd(z -> cm_lin(PseudoDensities(z)), x)
        @test glin ≈ glin_fd rtol = 1e-5 atol = 1e-8

        @test getpenalty(cm).p == 2.0
        @test setpenalty!(cm, 3.0) === solver
        @test getpenalty(cm).p == 3.0
        @test_throws "output_dofs must not be empty" CompliantMechanismFun(
            solver; output_dofs=Int[]
        )
        @test_throws "output DOF" CompliantMechanismFun(
            solver; output_dofs=length(solver.u) + 1
        )
        @test_throws "output_weights has length" CompliantMechanismFun(
            solver; output_dofs=[out_dof], output_weights=[1.0, 2.0]
        )
        @test_throws "sign must be finite" CompliantMechanismFun(
            solver; output_dofs=out_dof, sign=Inf
        )
        @test_throws "scale must be positive" CompliantMechanismFun(
            solver; output_dofs=out_dof, scale=0.0
        )
        @test_throws DimensionMismatch cm(PseudoDensities(ones(3)))
    end

    @testset "Two-bar truss nonlinear displacement (Bathe 1996)" begin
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
        stress = TrussStressFun(solver)
        @test stress isa NonlinearTrussStressFun
        xd = PseudoDensities(x)
        σ = stress(xd)
        @test σ ≈ fill(axial, 2) rtol = 1e-8
        gσ = Zygote.gradient(z -> sum(stress(PseudoDensities(z))), x)[1]
        gσ_fd = _nl_centered_fd(z -> sum(stress(PseudoDensities(z))), x)
        @test gσ ≈ gσ_fd rtol = 1e-5 atol = 1e-8
        disp = DisplacementFun(solver)
        u = disp(PseudoDensities(x))
        @test u[4] ≈ v_expected rtol = 1e-7
        @test abs(u[3]) < 1e-10
        # Output is apex y displacement; gradient wrt each bar density matches
        # centered finite differences of the nonlinear equilibrium.
        cm = CompliantMechanismFun(solver; output_dofs=4)
        gz = Zygote.gradient(z -> cm(PseudoDensities(z)), x)[1]
        gfd = _nl_centered_fd(z -> cm(PseudoDensities(z)), x)
        @test gz ≈ gfd rtol = 1e-5 atol = 1e-8
        @test gz[1] ≈ gz[2] rtol = 1e-5
    end
end
