using Test
using TopOpt
using LinearAlgebra
using Zygote
using TopOpt.FEA: _nonlinear_residual_and_tangent!

@testset "NonlinearFEASolver with deformation plasticity and damage" begin
    E, ν = 1.3, 0.3
    problem = PointLoadCantilever((4, 2), (0.5, 0.5), E, ν, 0.01; planestress=true)
    models = [
        "J2 deformation plasticity" =>
            J2DeformationPlasticity(E, ν, 0.05; hardening_modulus=0.2),
        "hyperelastic damage" => HyperelasticDamage(
            StVenantKirchhoff(E, ν; planestress=true);
            critical_energy=0.1,
            max_damage=0.8,
        ),
    ]
    for (name, model) in models
        solver = NonlinearFEASolver(
            problem;
            model,
            penalty=PowerPenaltyFun(1.0),
            xmin=0.0,
            load_steps=8,
            newton_tol=1e-9,
        )
        fill!(solver.vars, 1.0)
        @test solve_nonlinear!(solver) === solver
        @test solver.converged
        @test norm(solver.residual[solver.free_dofs]) < 1e-7
        @test minimum(eigvals(tangent_matrix(solver))) > 0
        @test all(record -> record.residual_norm < 1e-7, solver.history)

        # Consistent tangent action against a centered residual difference.
        u = copy(solver.u)
        r, K = _nonlinear_residual_and_tangent!(solver, u, 1.0)
        @test copy(r) == copy(solver.residual)
        Kmat = Matrix(K)
        direction = sin.(1:length(u))
        h = 1e-6
        rp, _ = _nonlinear_residual_and_tangent!(solver, u .+ h .* direction, 1.0)
        rp_copy = copy(rp)
        rm, _ = _nonlinear_residual_and_tangent!(solver, u .- h .* direction, 1.0)
        @test Kmat * direction ≈ (rp_copy - copy(rm)) / (2h) rtol = 1e-5 atol = 1e-7
        @test Kmat ≈ transpose(Kmat) rtol = 1e-8 atol = 1e-9

        # The equilibrium adjoint of NonlinearComplianceFun is still consistent.
        comp = NonlinearComplianceFun(solver)
        x = fill(0.8, getncells(problem))
        xd = PseudoDensities(x)
        value = comp(xd)
        @test isfinite(value)
        g = Zygote.gradient(z -> comp(PseudoDensities(z)), x)[1]
        d = sin.(1:length(x))
        h2 = 1e-5
        fd =
            (comp(PseudoDensities(x .+ h2 .* d)) - comp(PseudoDensities(x .- h2 .* d))) /
            (2h2)
        @test dot(g, d) ≈ fd rtol = 1e-5

        # Stress measures accept the new materials.
        σ = NonlinearStressTensorFun(solver; measure=:cauchy)(xd)
        @test length(σ) == getncells(problem)
        @test all(A -> size(A) == (3, 3) && all(isfinite, A), σ)
        @test name isa String
    end

    # Finite-strain plane stress wrapping composes with the new materials.
    model_ps = PlaneStressHyperelastic(
        J2DeformationPlasticity(E, ν, 0.05; hardening_modulus=0.2)
    )
    solver_ps = NonlinearFEASolver(
        problem;
        model=model_ps,
        penalty=PowerPenaltyFun(1.0),
        xmin=0.0,
        load_steps=8,
        newton_tol=1e-9,
    )
    fill!(solver_ps.vars, 1.0)
    solver_ps()
    @test solver_ps.converged
    σ_ps = NonlinearStressTensorFun(solver_ps; measure=:piola)(
        PseudoDensities(fill(0.8, getncells(problem)))
    )
    @test all(A -> abs(A[3, 3]) < 1e-9, σ_ps)

    # End-to-end topology optimization with a nonlinear material model.
    opt_problem = PointLoadCantilever((3, 2), (0.5, 0.5), E, ν, 0.01; planestress=true)
    opt_solver = NonlinearFEASolver(
        opt_problem;
        model=J2DeformationPlasticity(E, ν, 0.05; hardening_modulus=0.2),
        penalty=PowerPenaltyFun(1.0),
        xmin=0.05,
        load_steps=4,
        newton_tol=1e-7,
        max_cutbacks=12,
    )
    opt_filter = DensityFilterFun(opt_solver; rmin=1.0)
    opt_comp = NonlinearComplianceFun(opt_solver)
    opt_vol = VolumeFun(opt_solver)
    nopt = getncells(opt_problem)
    x0 = fill(0.5, nopt)
    phys = x -> opt_filter(PseudoDensities(x))
    initial_compliance = opt_comp(phys(x0))
    opt_model = Model(x -> opt_comp(phys(x)))
    addvar!(opt_model, fill(0.05, nopt), ones(nopt))
    add_ineq_constraint!(opt_model, x -> opt_vol(phys(x)) - 0.5)
    opt_result = optimize(
        opt_model,
        MMA87(),
        x0;
        options=MMAOptions(;
            verbose=false, maxiter=5, s_init=0.2, tol=Tolerance(; kkt=1e-3, f=1e-4, x=1e-4)
        ),
    )
    x_opt = opt_result.minimizer
    @test all(0.05 .<= x_opt .<= 1.0 + 1e-8)
    @test opt_vol(phys(x_opt)) <= 0.5 + 1e-3
    @test opt_comp(phys(x_opt)) <= initial_compliance + 1e-12
end
