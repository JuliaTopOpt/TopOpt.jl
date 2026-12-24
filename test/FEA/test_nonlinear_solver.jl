using Test
using TopOpt
using LinearAlgebra
using SparseArrays
using StaticArrays
using TopOpt.Utilities: getpenalty, getprevpenalty

function _boundary_component_dofs(problem, predicate, comp::Int)
    cell_dofs = problem.metadata.cell_dofs
    grid = problem.ch.dh.grid
    dim = TopOpt.TopOptProblems.getdim(problem)
    dofs = Set{Int}()
    for e in axes(cell_dofs, 2)
        for (a, nid) in enumerate(grid.cells[e].nodes)
            predicate(grid.nodes[nid].x) || continue
            push!(dofs, cell_dofs[(a - 1) * dim + comp, e])
        end
    end
    return sort!(collect(dofs))
end

function _node_component_dof(problem, nid::Int, comp::Int)
    cell_dofs = problem.metadata.cell_dofs
    grid = problem.ch.dh.grid
    dim = TopOpt.TopOptProblems.getdim(problem)
    for e in axes(cell_dofs, 2)
        nodes = grid.cells[e].nodes
        localnode = findfirst(==(nid), nodes)
        localnode === nothing && continue
        return cell_dofs[(localnode - 1) * dim + comp, e]
    end
    return throw(ArgumentError("node $nid is not connected to any cell"))
end

function _affine_problem(F::AbstractMatrix; planestress::Bool=false)
    grid = RectilinearGrid((1, 1), (1.0, 1.0))
    ufun =
        (x, t) ->
            [F[1, 1] * x[1] + F[1, 2] * x[2] - x[1], F[2, 1] * x[1] + F[2, 2] * x[2] - x[2]]
    return ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> true, 1:2, ufun)], loads=[], planestress=planestress
    )
end

function _residual_tangent(s::NonlinearFEASolver, u; load_factor=1.0)
    r, K = TopOpt.FEA._nonlinear_residual_and_tangent!(s, u, load_factor)
    return copy(r), Matrix(K)
end

@testset "NonlinearFEASolver" begin
    @testset "Finite-strain homogeneous patch test (Bathe 1996)" begin
        # A homogeneous deformation of a unit Q4 element produces constant
        # first Piola stress P. Summing nodal internal forces on the right and
        # top reference edges must reproduce P[:,1] and P[:,2] respectively.
        F = [1.15 0.08; -0.04 0.95]
        problem = _affine_problem(F)
        models = (
            StVenantKirchhoff(1.0, 0.3),
            StVenantKirchhoff(1.0, 0.3; planestress=true),
            NeoHookean(0.5, 1.2),
            MooneyRivlin(0.4, 0.15, 1.2),
            Yeoh(0.4, 0.05, 0.01, 1.2),
            ArrudaBoyce(0.5, 2.5, 1.2),
        )
        for model in models
            solver = NonlinearFEASolver(
                problem;
                model,
                load_steps=1,
                newton_tol=1e-10,
                penalty=PowerPenaltyFun(1.0),
                xmin=0.0,
            )
            fill!(solver.vars, 1.0)
            solver()
            @test solver.converged
            @test isempty(solver.free_dofs)
            # Check the exact affine displacement at every node.
            grid = problem.ch.dh.grid
            for (nid, node) in enumerate(grid.nodes)
                X = node.x
                ux = (F[1, 1] - 1) * X[1] + F[1, 2] * X[2]
                uy = F[2, 1] * X[1] + (F[2, 2] - 1) * X[2]
                dof_x = _node_component_dof(problem, nid, 1)
                dof_y = _node_component_dof(problem, nid, 2)
                @test solver.u[dof_x] ≈ ux atol = 1e-12
                @test solver.u[dof_y] ≈ uy atol = 1e-12
            end
            P = first_piola_stress(model, F)
            for comp in 1:2
                right = _boundary_component_dofs(problem, x -> abs(x[1] - 1) < 1e-9, comp)
                top = _boundary_component_dofs(problem, x -> abs(x[2] - 1) < 1e-9, comp)
                @test sum(solver.residual[right]) ≈ P[comp, 1] rtol = 1e-9 atol = 1e-11
                @test sum(solver.residual[top]) ≈ P[comp, 2] rtol = 1e-9 atol = 1e-11
            end
            K = Matrix(solver.tangent)
            @test K ≈ transpose(K) rtol = 1e-10 atol = 1e-11
            @test all(isfinite, K)
        end
        # Check the consistent tangent by finite-differencing the full residual
        # at the affine state for two representative hyperelastic laws.
        for model in (StVenantKirchhoff(1.0, 0.3), NeoHookean(0.5, 1.2))
            solver = NonlinearFEASolver(
                problem; model, load_steps=1, newton_tol=1e-10, xmin=0.0
            )
            fill!(solver.vars, 1.0)
            solver()
            u = copy(solver.u)
            _, K = _residual_tangent(solver, u)
            H = zeros(size(K))
            h = 1e-6
            for j in eachindex(u)
                up = copy(u)
                um = copy(u)
                up[j] += h
                um[j] -= h
                rp, _ = _residual_tangent(solver, up)
                rm, _ = _residual_tangent(solver, um)
                H[:, j] = (rp - rm) / (2h)
            end
            @test K ≈ H rtol = 1e-6 atol = 1e-7
        end
    end

    @testset "Small-strain limit and geometrically nonlinear cantilever" begin
        # Small load: the geometrically nonlinear St. Venant–Kirchhoff solver
        # must approach the linear FEASolver (Buhl, Pedersen & Sigmund 2000).
        small = PointLoadCantilever((4, 2), (0.5, 0.5), 1.0, 0.3, 1e-6; planestress=true)
        lin = FEASolver(DirectSolver, small; xmin=0.0, penalty=PowerPenaltyFun(1.0))
        fill!(lin.vars, 1.0)
        lin()
        nl = NonlinearFEASolver(
            small;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            load_steps=1,
            newton_tol=1e-11,
            xmin=0.0,
            penalty=PowerPenaltyFun(1.0),
        )
        fill!(nl.vars, 1.0)
        nl()
        @test norm(nl.u - lin.u) / norm(lin.u) < 2e-4

        # Moderate-load cantilever from the geometrically nonlinear TO
        # literature: equilibrium residual vanishes, the consistent tangent is
        # positive definite, and the response differs from linear theory.
        p = PointLoadCantilever((4, 2), (0.5, 0.5), 1.0, 0.3, 0.01; planestress=true)
        sol = NonlinearFEASolver(
            p;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            load_steps=10,
            newton_tol=1e-9,
            xmin=0.0,
            penalty=PowerPenaltyFun(1.0),
        )
        fill!(sol.vars, 1.0)
        @test solve_nonlinear!(sol) === sol
        @test sol.converged
        @test sol.load_factor == 1.0
        @test norm(sol.residual[sol.free_dofs]) < 1e-7
        @test length(sol.history) >= 1
        @test all(record -> record.residual_norm < 1e-7, sol.history)
        Kl = tangent_matrix(sol)
        @test minimum(eigvals(Kl)) > 0
        @test size(Kl) == (length(sol.free_dofs), length(sol.free_dofs))
        lin2 = FEASolver(DirectSolver, p; xmin=0.0, penalty=PowerPenaltyFun(1.0))
        fill!(lin2.vars, 1.0)
        lin2()
        @test norm(sol.u - lin2.u) / norm(lin2.u) > 1e-3
        @test norm(tangent_matrix(sol; free=false) - Symmetric(Matrix(sol.tangent))) < 1e-10
        # Elastic spring at the loaded DOF: equilibrium is restored with a
        # smaller displacement than the unspringed structure.
        spring_solver = NonlinearFEASolver(
            p;
            model=StVenantKirchhoff(1.0, 0.3; planestress=true),
            load_steps=10,
            newton_tol=1e-9,
            xmin=0.0,
            penalty=PowerPenaltyFun(1.0),
            springs=[(Int(p.force_dof), 0.01)],
        )
        fill!(spring_solver.vars, 1.0)
        spring_solver()
        @test norm(spring_solver.residual[spring_solver.free_dofs]) < 1e-7
        @test abs(spring_solver.u[Int(p.force_dof)]) < abs(sol.u[Int(p.force_dof)])
        # Tangent solve and transpose solve.
        rhs = randn(length(sol.u))
        lhs = zeros(length(sol.u))
        solve_tangent!(sol, lhs, rhs)
        @test all(iszero, lhs[sol.fixed_dofs])
        Kff = Matrix(sol.tangent[sol.free_dofs, sol.free_dofs])
        @test Kff * lhs[sol.free_dofs] ≈ rhs[sol.free_dofs] rtol = 1e-8
        lhs_t = zeros(length(sol.u))
        solve_tangent!(sol, lhs_t, rhs; transpose_tangent=true)
        @test Matrix(sol.tangent[sol.free_dofs, sol.free_dofs])' * lhs_t[sol.free_dofs] ≈
            rhs[sol.free_dofs] rtol = 1e-8
    end

    @testset "Nonlinear two-bar truss benchmark (Bathe 1996; Li et al. 2017)" begin
        a, h, E, A = 1.0, 1.0, 2.0, 1.0
        L0 = hypot(a, h)
        v_expected = -0.35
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
        solver = NonlinearFEASolver(problem; load_steps=20, newton_tol=1e-10)
        fill!(solver.vars, 1.0)
        solver()
        @test solver.converged
        @test norm(solver.residual[solver.free_dofs]) < 1e-8
        @test length(solver.history) == 20
        @test solver.u[4] ≈ v_expected rtol = 1e-8 atol = 1e-9
        @test abs(solver.u[3]) < 1e-10
        # Default truss model uses each bar's E from TrussProblem (E=2 here);
        # a linear solve at the same state must differ substantially.
        lin = FEASolver(DirectSolver, problem)
        fill!(lin.vars, 1.0)
        lin()
        @test abs(solver.u[4] - lin.u[4]) > 1e-2
        # Consistent truss tangent matches finite differences.
        u = copy(solver.u) .+ 0.01 .* randn(length(solver.u))
        u[solver.fixed_dofs] .= 0
        _, K = _residual_tangent(solver, u)
        H = zeros(size(K))
        hfd = 1e-6
        for j in eachindex(u)
            up = copy(u)
            um = copy(u)
            up[j] += hfd
            um[j] -= hfd
            rp, _ = _residual_tangent(solver, up)
            rm, _ = _residual_tangent(solver, um)
            H[:, j] = (rp - rm) / (2hfd)
        end
        @test K ≈ H rtol = 1e-7 atol = 1e-8
        @test K ≈ transpose(K) rtol = 1e-12 atol = 1e-12

        # Adaptive load stepping retries a failed step with a smaller increment.
        adaptive = NonlinearFEASolver(
            problem;
            load_steps=1,
            newton_maxiter=5,
            newton_tol=1e-10,
            adaptive_load_steps=true,
            max_cutbacks=10,
        )
        fill!(adaptive.vars, 1.0)
        adaptive()
        @test adaptive.converged
        @test any(record -> record.cutbacks > 0, adaptive.history)
        @test adaptive.load_factor == 1.0
        # Non-adaptive stepping fails fast with a descriptive error.
        failing = NonlinearFEASolver(
            problem;
            load_steps=1,
            newton_maxiter=1,
            newton_tol=1e-10,
            adaptive_load_steps=false,
        )
        fill!(failing.vars, 1.0)
        @test_throws "failed to converge at load factor" failing()
    end

    @testset "Boundary values, API validation, and penalty updates" begin
        grid = RectilinearGrid((1, 1), (1.0, 1.0))
        p = ElasticityProblem(
            grid,
            1.0,
            0.3;
            supports=[(x -> x[1] ≈ 0.0, 1, 0.1), (x -> true, 2, [0.0])],
            loads=[],
            planestress=true,
        )
        @test length(p.ch.inhomogeneities) == 6
        @test count(x -> x == 0.1, p.ch.inhomogeneities) == 2
        @test all(isfinite, p.ch.inhomogeneities)
        @test_throws "support value has length" ElasticityProblem(
            grid, 1.0, 0.3; supports=[(x -> true, 1:2, [1.0])]
        )
        @test_throws "support value" ElasticityProblem(
            grid, 1.0, 0.3; supports=[(x -> true, 1, Inf)]
        )
        @test_throws "support value function returned" ElasticityProblem(
            grid, 1.0, 0.3; supports=[(x -> true, 1:2, (x, t) -> [1.0])]
        )
        @test_throws "support value" ElasticityProblem(
            grid, 1.0, 0.3; supports=[(x -> true, 1, "bad")]
        )

        problem = PointLoadCantilever((2, 2), (0.5, 0.5), 1.0, 0.3, 1e-4; planestress=true)
        @test_throws "load_steps must be positive" NonlinearFEASolver(problem; load_steps=0)
        @test_throws "newton_maxiter must be positive" NonlinearFEASolver(
            problem; newton_maxiter=0
        )
        @test_throws "max_cutbacks must be nonnegative" NonlinearFEASolver(
            problem; max_cutbacks=-1
        )
        @test_throws "xmin must be finite and nonnegative" NonlinearFEASolver(
            problem; xmin=-1.0
        )
        @test_throws "newton_tol must be positive" NonlinearFEASolver(
            problem; newton_tol=0.0
        )
        @test_throws "penalty must be" NonlinearFEASolver(problem; penalty=3.0)
        @test_throws "TrussStVenantKirchhoff is a 1D bar model" NonlinearFEASolver(
            problem; model=TrussStVenantKirchhoff(1.0)
        )
        @test_throws "spring DOF" NonlinearFEASolver(problem; springs=[(0, 1.0)])
        @test_throws "spring stiffness" NonlinearFEASolver(problem; springs=[(1, -1.0)])
        solver = NonlinearFEASolver(problem; load_steps=1, newton_tol=1e-9)
        @test getpenalty(solver) isa PowerPenaltyFun
        @test setpenalty!(solver, 3.0) === solver
        @test getpenalty(solver).p == 3.0
        @test getprevpenalty(solver).p == 1.0
        @test setpenalty!(solver, PowerPenaltyFun(4.0)) === solver
        @test getpenalty(solver).p == 4.0
        @test_throws "expected an AbstractPenalty or a number" setpenalty!(solver, "bad")
        fill!(solver.vars, 1.0)
        solver()
        @test sprint(show, MIME("text/plain"), solver) ==
            "TopOpt nonlinear finite-element solver\n"
        @test_throws "initial_u has length" solve_nonlinear!(
            solver, 1.0; initial_u=zeros(length(solver.u) + 1)
        )
        @test_throws "load_factor must be finite" solve_nonlinear!(solver, NaN)
        @test_throws "load_factor must be nonzero" solve_nonlinear!(solver, 0.0)
        solve_nonlinear!(solver, 0.5)
        @test solver.load_factor == 0.5
        solver()
        @test solver.load_factor == 1.0
        u = copy(solver.u)
        r_full, _ = TopOpt.FEA._nonlinear_residual_and_tangent!(solver, u, 1.0)
        r_full = copy(r_full)
        r_no_tangent, _ = TopOpt.FEA._nonlinear_residual_and_tangent!(
            solver, u, 1.0; assemble_tangent=false
        )
        @test r_no_tangent ≈ r_full
    end
end
