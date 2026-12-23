using TopOpt, Test, LinearAlgebra, Random, Zygote, ChainRulesCore
using TopOpt: PseudoDensities, ndofs, Nonconvex
using TopOpt.TopOptProblems: getdh, rawmatrix, element_mass_matrices
using NonconvexCore: getdim, value_gradient
using Ferrite: add!, close!, update!, getnodeset, ConstraintHandler, Dirichlet, getncells

Random.seed!(2026)

function _eig_small_2d_problem(nels=(4, 2); celltype=:Linear, sizes=(1.0, 1.0))
    grid = RectilinearGrid(nels, sizes; celltype)
    return ElasticityProblem(
        grid, 1.0, 0.3; supports=[(x -> abs(x[1]) <= 1e-9, 1:2)], planestress=true
    )
end

function _eig_small_3d_problem(nels=(2, 2, 2); celltype=:Linear, sizes=(1.0, 1.0, 1.0))
    grid = RectilinearGrid(nels, sizes; celltype)
    return ElasticityProblem(grid, 1.0, 0.3; supports=[(x -> abs(x[1]) <= 1e-9, 1:3)])
end

function _eig_check_mass_matrix_properties(Mes, nel, dim, ndof_pc, density, cell_volume)
    @test length(Mes) == nel
    for Me in Mes
        @test size(Me) == (ndof_pc, ndof_pc)
        @test Me ≈ transpose(Me) rtol = 1e-12 atol = 1e-14
        @test all(>(0), eigvals(Symmetric(Me)))
        @test sum(Me) ≈ density * dim * cell_volume rtol = 1e-10
        for d in 1:dim
            inds = d:dim:ndof_pc
            @test sum(Me[inds, inds]) ≈ density * cell_volume rtol = 1e-10
        end
        translation = ones(ndof_pc)
        lumped = Me * translation
        @test sum(lumped) ≈ density * dim * cell_volume rtol = 1e-10
        for d in 1:dim
            @test sum(lumped[d:dim:end]) ≈ density * cell_volume rtol = 1e-10
        end
    end
    return nothing
end

function _eig_dense_generalized_reference(
    problem, solver, x; mass_penalty=LinearPenaltyFun(), mass_density=1
)
    T = eltype(solver.vars)
    ntotal = ndofs(getdh(problem))
    K = zeros(T, ntotal, ntotal)
    M = zeros(T, ntotal, ntotal)
    Mes0 = element_mass_matrices(problem; density=mass_density)
    cell_dofs = solver.elementinfo.metadata.cell_dofs
    penalty = TopOpt.Utilities.getpenalty(solver)
    xmin = solver.xmin
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(solver.elementinfo.Kes[i])
        Me = Mes0[i]
        ρK = TopOpt.Utilities.get_ρ(x[i], penalty, xmin)
        ρM = TopOpt.Utilities.get_ρ(x[i], mass_penalty, xmin)
        for b in axes(cell_dofs, 1), a in axes(cell_dofs, 1)
            da = cell_dofs[a, i]
            db = cell_dofs[b, i]
            K[da, db] += ρK * Ke[a, b]
            M[da, db] += ρM * Me[a, b]
        end
    end
    free = setdiff(1:ntotal, problem.ch.prescribed_dofs)
    Kff = Symmetric(K[free, free])
    Mff = Symmetric(M[free, free])
    vals = sort(eigvals(Kff, Mff))
    return vals, free, Kff, Mff
end

function _eig_centered_fd(f, x; h=1e-6)
    g = similar(x, float(eltype(x)))
    for i in eachindex(x)
        xp = copy(x)
        xm = copy(x)
        xp[i] += h
        xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2 * h)
    end
    return g
end

@testset "element_mass_matrices" begin
    @testset "2D linear" begin
        nels = (4, 2)
        sizes = (0.5, 0.25)
        problem = _eig_small_2d_problem(nels; sizes)
        density = 2.0
        Mes = element_mass_matrices(problem; density)
        cell_volume = prod(sizes)
        _eig_check_mass_matrix_properties(Mes, prod(nels), 2, 4 * 2, density, cell_volume)
        Mes_default = element_mass_matrices(problem)
        @test Mes_default[1] * density ≈ Mes[1] rtol = 1e-12
    end

    @testset "2D quadratic" begin
        nels = (2, 2)
        sizes = (0.5, 0.25)
        problem = _eig_small_2d_problem(nels; celltype=:Quadratic, sizes)
        density = 1.0
        Mes = element_mass_matrices(problem; density)
        cell_volume = prod(sizes)
        _eig_check_mass_matrix_properties(Mes, prod(nels), 2, 9 * 2, density, cell_volume)
    end

    @testset "3D linear" begin
        nels = (2, 2, 2)
        sizes = (0.5, 1.0, 0.25)
        problem = _eig_small_3d_problem(nels; sizes)
        density = 1.5
        Mes = element_mass_matrices(problem; density)
        cell_volume = prod(sizes)
        _eig_check_mass_matrix_properties(Mes, prod(nels), 3, 8 * 3, density, cell_volume)
    end

    @testset "Invalid density" begin
        problem = _eig_small_2d_problem((2, 2))
        for bad in (-1.0, 0.0, NaN, Inf, -Inf)
            @test_throws "density must be positive and finite" element_mass_matrices(
                problem; density=bad
            )
        end
        @test_throws "density must be a positive finite real number" element_mass_matrices(
            problem; density="not a density"
        )
    end
end

@testset "EigenfrequencyFun" begin
    @testset "Generalized eigenvalue and mode shape" begin
        nels = (4, 2)
        problem = _eig_small_2d_problem(nels)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        mass_penalty = PowerPenaltyFun(2.0)
        mass_density = 1.5
        mode = 1
        fun = EigenfrequencyFun(
            solver; mode, mass_penalty, mass_density, quantity=:eigenvalue
        )
        x = clamp.(rand(prod(nels)), 0.25, 0.95)
        λ = fun(PseudoDensities(x))
        refvals, free, Kff, Mff = _eig_dense_generalized_reference(
            problem, solver, x; mass_penalty, mass_density
        )
        @test λ ≈ refvals[mode] rtol = 1e-8 atol = 1e-10
        φ = fun.eigenvector[free]
        @test all(iszero, fun.eigenvector[problem.ch.prescribed_dofs])
        @test Kff * φ ≈ λ * (Mff * φ) rtol = 1e-8 atol = 1e-9
        @test dot(φ, Mff * φ) ≈ 1.0 rtol = 1e-8
        @test fun.eigenvalue ≈ λ
        @test getdim(fun) == 1

        λs = Float64[]
        for m in 1:3
            fm = EigenfrequencyFun(
                solver; mode=m, mass_penalty, mass_density, quantity=:eigenvalue
            )
            λm = fm(PseudoDensities(x))
            push!(λs, λm)
            @test λm ≈ refvals[m] rtol = 1e-8 atol = 1e-10
        end
        @test issorted(λs)
        @test λs[mode] == λ

        io = IOBuffer()
        show(io, MIME("text/plain"), fun)
        @test String(take!(io)) == "TopOpt eigenfrequency function\n"
    end

    @testset "Uniform density scaling" begin
        nels = (4, 2)
        problem = _eig_small_2d_problem(nels)
        solver = FEASolver(DirectSolver, problem; xmin=0.05, penalty=PowerPenaltyFun(3.0))
        mass_penalty = PowerPenaltyFun(2.0)
        mass_density = 1.7
        fun = EigenfrequencyFun(
            solver; mode=1, mass_penalty, mass_density, quantity=:eigenvalue
        )
        λ_ref = fun(PseudoDensities(ones(prod(nels))))
        c = 0.6
        λ_c = fun(PseudoDensities(fill(c, prod(nels))))
        ρK = TopOpt.Utilities.get_ρ(c, TopOpt.Utilities.getpenalty(solver), solver.xmin)
        ρM = TopOpt.Utilities.get_ρ(c, mass_penalty, solver.xmin)
        @test λ_c ≈ (ρK / ρM) * λ_ref rtol = 1e-8

        fun_heavy = EigenfrequencyFun(
            solver;
            mode=1,
            mass_penalty,
            mass_density=2 * mass_density,
            quantity=:eigenvalue,
        )
        @test fun_heavy(PseudoDensities(fill(c, prod(nels)))) ≈ λ_c / 2 rtol = 1e-8
    end

    @testset "Quantity conversions and gradient chain" begin
        nels = (4, 2)
        problem = _eig_small_2d_problem(nels)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        x = clamp.(rand(prod(nels)), 0.3, 0.9)
        fe = EigenfrequencyFun(solver; mode=1, quantity=:eigenvalue)
        fw = EigenfrequencyFun(solver; mode=1, quantity=:angular_frequency)
        ff = EigenfrequencyFun(solver; mode=1, quantity=:frequency)
        λ = fe(PseudoDensities(x))
        ω = fw(PseudoDensities(x))
        f = ff(PseudoDensities(x))
        @test ω ≈ sqrt(λ) rtol = 1e-12
        @test f ≈ sqrt(λ) / (2π) rtol = 1e-12
        @test ω ≈ 2π * f rtol = 1e-12

        ge = Zygote.gradient(z -> fe(PseudoDensities(z)), x)[1]
        gw = Zygote.gradient(z -> fw(PseudoDensities(z)), x)[1]
        gf = Zygote.gradient(z -> ff(PseudoDensities(z)), x)[1]
        @test gw ≈ ge ./ (2 * sqrt(λ)) rtol = 1e-8 atol = 1e-10
        @test gf ≈ ge ./ (4π * sqrt(λ)) rtol = 1e-8 atol = 1e-10
        @test gf ≈ gw ./ (2π) rtol = 1e-8 atol = 1e-10
    end

    @testset "Gradient vs centered finite differences" begin
        nels = (4, 2)
        problem = _eig_small_2d_problem(nels)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        for (quantity, mass_penalty, mass_density) in (
            (:eigenvalue, LinearPenaltyFun(), 1.0),
            (:angular_frequency, PowerPenaltyFun(2.0), 1.5),
            (:frequency, LinearPenaltyFun(), 0.8),
        )
            fun = EigenfrequencyFun(solver; mode=1, mass_penalty, mass_density, quantity)
            f = z -> fun(PseudoDensities(z))
            x = clamp.(rand(prod(nels)), 0.25, 0.95)
            gz = Zygote.gradient(f, x)[1]
            gfd = _eig_centered_fd(f, x; h=1e-6)
            @test all(isfinite, gz)
            @test gz ≈ gfd rtol = 1e-5 atol = 1e-7
        end

        qnels = (2, 2)
        qproblem = _eig_small_2d_problem(qnels; celltype=:Quadratic)
        qsolver = FEASolver(DirectSolver, qproblem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        qfun = EigenfrequencyFun(qsolver; mode=1, quantity=:eigenvalue)
        qx = clamp.(rand(prod(qnels)), 0.3, 0.9)
        qf = z -> qfun(PseudoDensities(z))
        @test Zygote.gradient(qf, qx)[1] ≈ _eig_centered_fd(qf, qx; h=1e-6) rtol = 1e-5 atol =
            1e-7
    end

    @testset "3D linear eigenfrequency" begin
        nels = (2, 1, 1)
        problem = _eig_small_3d_problem(nels)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        fun = EigenfrequencyFun(solver; mode=1, quantity=:eigenvalue)
        x = clamp.(rand(prod(nels)), 0.3, 0.9)
        λ = fun(PseudoDensities(x))
        refvals, _, _, _ = _eig_dense_generalized_reference(problem, solver, x)
        @test λ ≈ refvals[1] rtol = 1e-8 atol = 1e-10
        f = z -> fun(PseudoDensities(z))
        @test Zygote.gradient(f, x)[1] ≈ _eig_centered_fd(f, x; h=1e-6) rtol = 1e-5 atol =
            1e-7
    end

    @testset "Pullback state and solver immutability" begin
        nels = (4, 2)
        problem = _eig_small_2d_problem(nels)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        fun = EigenfrequencyFun(solver; mode=1, quantity=:angular_frequency)
        vars_before = copy(solver.vars)
        x1 = fill(0.6, prod(nels))
        x2 = fill(0.4, prod(nels))
        _, pb = ChainRulesCore.rrule(fun, PseudoDensities(x1))
        g1 = pb(1.0)[2].x
        @test solver.vars == vars_before
        fun(PseudoDensities(x2))
        @test pb(1.0)[2].x ≈ g1
        @test pb(2.0)[2].x ≈ 2 * g1
        @test pb(ZeroTangent()) == (NoTangent(), ZeroTangent())
    end

    @testset "Composability smoke test" begin
        nels = (4, 2)
        problem = _eig_small_2d_problem(nels)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        eigenfun = EigenfrequencyFun(solver; mode=1, quantity=:angular_frequency)
        vol = VolumeFun(solver)
        x0 = clamp.(rand(prod(nels)), 0.3, 0.8)
        objective = x -> -eigenfun(PseudoDensities(x))
        g_obj = Zygote.gradient(objective, x0)[1]
        @test all(isfinite, g_obj)
        @test g_obj ≈ -Zygote.gradient(z -> eigenfun(PseudoDensities(z)), x0)[1] rtol =
            1e-10
        val, grad = value_gradient(objective, x0)
        @test val == objective(x0)
        @test grad ≈ g_obj rtol = 1e-10

        constrained = x -> objective(x) + 10.0 * max(0.0, vol(PseudoDensities(x)) - 0.5)^2
        @test all(isfinite, Zygote.gradient(constrained, x0)[1])
    end

    @testset "Vector input warning" begin
        problem = _eig_small_2d_problem((4, 2))
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        fun = EigenfrequencyFun(solver)
        x = fill(0.5, prod((4, 2)))
        result = @test_logs (
            :warn, r"A vector input was passed in to the eigenfrequency function"
        ) fun(x)
        @test result ≈ fun(PseudoDensities(x))
    end

    @testset "Error handling" begin
        nels = (4, 2)
        problem = _eig_small_2d_problem(nels)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        x = fill(0.5, prod(nels))
        @test_throws "mode must be a positive integer" EigenfrequencyFun(solver; mode=0)
        @test_throws "mode must be a positive integer" EigenfrequencyFun(solver; mode=-2)
        @test_throws "quantity must be" EigenfrequencyFun(solver; quantity=:bad)
        @test_throws "mass_density must be" EigenfrequencyFun(solver; mass_density=0.0)
        @test_throws "mass_density must be" EigenfrequencyFun(solver; mass_density=-1.0)
        @test_throws "mass_density must be" EigenfrequencyFun(solver; mass_density=NaN)
        @test_throws "mass_density must be" EigenfrequencyFun(solver; mass_density=Inf)
        @test_throws "mass_penalty must be" EigenfrequencyFun(solver; mass_penalty=2.0)

        fun = EigenfrequencyFun(solver)
        @test_throws DimensionMismatch fun(PseudoDensities(zeros(prod(nels) + 1)))

        nfree = length(solver.u) - length(problem.ch.prescribed_dofs)
        fun_bad = EigenfrequencyFun(solver; mode=nfree + 1)
        @test_throws "exceeds the number of free DOFs" fun_bad(PseudoDensities(x))

        heat = HeatConductionProblem((4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0)
        heat_solver = FEASolver(DirectSolver, heat)
        @test_throws "can only be used with StiffnessTopOptProblem" EigenfrequencyFun(
            heat_solver
        )

        base = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
        dh = base.ch.dh
        ch = ConstraintHandler(dh)
        add!(
            ch,
            Dirichlet(:u, getnodeset(dh.grid, "fixed_all"), (x, t) -> [0.1, 0.0], [1, 2]),
        )
        close!(ch)
        update!(ch, 0.0)
        inhom_problem = PointLoadCantilever(
            base.rect_grid, base.E, base.ν, ch, base.force, base.force_dof, base.metadata
        )
        inhom_solver = FEASolver(DirectSolver, inhom_problem)
        @test_throws "homogeneous Dirichlet BCs" EigenfrequencyFun(inhom_solver)

        solver_zero = FEASolver(
            DirectSolver, problem; xmin=0.0, penalty=PowerPenaltyFun(3.0)
        )
        fun_zero = EigenfrequencyFun(
            solver_zero; mass_penalty=PowerPenaltyFun(2.0), quantity=:eigenvalue
        )
        @test_throws "not symmetric positive definite" fun_zero(
            PseudoDensities(zeros(prod(nels)))
        )
    end
end
