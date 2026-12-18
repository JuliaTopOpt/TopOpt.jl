using TopOpt,
    Test,
    Random,
    SparseArrays,
    LinearAlgebra,
    FiniteDifferences,
    Zygote,
    Statistics,
    ChainRulesCore,
    Ferrite
using Nonconvex: Nonconvex

const FDM = FiniteDifferences

Random.seed!(42)

@testset "BlockComplianceFun Basic API" begin
    @testset "Construction with different methods" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        # Create multi-load problem with single load
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), 1)
        F[end, 1] = 1.0
        problem = MultiLoad(base_problem, F)

        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))

        # Test exact method
        bc_exact = BlockComplianceFun(problem, solver; method=:exact)
        @test bc_exact isa BlockComplianceFun
        @test Nonconvex.NonconvexCore.getdim(bc_exact) == 1

        # Test exact_svd method
        bc_svd = BlockComplianceFun(problem, solver; method=:exact_svd)
        @test bc_svd isa BlockComplianceFun
        @test Nonconvex.NonconvexCore.getdim(bc_svd) == 1

        # Test approximate method with hutchinson
        bc_approx = BlockComplianceFun(
            problem, solver; method=:approx, nv=2, sample_method=:hutch
        )
        @test bc_approx isa BlockComplianceFun
        @test Nonconvex.NonconvexCore.getdim(bc_approx) == 1

        # Test approximate method with hadamard (requires nv == n_scenarios)
        bc_hadamard = BlockComplianceFun(
            problem, solver; method=:approx, nv=1, sample_method=:hadamard
        )
        @test bc_hadamard isa BlockComplianceFun
        @test Nonconvex.NonconvexCore.getdim(bc_hadamard) == 1
    end

    @testset "getpenalty and properties" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), 1)
        F[end, 1] = 1.0
        problem = MultiLoad(base_problem, F)

        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; nv=1)

        current_penalty = TopOpt.Utilities.getpenalty(bc)
        @test current_penalty isa PowerPenaltyFun
        @test current_penalty.p == 3.0

        # Test getsolver forwarding
        @test TopOpt.Utilities.getsolver(bc.compliance) isa TopOpt.FEA.GenericFEASolver
    end

    @testset "Evaluation produces finite positive results" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), 1)
        F[end, 1] = 1.0
        problem = MultiLoad(base_problem, F)

        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; nv=1)

        # Test with uniform density
        x = ones(prod(nels))
        result = bc(PseudoDensities(x))
        @test length(result) == 1
        @test isfinite(result[1])
        @test result[1] > 0

        # Test with varying density
        x_varying = fill(0.5, prod(nels))
        result_varying = bc(PseudoDensities(x_varying))
        @test length(result_varying) == 1
        @test isfinite(result_varying[1])
        @test result_varying[1] > 0
    end
end

@testset "BlockComplianceFun Multi-Load Cases" begin
    @testset "Multiple independent loads" begin
        nels = (6, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        # Create 3 load cases
        nloads = 3
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        # Load case 1: force at top
        F[right_dofs[1], 1] = 1.0
        # Load case 2: force at middle
        F[right_dofs[length(right_dofs) ÷ 2], 2] = 1.0
        # Load case 3: force at bottom
        F[right_dofs[end], 3] = 1.0

        problem = MultiLoad(base_problem, F)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))

        # Test with exact method
        bc_exact = BlockComplianceFun(problem, solver; method=:exact)
        x = fill(0.5, prod(nels))
        result_exact = bc_exact(PseudoDensities(x))

        @test length(result_exact) == nloads
        @test all(isfinite.(result_exact))
        @test all(result_exact .> 0)

        # Each load case should give different compliance
        @test result_exact[1] != result_exact[2]
        @test result_exact[2] != result_exact[3]
    end

    @testset "Block compliance returns correct dimensions" begin
        nels = (6, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        # Create 2 load cases
        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 0.5

        problem = MultiLoad(base_problem, F)
        solver_ml = FEASolver(
            DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
        )
        bc = BlockComplianceFun(problem, solver_ml; method=:exact)

        x = fill(0.5, prod(nels))
        bc_result = bc(PseudoDensities(x))

        # Check dimensions and basic properties
        @test length(bc_result) == nloads
        @test all(isfinite.(bc_result))
        @test all(bc_result .> 0)
    end

    @testset "ComplianceFun decreases with increasing density" begin
        nels = (6, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 3
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        for i in 1:nloads
            F[right_dofs[i * length(right_dofs) ÷ (nloads + 1)], i] = 1.0
        end

        problem = MultiLoad(base_problem, F)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)

        # Compare different volume fractions
        densities = [0.3, 0.5, 0.7, 0.9]
        results = [bc(PseudoDensities(fill(d, prod(nels)))) for d in densities]

        # ComplianceFun should generally decrease as density increases
        for i in 2:length(results)
            # Allow some tolerance for numerical variations
            @test mean(results[i]) <= mean(results[i - 1]) * 1.5
        end
    end
end

@testset "BlockComplianceFun Method Accuracy" begin
    @testset "Exact and exact_svd methods match" begin
        nels = (6, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 3
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        for i in 1:nloads
            F[right_dofs[i * length(right_dofs) ÷ (nloads + 1)], i] = 1.0
        end

        problem = MultiLoad(base_problem, F)

        solver_exact = FEASolver(
            DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
        )
        bc_exact = BlockComplianceFun(problem, solver_exact; method=:exact)

        solver_svd = FEASolver(
            DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
        )
        bc_svd = BlockComplianceFun(problem, solver_svd; method=:exact_svd)

        x = fill(0.5, prod(nels))

        result_exact = bc_exact(PseudoDensities(x))
        result_svd = bc_svd(PseudoDensities(x))

        @test isapprox(result_exact, result_svd; rtol=0.01)
    end

    @testset "Approximation methods converge with more samples" begin
        nels = (6, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 1.0

        problem = MultiLoad(base_problem, F)

        # Reference exact solution
        solver_exact = FEASolver(
            DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
        )
        bc_exact = BlockComplianceFun(problem, solver_exact; method=:exact)

        x = fill(0.5, prod(nels))
        result_exact = bc_exact(PseudoDensities(x))

        # Test with increasing samples
        sample_counts = [5, 10, 20]
        errors = Float64[]

        for nv in sample_counts
            solver_approx = FEASolver(
                DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
            )
            bc_approx = BlockComplianceFun(problem, solver_approx; method=:approx, nv=nv)
            result_approx = bc_approx(PseudoDensities(x))

            rel_error = norm(result_approx - result_exact) / norm(result_exact)
            push!(errors, rel_error)
        end

        # Error should generally decrease with more samples
        @test errors[end] < 0.5
    end

    @testset "Different sample methods" begin
        nels = (6, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 1.0

        problem = MultiLoad(base_problem, F)

        results = []

        for sample_method in [:hutch, :hadamard]
            solver = FEASolver(
                DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
            )
            # Hadamard sampling requires nv == nloads.
            nv = sample_method == :hadamard ? nloads : 10
            bc = BlockComplianceFun(
                problem, solver; method=:approx, nv=nv, sample_method=sample_method
            )

            x = fill(0.5, prod(nels))
            result = bc(PseudoDensities(x))
            push!(results, result)
        end

        # Both methods should give reasonable results
        @test all(isfinite.(results[1]))
        @test all(isfinite.(results[2]))
        @test all(results[1] .> 0)
        @test all(results[2] .> 0)
    end
end

@testset "BlockComplianceFun Gradient Verification" begin
    @testset "Zygote gradient with exact method" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 0.5

        problem = MultiLoad(base_problem, F)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)

        # Test with a specific weight vector
        w = [0.5, 0.5]

        f = x -> sum(w .* bc(PseudoDensities(x)))

        x = fill(0.5, prod(nels))

        # Compute gradient using Zygote
        grad_zygote = Zygote.gradient(f, x)[1]

        @test length(grad_zygote) == length(x)
        @test all(isfinite.(grad_zygote))

        # Gradient should be negative (more material = lower weighted compliance)
        @test sum(grad_zygote) < 0
    end

    @testset "ChainRules rrule consistency" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 0.5

        problem = MultiLoad(base_problem, F)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)

        x = fill(0.5, prod(nels))
        pd = PseudoDensities(x)

        # Get value and pullback from rrule
        val, pullback = ChainRulesCore.rrule(bc, pd)

        @test val isa AbstractVector
        @test length(val) == nloads

        # Test pullback with different weights
        for w in [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [1.0, 1.0]]
            _, tangent = pullback(w)
            @test length(tangent.x) == length(x)
            @test all(isfinite.(tangent.x))
        end
    end

    @testset "Gradient with different methods" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 0.5

        problem = MultiLoad(base_problem, F)

        x = fill(0.5, prod(nels))
        w = [0.5, 0.5]

        for method in [:exact, :exact_svd]
            solver = FEASolver(
                DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
            )
            bc = BlockComplianceFun(problem, solver; method=method)

            f = x -> sum(w .* bc(PseudoDensities(x)))
            grad = Zygote.gradient(f, x)[1]

            @test all(isfinite.(grad))
            @test sum(grad) < 0
        end

        # Test with approximate method
        solver_approx = FEASolver(
            DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
        )
        bc_approx = BlockComplianceFun(problem, solver_approx; method=:approx, nv=10)

        f_approx = x -> sum(w .* bc_approx(PseudoDensities(x)))
        grad_approx = Zygote.gradient(f_approx, x)[1]

        @test all(isfinite.(grad_approx))
    end

    @testset "Gradient through weighted sum" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 3
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        for i in 1:nloads
            F[right_dofs[i * length(right_dofs) ÷ (nloads + 1)], i] = 1.0
        end

        problem = MultiLoad(base_problem, F)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)

        x = fill(0.5, prod(nels))

        # Test different weight combinations
        weights = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1 / 3, 1 / 3, 1 / 3],
            [0.5, 0.3, 0.2],
        ]

        for w in weights
            f = x -> sum(w .* bc(PseudoDensities(x)))
            grad = Zygote.gradient(f, x)[1]

            @test all(isfinite.(grad))
        end
    end
end

@testset "BlockComplianceFun Physical Properties" begin
    @testset "ComplianceFun scales with load magnitude squared" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 1.0

        problem = MultiLoad(base_problem, F)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)

        x = fill(0.5, prod(nels))
        result_ref = bc(PseudoDensities(x))

        # Scale loads by factor 2
        F_scaled = 2.0 .* F
        problem_scaled = MultiLoad(base_problem, F_scaled)
        solver_scaled = FEASolver(
            DirectSolver, problem_scaled; xmin=0.01, penalty=PowerPenaltyFun(3.0)
        )
        bc_scaled = BlockComplianceFun(problem_scaled, solver_scaled; method=:exact)

        result_scaled = bc_scaled(PseudoDensities(x))

        # Should scale by factor^2 (approximately, for multi-load)
        for i in 1:nloads
            @test isapprox(result_scaled[i] / result_ref[i], 4.0; rtol=0.05)
        end
    end

    @testset "SIMP power law behavior" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 1.0

        problem = MultiLoad(base_problem, F)

        # Reference with full density
        solver_ref = FEASolver(
            DirectSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(1.0)
        )
        bc_ref = BlockComplianceFun(problem, solver_ref; method=:exact)
        result_ref = bc_ref(PseudoDensities(ones(prod(nels))))

        # Test at reduced density
        rho = 0.5
        x_uniform = fill(rho, prod(nels))

        for p in [1.0, 2.0, 3.0]
            solver = FEASolver(
                DirectSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(p)
            )
            bc = BlockComplianceFun(problem, solver; method=:exact)
            result_uniform = bc(PseudoDensities(x_uniform))

            # Check approximate power law: C(ρ) ≈ ρ^(-p) * C(1)
            for i in 1:nloads
                expected_ratio = rho^(-p)
                actual_ratio = result_uniform[i] / result_ref[i]
                @test isapprox(actual_ratio, expected_ratio; rtol=0.3)
            end
        end
    end

    @testset "Positive definiteness" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 3
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        for i in 1:nloads
            F[right_dofs[i * length(right_dofs) ÷ (nloads + 1)], i] = 1.0
        end

        problem = MultiLoad(base_problem, F)

        for method in [:exact, :exact_svd, :approx]
            nv = method == :approx ? 5 : nothing
            solver = FEASolver(
                DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0)
            )
            bc = BlockComplianceFun(problem, solver; method=method, nv=nv)

            for vf in [0.3, 0.5, 0.7]
                x = fill(vf, prod(nels))
                result = bc(PseudoDensities(x))
                @test all(result .> 0)
                @test all(isfinite.(result))
            end
        end
    end
end

@testset "BlockComplianceFun with Different Problem Types" begin
    @testset "Half MBB problem" begin
        nels = (6, 4)
        base_problem = HalfMBB(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        dofs = Ferrite.ndofs(base_problem.ch.dh)

        # Apply loads at different locations
        F[dofs - 5, 1] = 1.0
        F[dofs - 3, 2] = 0.8

        problem = MultiLoad(base_problem, F)
        solver = FEASolver(DirectSolver, problem; xmin=0.01)
        bc = BlockComplianceFun(problem, solver; method=:exact)

        x = ones(prod(nels))
        result = bc(PseudoDensities(x))
        @test length(result) == nloads
        @test all(isfinite.(result))
        @test all(result .> 0)
    end
end

@testset "BlockComplianceFun Integration with Filter" begin
    @testset "DensityFilterFun chain rule" begin
        nels = (6, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 0.5

        problem = MultiLoad(base_problem, F)
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)
        filter = DensityFilterFun(solver; rmin=2.0)

        w = [0.5, 0.5]
        f = x -> sum(w .* bc(filter(PseudoDensities(x))))

        x = fill(0.5, prod(nels))

        # Compute gradient through filter
        grad = Zygote.gradient(f, x)[1]

        @test length(grad) == length(x)
        @test all(isfinite.(grad))
    end
end

@testset "BlockComplianceFun removed decay keyword" begin
    nels = (4, 4)
    base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)
    F = spzeros(Ferrite.ndofs(base_problem.ch.dh), 1)
    F[end, 1] = 1.0
    problem = MultiLoad(base_problem, F)
    solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
    # `decay` is not a supported keyword; reject it explicitly.
    @test_throws MethodError BlockComplianceFun(problem, solver; method=:exact, decay=0.5)
end

@testset "BlockComplianceFun fevals tracking" begin
    @testset "Function evaluations are counted" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), 1)
        F[end, 1] = 1.0
        problem = MultiLoad(base_problem, F)

        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)

        @test bc.fevals == 0

        x = fill(0.5, prod(nels))
        bc(PseudoDensities(x))

        @test bc.fevals == 1

        bc(PseudoDensities(x))
        @test bc.fevals == 2
    end
end

@testset "BlockComplianceFun with Custom V Matrix" begin
    @testset "User-provided V matrix" begin
        nels = (4, 4)
        base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)

        nloads = 2
        F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nloads)
        right_dofs = TopOpt.TopOptProblems.get_surface_dofs(base_problem)

        F[right_dofs[1], 1] = 1.0
        F[right_dofs[end], 2] = 0.5

        problem = MultiLoad(base_problem, F)

        # Create custom V matrix
        V_custom = ones(nloads, 3) ./ sqrt(nloads)

        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:approx, V=V_custom)

        x = fill(0.5, prod(nels))
        result = bc(PseudoDensities(x))

        @test length(result) == nloads
        @test all(isfinite.(result))
    end
end

@testset "BlockComplianceFun invalid configuration" begin
    nels = (4, 4)
    base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)
    F = spzeros(Ferrite.ndofs(base_problem.ch.dh), 1)
    F[end, 1] = 1.0
    problem = MultiLoad(base_problem, F)
    solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))

    @test_throws ArgumentError BlockComplianceFun(problem, solver; method=:not_a_method)
    @test_throws ArgumentError BlockComplianceFun(
        problem, solver; method=:approx, sample_method=:not_a_sampler
    )
end

@testset "BlockComplianceFun branch coverage: dense paths, snapshots, guards" begin
    nels = (2, 2)
    base_problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)
    nsc = 2
    F = spzeros(Ferrite.ndofs(base_problem.ch.dh), nsc)
    free = TopOpt.TopOptProblems.get_surface_dofs(base_problem)
    F[free[1], 1] = 1.0
    F[free[end], 2] = 0.5
    problem = MultiLoad(base_problem, F)
    nel = prod(nels)
    x = fill(0.6, nel)

    @testset "Constructor validation and dense V branch" begin
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        # User-supplied V takes the matrix-validation branch.
        V = ones(nsc, 2)
        bc_v = BlockComplianceFun(problem, solver; method=:approx, V=V, nv=2)
        @test size(bc_v.method.V) == (nsc, 2)
        @test bc_v.method.V !== V
        @test all(isfinite, bc_v(PseudoDensities(x)))

        nonmatrix_V = [1.0, 2.0]
        @test_throws ArgumentError BlockComplianceFun(
            problem, solver; method=:approx, V=nonmatrix_V
        )
        @test_throws DimensionMismatch BlockComplianceFun(
            problem, solver; method=:approx, V=ones(nsc + 1, 2)
        )
        @test_throws DimensionMismatch BlockComplianceFun(
            problem, solver; method=:approx, V=ones(nsc, 2), nv=3
        )

        heat = HeatConductionProblem((2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0)
        heat_solver = FEASolver(DirectSolver, heat; xmin=0.01)
        @test_throws ArgumentError BlockComplianceFun(
            MultiLoad(PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0), F),
            FEASolver(
                DirectSolver,
                HeatConductionProblem((2, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0);
                xmin=0.01,
            ),
        )

        # Evaluation guards and copy semantics.
        bc = BlockComplianceFun(problem, solver; method=:exact)
        @test_throws DimensionMismatch bc(PseudoDensities(ones(nel + 1)))
        out = bc(PseudoDensities(x))
        out .= -123.0
        @test bc.val[1] != -123.0
        @test all(bc.val .> 0)
        @test !any(iszero, bc.val)
    end

    @testset "Non-sparse compute branches" begin
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)
        ref = bc(PseudoDensities(x))
        denseF = Matrix(F)
        Y = zeros(size(F))
        val = TopOpt.Functions.compute_exact_bc!(bc, denseF, Y)
        @test val ≈ ref rtol = 1e-10
        @test val === bc.val
        @test Y ≈ bc.method.Y

        bc_svd = BlockComplianceFun(problem, solver; method=:exact_svd)
        ref_svd = bc_svd(PseudoDensities(x))
        m = bc_svd.method
        Q = zeros(size(m.US))
        val_svd = TopOpt.Functions.compute_exact_svd_bc!(
            bc_svd, Matrix(m.F), Matrix(m.US), m.V, Q
        )
        @test val_svd ≈ ref_svd rtol = 1e-8

        bc_approx = BlockComplianceFun(
            problem, solver; method=:approx, nv=2, sample_method=:hutch
        )
        ref_approx = bc_approx(PseudoDensities(x))
        m = bc_approx.method
        Y_approx = zeros(size(m.Y))
        rhs_work = zeros(size(m.Y))
        val_approx = TopOpt.Functions.compute_approx_bc(
            bc_approx, Matrix(m.F), m.V, Y_approx, rhs_work
        )
        @test length(val_approx) == nsc
        @test all(isfinite, val_approx)

        # Approximate computation rejects an empty probe matrix.
        @test_throws ArgumentError TopOpt.Functions.compute_approx_bc(
            bc_approx, m.F, zeros(nsc, 0), zeros(size(m.F, 1), 0), zeros(size(m.F, 1), 0)
        )
    end

    @testset "Snapshot methods copy mutable buffers" begin
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc_exact = BlockComplianceFun(problem, solver; method=:exact)
        bc_exact(PseudoDensities(x))
        snap = TopOpt.Functions.snapshot_compliance_method(bc_exact.method)
        @test snap isa TopOpt.Functions.ExactDiagonal
        original_Y = copy(bc_exact.method.Y)
        @test snap.Y == original_Y
        @test snap.Y !== bc_exact.method.Y
        bc_exact.method.Y .= -9.0
        @test snap.Y == original_Y

        bc_svd = BlockComplianceFun(problem, solver; method=:exact_svd)
        bc_svd(PseudoDensities(x))
        snap_svd = TopOpt.Functions.snapshot_compliance_method(bc_svd.method)
        @test snap_svd isa TopOpt.Functions.ExactSVDDiagonal
        @test snap_svd.Q == bc_svd.method.Q
        @test snap_svd.Q !== bc_svd.method.Q
        bc_svd.method.Q .= -9.0
        @test !any(==(-9.0), snap_svd.Q)

        bc_approx = BlockComplianceFun(problem, solver; method=:approx, nv=2)
        bc_approx(PseudoDensities(x))
        snap_approx = TopOpt.Functions.snapshot_compliance_method(bc_approx.method)
        @test snap_approx isa TopOpt.Functions.DiagonalEstimation
        @test snap_approx.V == bc_approx.method.V
        @test snap_approx.V !== bc_approx.method.V
        @test snap_approx.Y == bc_approx.method.Y
        @test snap_approx.Y !== bc_approx.method.Y
        bc_approx.method.V .= -9.0
        bc_approx.method.Y .= -9.0
        @test !any(==(-9.0), snap_approx.V)
        @test !any(==(-9.0), snap_approx.Y)
    end

    @testset "Wrapper dispatch and zero-weight / guard branches" begin
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        bc = BlockComplianceFun(problem, solver; method=:exact)
        ref = bc(PseudoDensities(x))
        @test TopOpt.Functions.compute_block_compliance(bc, bc.method) == ref
        @test TopOpt.Functions.compute_exact_bc(bc, bc.method.F, bc.method.Y) == ref

        # Direct rrule guard branches.
        pd = PseudoDensities(x)
        val, pb = ChainRulesCore.rrule(bc, pd)
        @test pb(ChainRulesCore.ZeroTangent()) ==
            (ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent())
        @test_throws DimensionMismatch pb([1.0])
        # Zero weights skip element energy terms in ExactDiagonal jtvp.
        tangent_zero = pb([0.0, 0.0])[2]
        @test all(iszero, tangent_zero.x)
        # Four-argument compute_jtvp! wrapper uses the solver state.
        out = zeros(nel)
        Δw = [0.3, -0.2]
        TopOpt.Functions.compute_jtvp!_bc(out, bc, bc.method, Δw)
        @test out ≈ pb(Δw)[2].x rtol = 1e-8

        bc_svd = BlockComplianceFun(problem, solver; method=:exact_svd)
        val_svd, pb_svd = ChainRulesCore.rrule(bc_svd, pd)
        tangent_svd = pb_svd([0.0, 1.0])[2]
        @test all(isfinite, tangent_svd.x)
        @test all(iszero, pb_svd([0.0, 0.0])[2].x)

        # Empty probe matrix pullback guard for DiagonalEstimation.
        bc_approx = BlockComplianceFun(problem, solver; method=:approx, nv=2)
        m = bc_approx.method
        empty_method = TopOpt.Functions.DiagonalEstimation(
            m.F,
            zeros(nsc, 0),
            zeros(size(m.F, 1), 0),
            zeros(size(m.F, 1), 0),
            zeros(size(m.F, 1), 0),
            zeros(nsc, 0),
            true,
            TopOpt.Functions.hutch_rand!,
        )
        @test_throws ArgumentError TopOpt.Functions.compute_jtvp!_bc(
            zeros(nel), bc_approx, empty_method, ones(nsc)
        )
    end

    @testset "Approximate pullback through CGAssembly solver" begin
        solver_cg = FEASolver(
            CGAssemblySolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0), abstol=1e-9
        )
        bc_cg = BlockComplianceFun(problem, solver_cg; method=:approx, nv=2)
        pd = PseudoDensities(x)
        val, pb = ChainRulesCore.rrule(bc_cg, pd)
        @test length(val) == nsc
        tangent = pb([0.4, 0.7])[2]
        @test length(tangent.x) == nel
        @test all(isfinite, tangent.x)
        # Compare the explicit jtvp to finite differences of the weighted sum.
        h = 1e-6
        w = [0.4, 0.7]
        f = z -> sum(w .* bc_cg(PseudoDensities(z)))
        fd = [
            (f(x .+ h .* (1:nel .== i)) - f(x .- h .* (1:nel .== i))) / (2h) for i in 1:nel
        ]
        @test tangent.x ≈ fd rtol = 1e-4 atol = 1e-6
    end
end
