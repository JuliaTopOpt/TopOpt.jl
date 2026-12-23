using TopOpt, Test, LinearAlgebra, SparseArrays, FiniteDifferences, Zygote
using TopOpt: ndofs, PseudoDensities
using TopOpt.TopOptProblems: getconvectiondict, assemble_convection_matrix

@testset "Convection (Robin) boundary conditions" begin
    @testset "Constructor, accessor, and validation" begin
        problem = HeatConductionProblem(
            (2, 2),
            (1.0, 1.0),
            1.0;
            Tleft=0.0,
            Tright=0.0,
            convection=Dict("top" => (10.0, 20.0)),
        )
        conv = getconvectiondict(problem)
        @test conv == Dict("top" => (10.0, 20.0))
        @test conv isa Dict{String,Tuple{Float64,Float64}}

        problem_empty = HeatConductionProblem((2, 2), (1.0, 1.0), 1.0)
        @test isempty(getconvectiondict(problem_empty))

        @test_throws "Unknown faceset \"unknown\" in convection" HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; convection=Dict("unknown" => (10.0, 20.0))
        )
        @test_throws "must be an (h, T∞) tuple" HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; convection=Dict("top" => (10.0,))
        )
        @test_throws "must be finite and nonnegative" HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; convection=Dict("top" => (-1.0, 20.0))
        )
        @test_throws "must be finite and nonnegative" HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; convection=Dict("top" => (Inf, 20.0))
        )
        @test_throws "ambient temperature T∞" HeatConductionProblem(
            (2, 2), (1.0, 1.0), 1.0; convection=Dict("top" => (10.0, NaN))
        )
        @test_throws "convection boundary with h > 0" HeatConductionProblem(
            (2, 2),
            (1.0, 1.0),
            1.0;
            Tleft=nothing,
            Tright=nothing,
            convection=Dict("top" => (0.0, 20.0)),
        )

        # A convection boundary with h > 0 removes the constant-temperature
        # nullspace even when no Dirichlet boundary is prescribed.
        problem_robin_only = HeatConductionProblem(
            (2, 2),
            (1.0, 1.0),
            1.0;
            Tleft=nothing,
            Tright=nothing,
            convection=Dict("top" => (10.0, 20.0)),
        )
        solver = FEASolver(DirectSolver, problem_robin_only)
        solver()
        @test solver.u ≈ fill(20.0, length(solver.u)) atol = 1e-10
    end

    @testset "Convection matrix assembly" begin
        nels = (2, 2)
        convection = Dict{String,Tuple{Float64,Float64}}("top" => (10.0, 20.0))
        problem = HeatConductionProblem(
            nels, (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, convection=convection
        )
        K_conv = assemble_convection_matrix(problem)
        @test size(K_conv) == (9, 9)
        @test issparse(K_conv)
        @test issymmetric(K_conv)
        @test nnz(K_conv) > 0
        # Unit-depth top edge has length 2, so 1ᵀ K_conv 1 = ∫ h dΓ = 20.
        @test sum(K_conv) ≈ 10.0 * 2.0

        prob_empty = HeatConductionProblem((2, 2), (1.0, 1.0), 1.0)
        K_empty = assemble_convection_matrix(prob_empty)
        @test size(K_empty) == (9, 9)
        @test nnz(K_empty) == 0

        problem.convectiondict["unknown"] = (1.0, 2.0)
        @test_throws "Unknown faceset \"unknown\" in convection" assemble_convection_matrix(
            problem
        )

        base = HeatConductionProblem(
            (2, 2),
            (1.0, 1.0),
            1.0;
            Tleft=0.0,
            Tright=0.0,
            convection=Dict("top" => (10.0, 20.0)),
        )
        solver = FEASolver(DirectSolver, base)
        n = length(solver.u)
        @test_throws "requires a SparseMatrixCSC" TopOpt.TopOptProblems._add_convection_matrix!(
            zeros(n, n), solver.elementinfo
        )
        @test_throws "convection matrix has size" TopOpt.TopOptProblems._add_convection_matrix!(
            spzeros(n + 1, n + 1), solver.elementinfo
        )
    end

    @testset "Robin equilibrium regression" begin
        # With both sides and the air at 60 °C and no heat source, every node
        # should stay at 60 °C. Omitting the bottom flux is equivalent to
        # specifying zero flux.
        Tair = 60.0
        width = 0.1
        for (label, h, kwargs) in (
            ("insulated control", 0.0, (;)),
            ("flux omitted", 10.0, (;)),
            ("explicit zero flux", 10.0, (; heatflux=Dict("bottom" => 0.0))),
        )
            @testset "$label" begin
                problem = HeatConductionProblem(
                    (2, 2),
                    (width / 2, width / 2),
                    1.0;
                    Tleft=Tair,
                    Tright=Tair,
                    convection=Dict("top" => (h, Tair)),
                    kwargs...,
                )
                solver = FEASolver(DirectSolver, problem)
                @test sum(solver.elementinfo.fixedload) ≈ h * width * Tair
                solver()
                prescribed = problem.ch.prescribed_dofs
                @test solver.u[prescribed] ≈ fill(Tair, length(prescribed))
                @test solver.u ≈ fill(Tair, length(solver.u)) atol = 1e-10
            end
        end
    end

    @testset "Custom right-hand sides preserve prescribed temperatures" begin
        Tair = 60.0
        width = 0.1
        convection = Dict("top" => (10.0, Tair))
        for Solver in (DirectSolver, CGAssemblySolver, CGMatrixFreeSolver)
            @testset "$Solver" begin
                problem = HeatConductionProblem(
                    (2, 2),
                    (width / 2, width / 2),
                    1.0;
                    Tleft=Tair,
                    Tright=Tair,
                    convection=convection,
                )
                solver = FEASolver(Solver, problem; abstol=1e-10)
                solver()
                Q = copy(solver.elementinfo.fixedload)
                solver(; rhs=Q, assemble_f=false)
                @test solver.lhs ≈ solver.u atol = 1e-8

                rhs_matrix = hcat(Q, Q)
                lhs_matrix = zeros(length(Q), 2)
                solver(; rhs=rhs_matrix, lhs=lhs_matrix, assemble_f=false)
                @test lhs_matrix[:, 1] ≈ solver.u atol = 1e-8
                @test lhs_matrix[:, 2] ≈ solver.u atol = 1e-8
            end
        end
    end

    @testset "Heat flux and convection loads add" begin
        problem = HeatConductionProblem(
            (2, 2),
            (1.0, 1.0),
            1.0;
            Tleft=0.0,
            Tright=0.0,
            heatflux=Dict("bottom" => 100.0),
            convection=Dict("top" => (10.0, 20.0)),
        )
        solver = FEASolver(DirectSolver, problem)
        expected = 100.0 * 2.0 + 10.0 * 20.0 * 2.0
        @test sum(solver.elementinfo.fixedload) ≈ expected
    end

    @testset "Solver agreement and gradients with convection" begin
        nels = (4, 3)
        problem = HeatConductionProblem(
            nels,
            (1.0, 1.0),
            1.0;
            Tleft=100.0,
            Tright=0.0,
            heatflux=Dict("bottom" => 2.0),
            convection=Dict("top" => (5.0, 20.0)),
        )
        x = fill(0.6, prod(nels))
        direct = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        direct.vars .= x
        direct()
        for Solver in (CGAssemblySolver, CGMatrixFreeSolver)
            solver = FEASolver(
                Solver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0), abstol=1e-10
            )
            solver.vars .= x
            solver()
            @test solver.u ≈ direct.u atol = 1e-5
        end

        tc = ThermalComplianceFun(direct)
        f = z -> tc(PseudoDensities(z))
        gz = Zygote.gradient(f, x)[1]
        fd = FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), f, x)[1]
        @test gz ≈ fd rtol = 1e-5 atol = 1e-7

        tf = TemperatureFun(direct)
        ft = z -> sum(tf(PseudoDensities(z)))
        gz_t = Zygote.gradient(ft, x)[1]
        fd_t = FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), ft, x)[1]
        @test gz_t ≈ fd_t rtol = 1e-5 atol = 1e-7

        for Solver in (CGAssemblySolver, CGMatrixFreeSolver)
            solver = FEASolver(
                Solver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0), abstol=1e-10
            )
            tcs = ThermalComplianceFun(solver)
            fs = z -> tcs(PseudoDensities(z))
            gs = Zygote.gradient(fs, x)[1]
            @test gs ≈ gz rtol = 1e-3 atol = 1e-5
        end
    end

    @testset "Homogeneous Dirichlet convection gradient" begin
        nels = (3, 2)
        problem = HeatConductionProblem(
            nels,
            (1.0, 1.0),
            1.0;
            Tleft=0.0,
            Tright=0.0,
            heatflux=Dict("bottom" => 5.0),
            convection=Dict("top" => (5.0, 20.0)),
        )
        solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
        tc = ThermalComplianceFun(solver)
        f = z -> tc(PseudoDensities(z))
        x = fill(0.7, prod(nels))
        gz = Zygote.gradient(f, x)[1]
        fd = FiniteDifferences.grad(FiniteDifferences.central_fdm(5, 1), f, x)[1]
        @test f(x) > 0
        @test gz ≈ fd rtol = 1e-5 atol = 1e-7
    end

    @testset "Quadratic and 3D convection" begin
        p2 = HeatConductionProblem(
            (3, 2),
            (1.0, 1.0),
            1.0;
            celltype=:Quadratic,
            Tleft=100.0,
            Tright=0.0,
            convection=Dict("top" => (5.0, 20.0)),
        )
        s2 = FEASolver(DirectSolver, p2)
        s2.vars .= 0.7
        s2()
        @test all(isfinite, s2.u)
        @test size(s2.elementinfo.convectionmatrix) == (ndofs(p2.ch.dh), ndofs(p2.ch.dh))

        p3 = HeatConductionProblem(
            (2, 2, 2),
            (1.0, 1.0, 1.0),
            1.0;
            Tleft=100.0,
            Tright=0.0,
            heatflux=Dict("bottom" => 1.0),
            convection=Dict("top" => (5.0, 20.0)),
        )
        s3 = FEASolver(DirectSolver, p3)
        s3.vars .= 0.5
        s3()
        @test all(isfinite, s3.u)
        @test nnz(s3.elementinfo.convectionmatrix) > 0
    end
end
