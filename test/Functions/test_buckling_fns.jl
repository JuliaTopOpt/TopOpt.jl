using TopOpt, Zygote, FiniteDifferences, LinearAlgebra, Test, Random, SparseArrays
const FDM = FiniteDifferences
using Ferrite: ndofs_per_cell, getncells
using TopOpt: ndofs
using TopOpt.Utilities: getpenalty
using Arpack
include("..//truss_topopt_problems//utils.jl")

gm_ins_dir = joinpath(@__DIR__, "..", "truss_topopt_problems", "instances", "ground_meshes");

@testset "AssembleKFun" begin
    nels = (2, 2)
    problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0; celltype=:Quadratic)
    ak = AssembleKFun(problem)
    dh = problem.ch.dh
    total_ndof = ndofs(dh)
    T = eltype(problem.E)
    einfo = ElementFEAInfo(problem)
    k = size(einfo.Kes[1], 1)
    N = length(einfo.Kes)
    for _ in 1:3
        v = rand(T, total_ndof)
        f = Kx -> sum(ak(Kx) * v)
        Kes = [rand(T, k, k) for _ in 1:N]
        Kes .= transpose.(Kes) .+ Kes
        val1, grad1 = NonconvexCore.value_gradient(f, Kes)
        val2, grad2 = f(Kes), Zygote.gradient(f, Kes)[1]
        grad3 = FDM.grad(central_fdm(5, 1), f, Kes)[1]
        @test val1 == val2
        @test norm(grad1 - grad2) == 0
        map(eachindex(grad2)) do i
            g1 = grad2[i]
            _g2 = grad3[i]
            g2 = (_g2' + _g2) / 2
            @test norm(g1 - g2) <= 1e-4
        end
    end
end

@testset "ElementKFun" begin
    nels = (2, 2)
    problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0; celltype=:Quadratic)
    solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(1.0))

    ek = ElementKFun(solver)
    dh = problem.ch.dh
    T = eltype(problem.E)
    N = getncells(dh.grid)
    k = ndofs_per_cell(dh)

    # * check stiffness matrix consistency
    Kes_1 = ek(PseudoDensities(ones(T, prod(nels))))
    for (ci, (k1, k0)) in enumerate(zip(Kes_1, solver.elementinfo.Kes))
        @test k1 ≈ k0
    end

    for _ in 1:3
        vs = [rand(T, k, k) for i in 1:N]
        f = x -> begin
            Kes = ek(PseudoDensities(x))
            sum([sum(Kes[i] * vs[i]) for i in eachindex(x)])
        end

        x = clamp.(rand(prod(nels)), 0.1, 1.0)

        val1, grad1 = NonconvexCore.value_gradient(f, x)
        val2, grad2 = f(x), Zygote.gradient(f, x)[1]
        grad3 = FDM.grad(central_fdm(5, 1), f, x)[1]
        @test val1 == val2
        @test norm(grad1 - grad2) == 0
        @test norm(grad1 - grad3) <= 1e-5
    end
end

@testset "TrussElementKσFun $problem_dim" for problem_dim in ["2d", "3d"]
    file_name = "tim_$(problem_dim).json"
    problem_file = joinpath(gm_ins_dir, file_name)

    mats = TrussFEAMaterial(1.0, 0.3)
    crossecs = TrussFEACrossSec(800.0)

    node_points, elements, _, _, fixities, load_cases = load_truss_json(problem_file)
    ndim, nnodes, ncells = length(node_points[1]), length(node_points), length(elements)
    loads = load_cases["0"]

    problem = TrussProblem(node_points, elements, loads, fixities, mats, crossecs)
    solver = FEASolver(DirectSolver, problem)
    solver()
    u = solver.u

    esigk = TrussElementKσFun(problem, solver)
    nels = length(solver.vars)
    dh = problem.ch.dh
    T = eltype(u)
    N = getncells(dh.grid)
    k = ndofs_per_cell(dh)

    # * check geometric stiffness matrix consistency
    Kσs_0 = get_truss_Kσs(problem, u, solver.elementinfo.cellvalues)
    # The solver's penalty and xmin are used by TrussElementKσFun to scale Kσ
    penalty = getpenalty(solver)
    xmin = solver.xmin

    for _ in 1:3
        vs = [rand(T, k, k) for i in 1:N]
        f =
            x -> begin
                Keσs = esigk(TopOpt.Functions.DisplacementResult(u), PseudoDensities(x))
                sum([sum(Keσs[i] * vs[i]) for i in eachindex(x)])
            end

        x = clamp.(rand(nels), 0.1, 1.0)

        Kσs_1 = esigk(TopOpt.Functions.DisplacementResult(u), PseudoDensities(x))
        for (ci, (k1, k0)) in enumerate(zip(Kσs_1, Kσs_0))
            # TrussElementKσFun now applies the penalty: ρ = density(penalty(x), xmin)
            ρ_e = TopOpt.Utilities.density(penalty(x[ci]), xmin)
            @test k1 ≈ k0 * ρ_e
        end

        val1, grad1 = NonconvexCore.value_gradient(f, x)
        val2, grad2 = f(x), Zygote.gradient(f, x)[1]
        grad3 = FDM.grad(central_fdm(5, 1), f, x)[1]
        @test val1 == val2
        @test norm(grad1 - grad2) == 0
        @test norm(grad1 - grad3) <= 1e-5
    end
end

@testset "TrussElementKσFun API Test" begin
    # Test TrussElementKσFun with DisplacementResult and PseudoDensities
    problem_file = joinpath(gm_ins_dir, "tim_2d.json")

    mats = TrussFEAMaterial(1.0, 0.3)
    crossecs = TrussFEACrossSec(800.0)

    node_points, elements, _, _, fixities, load_cases = load_truss_json(problem_file)
    loads = load_cases["0"]

    problem = TrussProblem(node_points, elements, loads, fixities, mats, crossecs)
    solver = FEASolver(DirectSolver, problem)
    solver()

    # Test TrussElementKσFun construction
    esigk = TrussElementKσFun(problem, solver)
    n_cells = length(solver.vars)
    n_dofs = length(solver.u)

    # Test with DisplacementResult
    u_vec = rand(n_dofs)
    u = TopOpt.Functions.DisplacementResult(u_vec)
    x = PseudoDensities(ones(n_cells))

    # Call the operator
    Kσs = esigk(u, x)
    @test length(Kσs) == n_cells
    @test all(k -> size(k, 1) == size(k, 2), Kσs)

    # Test buckling (truss problems use different API)
    # Truss problems don't have get_Kσs, they use TrussElementKσFun operator
    K, G = buckling(
        problem, solver.globalinfo, solver.elementinfo, x.x, solver.xmin; u=solver.u
    )
    @test size(K) == size(G)
    @test size(K, 1) == n_dofs
end

@testset "apply_boundary" begin
    nels = (2, 2)
    problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0; celltype=:Quadratic)
    ch = problem.ch
    dh = problem.ch.dh
    T = eltype(problem.E)
    total_ndof = ndofs(dh)

    for _ in 1:3
        v = rand(T, total_ndof)
        K = sprand(Float64, total_ndof, total_ndof, 0.75)
        K = K + K'

        function f1(x)
            M = K * sum(x)
            M = apply_boundary_with_zerodiag!(M, ch)
            return sum(M * v)
        end

        function f2(x)
            M = K * sum(x)
            M = apply_boundary_with_meandiag!(M, ch)
            return sum(M * v)
        end

        x = rand(total_ndof)
        for f in [f1, f2]
            val1, grad1 = NonconvexCore.value_gradient(f, x)
            val2, grad2 = f(x), Zygote.gradient(f, x)[1]
            grad3 = FDM.grad(central_fdm(5, 1), f, x)[1]
            @test val1 == val2
            @test norm(grad1 - grad2) == 0
            @test norm(grad1 - grad3) <= 1e-5
        end
    end
end

@testset "Buckling SDP constraint $problem_dim" for problem_dim in ["2d", "3d"]
    file_name = "tim_$(problem_dim).json"
    problem_file = joinpath(gm_ins_dir, file_name)

    mats = TrussFEAMaterial(1.0, 0.3)
    crossecs = TrussFEACrossSec(800.0)

    node_points, elements, _, _, fixities, load_cases = load_truss_json(problem_file)
    ndim, nnodes, ncells = length(node_points[1]), length(node_points), length(elements)
    loads = load_cases["0"]

    problem = TrussProblem(node_points, elements, loads, fixities, mats, crossecs)

    xmin = 0.0001 # minimum density
    p = 4.0 # penalty
    V = 0.5 # maximum volume fraction
    x0 = fill(1.0, ncells) # initial design

    solver = FEASolver(DirectSolver, problem)
    ch = problem.ch
    dh = problem.ch.dh
    total_ndof = ndofs(dh)

    comp = ComplianceFun(solver)
    dp = DisplacementFun(solver)
    assemble_k = AssembleKFun(problem)
    element_k = ElementKFun(solver)
    truss_element_kσ = TrussElementKσFun(problem, solver)

    # * comliance minimization objective
    obj = comp
    c = 1.0 # buckling load multiplier

    function buckling_matrix_constr(x)
        # * Array(K + c*Kσ) ⋟ 0, PSD
        # * solve for the displacement
        xd = PseudoDensities(x)
        u = dp(xd)

        # * x -> Kes, construct all the element stiffness matrices
        # a list of small matrices for each element (cell)
        Kes = element_k(xd)

        # * Kes -> K (global linear stiffness matrix)
        K = assemble_k(Kes)
        K = apply_boundary_with_meandiag!(K, ch)

        # * u_e, x_e -> Ksigma_e
        Kσs = truss_element_kσ(u, xd)

        # * Kσs -> Kσ
        Kσ = assemble_k(Kσs)
        Kσ = apply_boundary_with_zerodiag!(Kσ, ch)

        return Array(K + c * Kσ)
    end

    # * check initial design stability
    @test isfinite(logdet(cholesky(buckling_matrix_constr(x0))))

    for _ in 1:3
        v = rand(eltype(x0), total_ndof)
        f = x -> sum(buckling_matrix_constr(x) * v)

        x = clamp.(rand(ncells), 0.1, 1.0)

        solver.vars = x
        solver()
        K, G = buckling(
            problem, solver.globalinfo, solver.elementinfo, x, solver.xmin; u=solver.u
        )
        @test K + G ≈ buckling_matrix_constr(x)

        val1, grad1 = NonconvexCore.value_gradient(f, x)
        val2, grad2 = f(x), Zygote.gradient(f, x)[1]
        grad3 = FDM.grad(central_fdm(5, 1), f, x)[1]

        @test val1 == val2
        @test norm(grad1 - grad2) == 0
        @test norm(grad1 - grad3) <= 1e-5
    end
end

@testset "buckling applies BCs to Kσ" begin
    # `buckling` must return a Kσ whose prescribed-DOF rows and columns are
    # zeroed (matching the condensed K); unconstrained Kσ rows couple fixed
    # DOFs into the eigenproblem and produce spurious support-localized modes.
    nels = (4, 4)
    problem = PointLoadCantilever(nels, (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem)
    x = fill(0.8, getncells(problem))
    solver.vars .= x
    solver()
    K, Kσ = TopOpt.TopOptProblems.buckling(
        problem, solver.globalinfo, solver.elementinfo, x
    )

    ch = problem.ch
    prescribed = Set(ch.prescribed_dofs)
    @test length(prescribed) > 0
    Kσa = Array(Kσ)
    for d in prescribed
        @test all(iszero, Kσa[d, :])
        @test all(iszero, Kσa[:, d])
        @test iszero(Kσa[d, d])
    end
end

@testset "ContinuumElementKσFun $problem_dim" for problem_dim in ["2d", "3d"]
    Random.seed!(42)
    if problem_dim == "2d"
        problem = PointLoadCantilever((8, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    else
        problem = PointLoadCantilever((4, 4, 4), (1.0, 1.0, 1.0), 1.0, 0.3, 1.0)
    end
    solver = FEASolver(DirectSolver, problem; penalty=PowerPenaltyFun(3.0))
    solver.vars .= 1.0
    solver()
    u = solver.u

    eksig = ContinuumElementKσFun(problem, solver)
    nels = getncells(problem)
    T = eltype(u)
    penalty = getpenalty(solver)
    xmin = solver.xmin

    # Consistency with the buckling path: the per-element matrices match
    # `get_Kσs` (same kernel, same penalized-density scaling).
    x = clamp.(rand(nels), 0.1, 1.0)
    Kσs_fun = eksig(TopOpt.Functions.DisplacementResult(u), PseudoDensities(x))
    Kσs_ref = TopOpt.TopOptProblems.get_Kσs(
        problem, u, solver.elementinfo.cellvalues, x, penalty, xmin
    )
    @test length(Kσs_fun) == nels
    for (kf, kr) in zip(Kσs_fun, Kσs_ref)
        @test kf ≈ kr atol = 1e-12
        @test kf ≈ kf'  # geometric stiffness is symmetric
    end

    # Gradient of a scalar functional of the Kσ matrices through the rrule.
    for _ in 1:2
        vs = [rand(T, size(Kσs_fun[1])) for _ in 1:nels]
        f = x -> begin
            Kes = eksig(TopOpt.Functions.DisplacementResult(u), PseudoDensities(x))
            sum(sum(Kes[i] .* vs[i]) for i in eachindex(x))
        end
        xr = clamp.(rand(nels), 0.1, 1.0)
        grad_z = Zygote.gradient(f, xr)[1]
        grad_fd = FDM.grad(central_fdm(5, 1), f, xr)[1]
        @test norm(grad_z - grad_fd) <= 1e-5 * max(1.0, norm(grad_fd))
    end
end

@testset "ElementKFun and AssembleKFun audit follow-ups" begin
    T = Float64
    problem = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(2.0))
    solver.vars .= 0.37
    vars_before = copy(solver.vars)
    ek = ElementKFun(solver)
    @test solver.vars == vars_before
    x1 = fill(0.2, length(solver.vars))
    x2 = fill(0.8, length(solver.vars))
    K1 = ek(PseudoDensities(x1))
    K2 = ek(PseudoDensities(x2))
    @test K1[1] ≈ TopOpt.Utilities.get_ρ(0.2, getpenalty(solver), solver.xmin) * ek.Kes_0[1]
    @test K2[1] ≈ TopOpt.Utilities.get_ρ(0.8, getpenalty(solver), solver.xmin) * ek.Kes_0[1]

    ak = AssembleKFun(problem)
    dh = problem.ch.dh
    N = getncells(dh.grid)
    k = ndofs_per_cell(dh)
    Kes = [rand(T, k, k) for _ in 1:N]
    Kes = Kes .+ transpose.(Kes)
    v = rand(T, ndofs(dh))
    f = Ks -> sum(ak(Ks) * v)
    grad_z = Zygote.gradient(f, Kes)[1]
    grad_fd = FDM.grad(central_fdm(5, 1), f, Kes)[1]
    for (gz, gfd) in zip(grad_z, grad_fd)
        @test gz ≈ (gfd + gfd') / 2 rtol = 1e-4 atol = 1e-6
    end
end
