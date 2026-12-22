using Test
using LinearAlgebra
using SparseArrays
using TopOpt
using PETSc

const PETScExt = Base.get_extension(TopOpt, :TopOptPETScExt)
@assert PETScExt !== nothing "TopOptPETScExt did not load; is PETSc available?"
const MPI = PETScExt.MPI
const PETSC_LIB = PETSc.petsclibs[1]
PETSc.isinitialized(PETSC_LIB) || PETSc.initialize(PETSC_LIB)
const NPROCS = MPI.Comm_size(MPI.COMM_WORLD)
const PETScSolver = PETScExt.PETScSolver
const PETScMatrixFreeSolver = PETScExt.PETScMatrixFreeSolver
const PETScDMDAProblem = PETScExt.PETScDMDAProblem
const PETScDMDAHeatProblem = PETScExt.PETScDMDAHeatProblem
const petsc_dmda_forward = PETScExt.petsc_dmda_forward
const PETScDMPlexProblem = PETScExt.PETScDMPlexProblem
const petsc_dmplex_forward = PETScExt.petsc_dmplex_forward
const PETScDMPlexFilter = PETScExt.PETScDMPlexFilter
const petsc_dmplex_optimize! = PETScExt.petsc_dmplex_optimize!
const PETScDMDAFilter = PETScExt.PETScDMDAFilter
const petsc_dmda_cantilever = PETScExt.petsc_dmda_cantilever
const petsc_dmda_optimize! = PETScExt.petsc_dmda_optimize!
const PETScDMDAThermoElasticProblem = PETScExt.PETScDMDAThermoElasticProblem

if NPROCS == 1
    @testset "TopOptPETScExt: serial PETSc linear solvers" begin
        problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        direct = FEASolver(DirectSolver, problem; xmin=0.01)
        direct.vars .= 0.5
        direct()
        comp_direct = TopOpt.ComplianceFun(direct)
        obj_direct = comp_direct(PseudoDensities(copy(direct.vars)))

        @testset "assembled PETSc KSP" begin
            solver = FEASolver(
                PETScSolver,
                problem;
                xmin=0.01,
                ksp_type="cg",
                pc_type="jacobi",
                ksp_rtol=1e-10,
            )
            solver.vars .= 0.5
            solver()
            @test solver.u ≈ direct.u rtol = 1e-6 atol = 1e-8
            comp = TopOpt.ComplianceFun(solver)
            @test comp(PseudoDensities(copy(solver.vars))) ≈ obj_direct rtol = 1e-6

            # Reuse KSP/PC across design updates; recreate when options change.
            ksp1 = PETScExt.petsc_ksp(solver)
            @test ksp1 !== nothing
            solver.vars .= 0.6
            solver()
            @test PETScExt.petsc_ksp(solver) === ksp1
            updated_direct = FEASolver(DirectSolver, problem; xmin=0.01)
            updated_direct.vars .= 0.6
            updated_direct()
            @test solver.u ≈ updated_direct.u rtol = 1e-6 atol = 1e-8
            solver(; ksp_type="gmres", ksp_rtol=1e-10)
            @test PETScExt.petsc_ksp(solver) !== ksp1
            @test solver.u ≈ updated_direct.u rtol = 1e-6 atol = 1e-8
            PETScExt.destroy_petsc_state!(solver)
            @test PETScExt.petsc_ksp(solver) === nothing
            solver()
            @test PETScExt.petsc_ksp(solver) !== nothing
            @test solver.u ≈ updated_direct.u rtol = 1e-6 atol = 1e-8
            PETScExt.destroy_petsc_state!(solver)

            # Per-call options and inhomogeneous/homogeneous flag.
            heat = HeatConductionProblem(
                (4, 4),
                (1.0, 1.0),
                1.0;
                Tleft=100.0,
                Tright=0.0,
                heatflux=Dict("top" => 1.0),
            )
            h_direct = FEASolver(DirectSolver, heat; xmin=0.01)
            h_petsc = FEASolver(
                PETScSolver,
                heat;
                xmin=0.01,
                ksp_type="cg",
                pc_type="jacobi",
                ksp_rtol=1e-10,
            )
            for s in (h_direct, h_petsc)
                s.vars .= 0.7
            end
            h_direct()
            h_petsc()
            @test h_petsc.u ≈ h_direct.u rtol = 1e-5 atol = 1e-6
            h_direct(; apply_inhomogeneous=false)
            h_petsc(; apply_inhomogeneous=false)
            @test h_petsc.u ≈ h_direct.u rtol = 1e-5 atol = 1e-6
        end

        @testset "options prefixes and nullspaces" begin
            prefixed = FEASolver(
                PETScSolver,
                problem;
                xmin=0.01,
                petsc_prefix="topopt_",
                options_at=:construction,
                ksp_type="cg",
                pc_type="jacobi",
                ksp_rtol=1e-10,
            )
            prefixed.vars .= 0.5
            prefixed()
            @test prefixed.u ≈ direct.u rtol = 1e-6 atol = 1e-8
            prefixed(; ksp_type="gmres", ksp_rtol=1e-10)
            @test prefixed.u ≈ direct.u rtol = 1e-6 atol = 1e-8

            # A prefixed global option takes precedence over constructor defaults.
            db = PETSc.global_options(PETSC_LIB)
            db[:topopt_ksp_max_it] = 1
            try
                limited = FEASolver(
                    PETScSolver,
                    problem;
                    xmin=0.01,
                    petsc_prefix="topopt_",
                    ksp_type="cg",
                    pc_type="jacobi",
                    ksp_rtol=1e-12,
                )
                limited.vars .= 0.5
                @test_throws PETSc.ConvergenceError limited()
            finally
                db[:topopt_ksp_max_it] = false
            end

            opts, prefix, options_at, ns_const, ns_vec = PETScExt._split_petsc_options(
                (; ksp_type="gmres", topopt_ksp_rtol=1e-9, petsc_prefix="topopt_"),
                (; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
            )
            @test prefix == "topopt_"
            @test options_at === :first_solve
            @test ns_const == false
            @test ns_vec === nothing
            @test opts.topopt_ksp_type == "gmres"
            @test opts.topopt_ksp_rtol == 1e-9
            @test !haskey(opts, :petsc_prefix)
            @test_throws ArgumentError PETScExt._split_petsc_options(
                (; ksp_rtol=1e-8, topopt_ksp_rtol=1e-9, petsc_prefix="topopt_"),
                (; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
            )

            # Singular Neumann Laplacian: the constant mode must be removed.
            n = 5
            K = spzeros(Float64, n, n)
            for i in 1:n
                K[i, i] = (i == 1 || i == n) ? 1.0 : 2.0
                i > 1 && (K[i, i - 1] = -1.0)
                i < n && (K[i, i + 1] = -1.0)
            end
            rhs = [1.0, -1.0, 0.0, 0.0, 0.0]
            lhs = zeros(n)
            TopOpt.FEA.solve_system!(
                PETScSolver,
                prefixed,
                Symmetric(K),
                rhs,
                lhs;
                ksp_type="cg",
                pc_type="jacobi",
                ksp_rtol=1e-12,
                ksp_atol=0.0,
                nullspace_constant=true,
            )
            @test norm(K * lhs - rhs) / norm(rhs) < 1e-8
            lhs2 = zeros(n)
            TopOpt.FEA.solve_system!(
                PETScSolver,
                prefixed,
                Symmetric(K),
                rhs,
                lhs2;
                ksp_type="cg",
                pc_type="jacobi",
                ksp_rtol=1e-12,
                ksp_atol=0.0,
                nullspace_vectors=fill(1.0 / sqrt(n), n, 1),
            )
            @test norm(K * lhs2 - rhs) / norm(rhs) < 1e-8
            @test_throws ArgumentError PETScExt._make_petsc_nullspace(
                PETSC_LIB, MPI.COMM_WORLD, n, true, ones(n, 1)
            )
            @test_throws ArgumentError PETScExt._make_petsc_nullspace(
                PETSC_LIB, MPI.COMM_WORLD, n, false, ones(n, 2)
            )
            @test_throws DimensionMismatch PETScExt._make_petsc_nullspace(
                PETSC_LIB, MPI.COMM_WORLD, n, false, ones(n + 1, 1)
            )
            PETScExt.destroy_petsc_state!(prefixed)
        end

        @testset "matrix-free PETSc MatShell" begin
            solver = FEASolver(
                PETScMatrixFreeSolver,
                problem;
                xmin=0.01,
                ksp_type="cg",
                pc_type="jacobi",
                ksp_rtol=1e-10,
            )
            solver.vars .= 0.5
            solver()
            @test solver.u ≈ direct.u rtol = 1e-5 atol = 1e-7
            comp = TopOpt.ComplianceFun(solver)
            @test comp(PseudoDensities(copy(solver.vars))) ≈ obj_direct rtol = 1e-5
            @test TopOpt.FEA.getcompliance(solver) ≈ TopOpt.FEA.getcompliance(direct) rtol =
                1e-5

            ksp1 = PETScExt.petsc_ksp(solver)
            @test ksp1 !== nothing
            solver.vars .= 0.6
            solver()
            @test PETScExt.petsc_ksp(solver) === ksp1
            updated_direct = FEASolver(DirectSolver, problem; xmin=0.01)
            updated_direct.vars .= 0.6
            updated_direct()
            @test solver.u ≈ updated_direct.u rtol = 1e-5 atol = 1e-7
            PETScExt.destroy_petsc_state!(solver)
            @test PETScExt.petsc_ksp(solver) === nothing
            solver()
            @test PETScExt.petsc_ksp(solver) !== nothing
            @test solver.u ≈ updated_direct.u rtol = 1e-5 atol = 1e-7
            PETScExt.destroy_petsc_state!(solver)

            prefixed = FEASolver(
                PETScMatrixFreeSolver,
                problem;
                xmin=0.01,
                petsc_prefix="mf_",
                ksp_type="cg",
                pc_type="jacobi",
                ksp_rtol=1e-10,
            )
            prefixed.vars .= 0.5
            prefixed()
            @test prefixed.u ≈ direct.u rtol = 1e-5 atol = 1e-7
            PETScExt.destroy_petsc_state!(prefixed)
        end
    end
end # NPROCS == 1

@testset "TopOptPETScExt: serial PETSc truss compatibility" begin
    if NPROCS == 1
        truss = TopOpt.TrussTopOptProblems.PointLoadCantileverTruss(
            (4, 2), (1.0, 1.0), 1.0, 0.3, 1.0
        )
        x0 = fill(0.5, TopOpt.getncells(truss))
        direct = FEASolver(DirectSolver, truss; xmin=0.01)
        direct.vars .= x0
        direct()
        for backend in
            (PETScExt.PETScSolver, PETScExt.PETScMatrixFreeSolver, PETScExt.PETScSNESSolver)
            solver = FEASolver(
                backend, truss; xmin=0.01, ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-10
            )
            solver.vars .= x0
            solver()
            @test solver.u ≈ direct.u rtol = 1.0e-6 atol = 1.0e-8
            PETScExt.destroy_petsc_state!(solver)
        end
    end
end

@testset "TopOptPETScExt: distributed DMDA elastic compliance POC" begin
    comm = MPI.COMM_WORLD

    nels = (4, 2)
    sizes = (1.0, 1.0)
    E = 1.0
    nu = 0.3
    xmin = 1.0e-3
    rho = 0.5

    # One distributed forward solve.
    prob = PETScDMDAProblem(nels, sizes, E, nu; comm)
    @test sum(MPI.Allreduce(length(prob.owned_cells), +, comm)) == prod(nels)
    reference = FEASolver(
        DirectSolver,
        PointLoadCantilever(nels, sizes, E, nu, 1.0);
        xmin=xmin,
        penalty=TopOpt.PowerPenaltyFun(1.0),
    )
    reference.vars .= rho
    reference()
    reference_comp = dot(reference.u, reference.globalinfo.f)
    local_rho = fill(rho, length(prob.density))
    fwd = PETScExt._dmda_forward(
        prob;
        density=local_rho,
        penalty=1.0,
        xmin=xmin,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10),
    )
    @test fwd.compliance ≈ reference_comp rtol = 1e-6 atol = 1e-8
    @test fwd.volume_fraction ≈ rho atol = 1e-12
    @test all(isfinite, fwd.gradient)

    # Distributed optimization POC: a few OC iterations reduce compliance.
    res = petsc_dmda_optimize!(
        prob;
        volume_fraction=0.5,
        max_iter=5,
        penalty=3.0,
        xmin=xmin,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
    )
    @test 1 <= res.iterations <= 5
    @test res.volume_fraction ≈ 0.5 atol = 1e-3
    @test length(res.history) == res.iterations
    @test all(isfinite, res.history)
    @test all(x -> xmin - 1e-12 <= x <= 1.0 + 1e-12, res.density)
    @test res.history[1] > res.history[end]

    @testset "distributed Helmholtz filter" begin
        filter = PETScDMDAFilter(prob; rmin=0.25)
        local_x = collect(range(0.2, 0.9; length=length(prob.density)))
        local_y = similar(local_x)
        PETScExt.apply!(local_y, filter, local_x)
        @test all(isfinite, local_y)
        @test minimum(local_x) - 1e-12 <= minimum(local_y)
        @test maximum(local_y) <= maximum(local_x) + 1e-12
        ones_y = similar(local_x)
        PETScExt.apply!(ones_y, filter, ones(length(local_x)))
        @test ones_y ≈ ones(length(local_x)) atol = 1e-10
        PETSc.destroy!(filter)

        filtered = petsc_dmda_optimize!(
            prob;
            volume_fraction=0.5,
            max_iter=5,
            penalty=3.0,
            xmin=xmin,
            ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
            filter_rmin=0.5,
        )
        @test 1 <= filtered.iterations <= 5
        @test filtered.history[1] >= filtered.history[end]
        @test all(isfinite, filtered.history)
        @test filtered.volume_fraction ≈ 0.5 atol = 1e-3
        @test all(x -> xmin - 1e-12 <= x <= 1.0 + 1e-12, filtered.density)
    end

    prob3 = PETScDMDAProblem((2, 2, 2), (1.0, 1.0, 1.0), E, nu; comm)
    filter3 = PETScDMDAFilter(prob3; rmin=0.25)
    local3 = fill(0.5, length(prob3.density))
    out3 = similar(local3)
    PETScExt.apply!(out3, filter3, local3)
    @test out3 ≈ local3 atol = 1e-10
    PETSc.destroy!(filter3)
    PETSc.destroy!(prob3)
    PETSc.destroy!(prob)

    # 3D one-shot helper.
    nels3 = (2, 2, 2)
    fwd3 = petsc_dmda_cantilever(
        nels3,
        (1.0, 1.0, 1.0),
        E,
        nu;
        comm,
        penalty=1.0,
        xmin=xmin,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10),
    )
    ref3 = FEASolver(
        DirectSolver,
        PointLoadCantilever(nels3, (1.0, 1.0, 1.0), E, nu, 1.0);
        xmin=xmin,
        penalty=TopOpt.PowerPenaltyFun(1.0),
    )
    ref3.vars .= rho
    ref3()
    @test fwd3.compliance ≈ dot(ref3.u, ref3.globalinfo.f) rtol = 1e-7 atol = 1e-9
end

@testset "TopOptPETScExt: generalized DMDA elasticity and heat" begin
    comm = MPI.COMM_WORLD
    xmin = 1.0e-3
    rho = 0.5
    ksp_opts = (; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10)

    # Generic elasticity keyword form matches the serial cantilever reference.
    nels = (4, 2)
    sizes = (1.0, 1.0)
    E = 2.0
    nu = 0.3
    force = 1.5
    nodes = ntuple(d -> nels[d] + 1, Val(2))
    load_node = (nodes[1], nels[2] ÷ 2 + 1)
    generic = PETScDMDAProblem(
        nels,
        sizes,
        E,
        nu;
        fixed=(node, comp) -> node[1] == 1,
        loads=[(load_node, 2, -force)],
        comm,
    )
    @test generic.dofs_per_node == 2
    reference = FEASolver(
        DirectSolver,
        PointLoadCantilever(nels, sizes, E, nu, force);
        xmin=xmin,
        penalty=TopOpt.PowerPenaltyFun(1.0),
    )
    reference.vars .= rho
    reference()
    generic_result = petsc_dmda_forward(
        generic;
        density=fill(rho, length(generic.density)),
        penalty=1.0,
        xmin=xmin,
        ksp_opts=ksp_opts,
    )
    @test generic_result.compliance ≈ dot(reference.u, reference.globalinfo.f) rtol = 1e-8 atol =
        1e-10
    @test all(isfinite, generic_result.gradient)
    PETSc.destroy!(generic)

    # Fixed-DOF collections and load dictionaries yield the same solve.
    nels2 = (2, 2)
    fixed_pairs = [((1, y), comp) for y in 1:(nels2[2] + 1) for comp in 1:2]
    fixed_pred = (node, comp) -> node[1] == 1
    load_dict = Dict(((3, 2), 2) => -1.0)
    prob_pred = PETScDMDAProblem(
        nels2, sizes, 1.0, 0.3; fixed=fixed_pred, loads=load_dict, comm
    )
    prob_collection = PETScDMDAProblem(
        nels2, sizes, 1.0, 0.3; fixed=fixed_pairs, loads=[((3, 2), 2, -1.0)], comm
    )
    res_pred = petsc_dmda_forward(prob_pred; penalty=1.0, xmin=xmin, ksp_opts=ksp_opts)
    res_collection = petsc_dmda_forward(
        prob_collection; penalty=1.0, xmin=xmin, ksp_opts=ksp_opts
    )
    @test res_collection.compliance ≈ res_pred.compliance rtol = 1e-10
    @test res_collection.gradient ≈ res_pred.gradient rtol = 1e-10
    PETSc.destroy!(prob_pred)
    PETSc.destroy!(prob_collection)

    # Validation failures.
    @test_throws ArgumentError PETScDMDAProblem(
        nels2, sizes, 1.0, 0.3; fixed=(node, comp) -> 1, loads=load_dict, comm
    )
    @test_throws ArgumentError PETScDMDAProblem(
        nels2, sizes, 1.0, 0.3; fixed=fixed_pred, loads=[((3, 2), 3, -1.0)], comm
    )
    @test_throws ArgumentError PETScDMDAProblem(
        nels2, sizes, 1.0, 0.3; fixed=fixed_pred, loads=[((9, 2), 2, -1.0)], comm
    )
    @test_throws ArgumentError PETScDMDAProblem(
        nels2, sizes, 1.0, 0.3; force=2.0, fixed=fixed_pred, loads=load_dict, comm
    )

    # Scalar 2D heat conduction matches serial TopOpt.
    k = 2.0
    heat_nels = (4, 2)
    heat_sizes = (1.0, 1.0)
    heat_fixed = (node, comp) -> node[1] == 1 || node[1] == heat_nels[1] + 1
    load_xy = (3, 2)
    load_nodeidx = (load_xy[1] - 1) + (load_xy[2] - 1) * (heat_nels[1] + 1) + 1
    heat = PETScDMDAHeatProblem(
        heat_nels,
        heat_sizes,
        k;
        fixed=heat_fixed,
        loads=[(node=load_xy, comp=1, value=2.5)],
        comm,
    )
    @test heat.dofs_per_node == 1
    heat_reference = FEASolver(
        DirectSolver,
        HeatConductionProblem(
            heat_nels, heat_sizes, k; Tleft=0.0, Tright=0.0, cload=Dict(load_nodeidx => 2.5)
        );
        xmin=0.01,
        penalty=TopOpt.PowerPenaltyFun(1.0),
    )
    heat_reference.vars .= rho
    heat_reference()
    heat_result = petsc_dmda_forward(
        heat;
        density=fill(rho, length(heat.density)),
        penalty=1.0,
        xmin=0.01,
        ksp_opts=ksp_opts,
    )
    @test heat_result.compliance ≈ dot(heat_reference.u, heat_reference.globalinfo.f) rtol =
        1e-8 atol = 1e-10
    @test all(isfinite, heat_result.gradient)
    @test_throws ArgumentError PETScDMDAHeatProblem(
        heat_nels, heat_sizes, k; fixed=heat_fixed, loads=[((1, 1), 1, 1.0)], comm
    )
    @test_throws ArgumentError PETScDMDAHeatProblem(
        heat_nels, heat_sizes, k; fixed=heat_fixed, loads=[((9, 1), 1, 1.0)], comm
    )
    PETSc.destroy!(heat)

    # Scalar 3D heat conduction matches serial TopOpt.
    heat_nels3 = (2, 2, 2)
    heat_sizes3 = (1.0, 1.0, 1.0)
    load_xyz = (2, 2, 2)
    load_nodeidx3 =
        (load_xyz[1] - 1) +
        (load_xyz[2] - 1) * (heat_nels3[1] + 1) +
        (load_xyz[3] - 1) * (heat_nels3[1] + 1) * (heat_nels3[2] + 1) +
        1
    heat3 = PETScDMDAHeatProblem(
        heat_nels3,
        heat_sizes3,
        1.0;
        fixed=(node, comp) -> node[1] == 1 || node[1] == heat_nels3[1] + 1,
        loads=[(load_xyz, 1, 1.0)],
        comm,
    )
    heat3_reference = FEASolver(
        DirectSolver,
        HeatConductionProblem(
            heat_nels3,
            heat_sizes3,
            1.0;
            Tleft=0.0,
            Tright=0.0,
            cload=Dict(load_nodeidx3 => 1.0),
        );
        xmin=0.01,
        penalty=TopOpt.PowerPenaltyFun(1.0),
    )
    heat3_reference.vars .= rho
    heat3_reference()
    heat3_result = petsc_dmda_forward(
        heat3;
        density=fill(rho, length(heat3.density)),
        penalty=1.0,
        xmin=0.01,
        ksp_opts=ksp_opts,
    )
    @test heat3_result.compliance ≈ dot(heat3_reference.u, heat3_reference.globalinfo.f) rtol =
        1e-8 atol = 1e-10
    PETSc.destroy!(heat3)

    # Distributed filtered heat optimization reduces thermal compliance.
    heat_opt = PETScDMDAHeatProblem(
        (4, 4),
        (1.0, 1.0),
        1.0;
        fixed=(node, comp) -> node[2] == 1,
        loads=[((3, 5), 1, 1.0)],
        comm,
    )
    heat_opt_result = petsc_dmda_optimize!(
        heat_opt;
        volume_fraction=0.5,
        max_iter=4,
        penalty=1.0,
        xmin=xmin,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
        filter_rmin=1.0,
    )
    @test heat_opt_result.iterations == 4
    @test heat_opt_result.history[1] > heat_opt_result.history[end]
    @test heat_opt_result.volume_fraction ≈ 0.5 atol = 1e-3
    @test all(isfinite, heat_opt_result.history)
    PETSc.destroy!(heat_opt)
end

@testset "TopOptPETScExt: DMDA inhomogeneous heat Dirichlet" begin
    comm = MPI.COMM_WORLD
    xmin = 1.0e-3
    rho = 0.6
    penalty = 3.0
    ksp_opts = (; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-12)

    for nels in ((4, 2), (2, 2, 2))
        D = length(nels)
        sizes = ntuple(_ -> 1.0, D)
        xy = D == 2 ? (3, 2) : (2, 2, 2)
        nodeidx = 1
        stride = 1
        for d in 1:D
            nodeidx += (xy[d] - 1) * stride
            stride *= nels[d] + 1
        end
        load_val = 2.5
        heat = HeatConductionProblem(
            nels, sizes, 1.0; Tleft=100.0, Tright=0.0, cload=Dict(nodeidx => load_val)
        )
        solver = FEASolver(
            DirectSolver, heat; xmin=xmin, penalty=TopOpt.PowerPenaltyFun(penalty)
        )
        solver.vars .= rho
        solver()
        tcf = TopOpt.ThermalComplianceFun(solver)
        x = PseudoDensities(fill(rho, TopOpt.TopOptProblems.getncells(heat)))
        ref_comp, pullback = TopOpt.ChainRulesCore.rrule(tcf, x)
        ref_grad = pullback(1.0)[2].x

        fixed = Dict{Tuple{NTuple{D,Int},Int},Float64}()
        for node in CartesianIndices(ntuple(d -> nels[d] + 1, D))
            if node[1] == 1
                fixed[(Tuple(node), 1)] = 100.0
            elseif node[1] == nels[1] + 1
                fixed[(Tuple(node), 1)] = 0.0
            end
        end
        dmda = PETScDMDAHeatProblem(
            nels, sizes, 1.0; fixed, loads=[(xy, 1, load_val)], comm
        )
        fwd = petsc_dmda_forward(
            dmda;
            density=fill(rho, length(dmda.density)),
            penalty=penalty,
            xmin=xmin,
            ksp_opts=ksp_opts,
        )
        @test fwd.compliance ≈ ref_comp rtol = 1e-8 atol = 1e-10
        owned_cell_ids = [
            PETScExt._global_point_index(Tuple(cell), dmda.nels) + 1 for
            cell in dmda.owned_cells
        ]
        @test fwd.gradient ≈ ref_grad[owned_cell_ids] rtol = 1e-7 atol = 1e-9

        opt = petsc_dmda_optimize!(
            dmda;
            volume_fraction=0.5,
            max_iter=3,
            penalty=3.0,
            xmin=xmin,
            tol=0.0,
            ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10),
        )
        @test opt.iterations == 3
        @test opt.history[end] < opt.history[1]
        @test all(isfinite, opt.history)
        @test opt.volume_fraction ≈ 0.5 atol = 1e-3
        PETSc.destroy!(dmda)
    end

    @test_throws ArgumentError PETScDMDAProblem(
        (2, 2),
        (1.0, 1.0),
        1.0,
        0.3;
        fixed=Dict(((1, 1), 1) => 1.0),
        loads=[((3, 2), 2, -1.0)],
        comm,
    )
    @test_throws ArgumentError PETScDMDAHeatProblem(
        (2, 2), (1.0, 1.0), 1.0; fixed=Dict(((1, 1), 1) => Inf), comm
    )
    @test_throws ArgumentError PETScDMDAHeatProblem(
        (2, 2),
        (1.0, 1.0),
        1.0;
        fixed=Dict(((1, 1), 1) => 100.0),
        loads=[((1, 1), 1, 1.0)],
        comm,
    )
end

@testset "TopOptPETScExt: multi-load and regional constraints" begin
    comm = MPI.COMM_WORLD
    xmin = 1.0e-3
    rho = 0.5
    nels = (4, 2)
    sizes = (1.0, 1.0)
    E = 1.0
    nu = 0.3
    fixed = (node, comp) -> node[1] == 1
    loads1 = [((5, 2), 2, -1.0)]
    loads2 = [((5, 2), 1, 0.5)]
    weights = [0.7, 0.3]
    ksp_opts = (; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10)

    prob1 = PETScDMDAProblem(nels, sizes, E, nu; fixed, loads=loads1, comm)
    prob2 = PETScDMDAProblem(nels, sizes, E, nu; fixed, loads=loads2, comm)
    prob_multi = PETScDMDAProblem(
        nels, sizes, E, nu; fixed, load_cases=[loads1, loads2], comm
    )
    @test length(prob_multi.load_cases) == 2
    @test_throws ArgumentError PETScDMDAProblem(
        nels, sizes, E, nu; fixed, loads=loads1, load_cases=[loads1, loads2], comm
    )
    res1 = petsc_dmda_forward(
        prob1;
        density=fill(rho, length(prob1.density)),
        penalty=1.0,
        xmin=xmin,
        ksp_opts=ksp_opts,
    )
    res2 = petsc_dmda_forward(
        prob2;
        density=fill(rho, length(prob2.density)),
        penalty=1.0,
        xmin=xmin,
        ksp_opts=ksp_opts,
    )
    res_multi = petsc_dmda_forward(
        prob_multi;
        density=fill(rho, length(prob_multi.density)),
        penalty=1.0,
        xmin=xmin,
        ksp_opts=ksp_opts,
        load_weights=weights,
    )
    @test res_multi.compliance_by_case[1] ≈ res1.compliance rtol = 1e-10
    @test res_multi.compliance_by_case[2] ≈ res2.compliance rtol = 1e-10
    @test res_multi.compliance ≈ weights[1] * res1.compliance + weights[2] * res2.compliance rtol =
        1e-10
    @test res_multi.gradient ≈ weights[1] .* res1.gradient .+ weights[2] .* res2.gradient rtol =
        1e-9
    @test res_multi.load_weights == weights
    @test_throws DimensionMismatch petsc_dmda_forward(
        prob_multi; load_weights=[1.0], ksp_opts
    )
    @test_throws ArgumentError petsc_dmda_forward(
        prob_multi; load_weights=[1.0, -0.1], ksp_opts
    )
    @test_throws ArgumentError petsc_dmda_forward(
        prob_multi; load_weights=[0.0, 0.0], ksp_opts
    )
    for p in (prob1, prob2, prob_multi)
        PETSc.destroy!(p)
    end

    # Multi-load optimization with a disjoint regional volume cap.
    prob = PETScDMDAProblem(nels, sizes, E, nu; fixed, load_cases=[loads1, loads2], comm)
    region_mask = cell -> cell[1] <= 2
    results = petsc_dmda_optimize!(
        prob;
        volume_fraction=0.5,
        max_iter=5,
        penalty=3.0,
        xmin=xmin,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
        load_weights=weights,
        constraints=[(mask=region_mask, volume_fraction=0.4)],
    )
    @test results.iterations <= 5
    @test results.volume_fraction ≈ 0.5 atol = 1e-3
    @test results.region_volume_fractions[1] ≈ 0.4 atol = 1e-3
    @test length(results.case_compliances) == 2
    @test all(isfinite, results.case_compliances)
    @test all(isfinite, results.history)
    @test results.history[2] >= results.history[end]
    feasible = [cell[1] <= 2 ? 0.4 : 0.6 for cell in prob.owned_cells]
    baseline = petsc_dmda_forward(
        prob;
        density=feasible,
        penalty=3.0,
        xmin=xmin,
        load_weights=weights,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
    )
    @test results.compliance < baseline.compliance
    @test_throws ArgumentError petsc_dmda_optimize!(
        prob;
        max_iter=1,
        constraints=[(cell -> cell[1] <= 2, 0.4), (cell -> cell[2] <= 1, 0.4)],
    )
    @test_throws ArgumentError petsc_dmda_optimize!(
        prob; max_iter=1, constraints=[(cell -> false, 0.4)]
    )
    @test_throws ArgumentError petsc_dmda_optimize!(
        prob; max_iter=1, constraints=[(cell -> 1, 0.4)]
    )
    PETSc.destroy!(prob)

    # Multi-load heat forward matches separate heat solves.
    heat_fixed = (node, comp) -> node[1] == 1 || node[1] == 5
    heat_loads1 = [((3, 2), 1, 1.0)]
    heat_loads2 = [((2, 1), 1, 0.5)]
    heat1 = PETScDMDAHeatProblem(
        (4, 2), sizes, 1.0; fixed=heat_fixed, loads=heat_loads1, comm
    )
    heat2 = PETScDMDAHeatProblem(
        (4, 2), sizes, 1.0; fixed=heat_fixed, loads=heat_loads2, comm
    )
    heat_multi = PETScDMDAHeatProblem(
        (4, 2), sizes, 1.0; fixed=heat_fixed, load_cases=[heat_loads1, heat_loads2], comm
    )
    h1 = petsc_dmda_forward(heat1; penalty=1.0, xmin=xmin, ksp_opts=ksp_opts)
    h2 = petsc_dmda_forward(heat2; penalty=1.0, xmin=xmin, ksp_opts=ksp_opts)
    hm = petsc_dmda_forward(
        heat_multi; penalty=1.0, xmin=xmin, ksp_opts=ksp_opts, load_weights=[2.0, 1.0]
    )
    @test hm.compliance ≈ 2.0 * h1.compliance + h2.compliance rtol = 1e-10
    @test hm.compliance_by_case[1] ≈ h1.compliance rtol = 1e-10
    @test hm.compliance_by_case[2] ≈ h2.compliance rtol = 1e-10
    for p in (heat1, heat2, heat_multi)
        PETSc.destroy!(p)
    end
end

@testset "TopOptPETScExt: distributed DMPlex adapter" begin
    comm = MPI.COMM_WORLD
    rho = 0.5
    xmin = 1.0e-3
    penalty = 1.0
    ksp_opts = (; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10)

    for nels in ((4, 2), (2, 2, 2))
        sizes = ntuple(_ -> 1.0, length(nels))
        E = 1.0
        nu = 0.3
        force = 1.0
        problem = PointLoadCantilever(nels, sizes, E, nu, force)
        solver = FEASolver(
            DirectSolver, problem; xmin=xmin, penalty=TopOpt.PowerPenaltyFun(penalty)
        )
        solver.vars .= rho
        solver()
        comp_fun = TopOpt.ComplianceFun(solver)
        ref_comp = comp_fun(PseudoDensities(copy(solver.vars)))
        ref_grad = copy(comp_fun.grad)

        dprob = PETScDMPlexProblem(problem; comm)
        @test MPI.Allreduce(length(dprob.density), +, comm) ==
            TopOpt.TopOptProblems.getncells(problem)
        @test length(dprob.local_cell_ids) == length(dprob.density)
        fwd = petsc_dmplex_forward(
            dprob; density=dprob.density, penalty=penalty, xmin=xmin, ksp_opts=ksp_opts
        )
        @test fwd.compliance ≈ ref_comp rtol = 1e-8 atol = 1e-10
        @test fwd.gradient ≈ ref_grad[dprob.local_cell_ids] rtol = 1e-8 atol = 1e-10
        @test fwd.volume_fraction ≈ rho atol = 1e-12
        PETSc.destroy!(dprob)
        @test_throws ArgumentError petsc_dmplex_forward(dprob)
    end

    for (nels, load_nodeidx) in (((4, 2), 8), ((2, 2, 2), 8))
        sizes = ntuple(_ -> 1.0, length(nels))
        heat = HeatConductionProblem(
            nels, sizes, 1.0; Tleft=0.0, Tright=0.0, cload=Dict(load_nodeidx => 1.0)
        )
        solver = FEASolver(
            DirectSolver, heat; xmin=xmin, penalty=TopOpt.PowerPenaltyFun(penalty)
        )
        solver.vars .= rho
        solver()
        tcf = TopOpt.ThermalComplianceFun(solver)
        x = PseudoDensities(copy(solver.vars))
        ref_comp, pullback = TopOpt.ChainRulesCore.rrule(tcf, x)
        ref_grad = pullback(1.0)[2].x

        dprob = PETScDMPlexProblem(heat; comm)
        fwd = petsc_dmplex_forward(
            dprob; density=dprob.density, penalty=penalty, xmin=xmin, ksp_opts=ksp_opts
        )
        @test fwd.compliance ≈ ref_comp rtol = 1e-8 atol = 1e-10
        @test fwd.gradient ≈ ref_grad[dprob.local_cell_ids] rtol = 1e-8 atol = 1e-10
        @test fwd.volume_fraction ≈ rho atol = 1e-12
        PETSc.destroy!(dprob)
    end
end

@testset "TopOptPETScExt: DMPlex multi-load and regional optimization" begin
    comm = MPI.COMM_WORLD
    xmin = 1.0e-3
    rho = 0.5
    penalty = 1.0
    ksp_opts = (; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10)
    nels = (4, 2)
    sizes = (1.0, 1.0)
    E = 1.0
    nu = 0.3
    base = PointLoadCantilever(nels, sizes, E, nu, 1.0)
    ndofs = TopOpt.TopOptProblems.ndofs(base.ch.dh)
    node, force = first(TopOpt.TopOptProblems.getcloaddict(base))
    dofs = base.metadata.node_dofs[:, node]
    F = spzeros(ndofs, 2)
    F[dofs, 1] .= force
    F[dofs[1], 2] = 1.0
    weights = [0.7, 0.3]
    multi_problem = MultiLoad(base, F)
    dprob = PETScDMPlexProblem(multi_problem; comm)
    @test dprob.load_matrix === F
    @test PETScExt._dmplex_load_case_count(dprob) == 2

    fwd = petsc_dmplex_forward(
        dprob;
        density=fill(rho, length(dprob.density)),
        penalty=penalty,
        xmin=xmin,
        ksp_opts=ksp_opts,
        load_weights=weights,
    )
    solver = FEASolver(
        DirectSolver, multi_problem; xmin=xmin, penalty=TopOpt.PowerPenaltyFun(penalty)
    )
    block = TopOpt.BlockComplianceFun(multi_problem, solver; method=:exact)
    x = PseudoDensities(fill(rho, TopOpt.TopOptProblems.getncells(base)))
    _, pullback = TopOpt.ChainRulesCore.rrule(block, x)
    ref_cases = block(x)
    ref_grad = pullback(weights)[2].x
    @test fwd.compliance_by_case ≈ ref_cases rtol = 1e-8 atol = 1e-10
    @test fwd.compliance ≈ dot(weights, ref_cases) rtol = 1e-8 atol = 1e-10
    @test fwd.gradient ≈ ref_grad[dprob.local_cell_ids] rtol = 1e-8 atol = 1e-9
    @test fwd.volume_fraction ≈ rho atol = 1e-12
    @test fwd.load_weights == weights

    @test_throws DimensionMismatch petsc_dmplex_forward(
        dprob; density=fill(rho, length(dprob.density)), load_weights=[1.0], ksp_opts
    )
    @test_throws ArgumentError petsc_dmplex_forward(
        dprob; density=fill(rho, length(dprob.density)), load_weights=[1.0, -0.1], ksp_opts
    )
    @test_throws ArgumentError petsc_dmplex_forward(
        dprob; density=fill(rho, length(dprob.density)), load_weights=[0.0, 0.0], ksp_opts
    )
    bad_f = spzeros(ndofs, 1)
    bad_f[first(dofs), 1] = Inf
    @test_throws ArgumentError PETScDMPlexProblem(MultiLoad(base, bad_f); comm)
    @test_throws ArgumentError PETScDMPlexProblem(MultiLoad(base, spzeros(ndofs, 0)); comm)
    @test_throws DimensionMismatch PETScDMPlexProblem(
        MultiLoad(base, spzeros(ndofs + 1, 1)); comm
    )

    region_mask = cellid -> cellid <= 4
    results = petsc_dmplex_optimize!(
        dprob;
        volume_fraction=0.5,
        max_iter=5,
        penalty=3.0,
        xmin=xmin,
        ksp_opts=ksp_opts,
        load_weights=weights,
        constraints=[(mask=region_mask, volume_fraction=0.4)],
    )
    @test results.iterations <= 5
    @test results.volume_fraction ≈ 0.5 atol = 1e-3
    @test results.region_volume_fractions[1] ≈ 0.4 atol = 1e-3
    @test length(results.case_compliances) == 2
    @test all(isfinite, results.case_compliances)
    @test all(isfinite, results.history)
    @test results.history[2] >= results.history[end]
    feasible = [cellid <= 4 ? 0.4 : 0.6 for cellid in dprob.local_cell_ids]
    baseline = petsc_dmplex_forward(
        dprob;
        density=feasible,
        penalty=3.0,
        xmin=xmin,
        load_weights=weights,
        ksp_opts=ksp_opts,
    )
    @test results.compliance < baseline.compliance
    @test_throws ArgumentError petsc_dmplex_optimize!(
        dprob;
        max_iter=1,
        constraints=[(cellid -> cellid <= 2, 0.4), (cellid -> cellid >= 2, 0.4)],
    )
    @test_throws ArgumentError petsc_dmplex_optimize!(
        dprob; max_iter=1, constraints=[(cellid -> false, 0.4)]
    )
    @test_throws ArgumentError petsc_dmplex_optimize!(
        dprob; max_iter=1, constraints=[(cellid -> 1, 0.4)]
    )
    PETSc.destroy!(dprob)

    # Non-MultiLoad DMPlex problems still expose a single load case.
    single_problem = PETScExt.PETScDMPlexProblem(base; comm)
    single_fwd = petsc_dmplex_forward(
        single_problem; density=single_problem.density, penalty=penalty, xmin=xmin, ksp_opts
    )
    @test length(single_fwd.compliance_by_case) == 1
    @test single_fwd.compliance_by_case[1] ≈ single_fwd.compliance
    @test single_fwd.load_weights == [1.0]
    PETSc.destroy!(single_problem)
end

@testset "TopOptPETScExt: DMPlex inhomogeneous heat and load_matrix" begin
    comm = MPI.COMM_WORLD
    xmin = 1.0e-3
    rho = 0.6
    penalty = 3.0
    ksp_opts = (; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-12)

    for nels in ((4, 2), (2, 2, 2))
        sizes = ntuple(_ -> 1.0, length(nels))
        heat = HeatConductionProblem(
            nels, sizes, 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
        )
        solver = FEASolver(
            DirectSolver, heat; xmin=xmin, penalty=TopOpt.PowerPenaltyFun(penalty)
        )
        solver.vars .= rho
        solver()
        tcf = TopOpt.ThermalComplianceFun(solver)
        x = PseudoDensities(fill(rho, TopOpt.TopOptProblems.getncells(heat)))
        ref_comp, pullback = TopOpt.ChainRulesCore.rrule(tcf, x)
        ref_grad = pullback(1.0)[2].x

        dprob = PETScDMPlexProblem(heat; comm)
        fwd = petsc_dmplex_forward(
            dprob;
            density=fill(rho, length(dprob.density)),
            penalty=penalty,
            xmin=xmin,
            ksp_opts=ksp_opts,
        )
        @test fwd.compliance ≈ ref_comp rtol = 1e-8 atol = 1e-10
        @test fwd.gradient ≈ ref_grad[dprob.local_cell_ids] rtol = 1e-7 atol = 1e-9

        heat2 = HeatConductionProblem(
            nels, sizes, 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 2.0)
        )
        Q1 = TopOpt.TopOptProblems.ElementFEAInfo(heat).fixedload
        Q2 = TopOpt.TopOptProblems.ElementFEAInfo(heat2).fixedload
        F = hcat(Q1, Q2)
        multi = PETScDMPlexProblem(heat; comm, load_matrix=F)
        mfwd = petsc_dmplex_forward(
            multi;
            density=fill(rho, length(multi.density)),
            penalty=penalty,
            xmin=xmin,
            ksp_opts=ksp_opts,
            load_weights=[0.7, 0.3],
        )
        dprob2 = PETScDMPlexProblem(heat2; comm)
        fwd2 = petsc_dmplex_forward(
            dprob2;
            density=fill(rho, length(dprob2.density)),
            penalty=penalty,
            xmin=xmin,
            ksp_opts=ksp_opts,
        )
        @test mfwd.compliance_by_case[1] ≈ fwd.compliance rtol = 1e-8 atol = 1e-10
        @test mfwd.compliance_by_case[2] ≈ fwd2.compliance rtol = 1e-8 atol = 1e-10
        @test mfwd.compliance ≈ dot([0.7, 0.3], mfwd.compliance_by_case) rtol = 1e-8
        second_index = Dict(cellid => k for (k, cellid) in enumerate(dprob2.local_cell_ids))
        second_grad = [
            fwd2.gradient[second_index[cellid]] for cellid in dprob.local_cell_ids
        ]
        @test mfwd.gradient ≈ 0.7 .* fwd.gradient .+ 0.3 .* second_grad rtol = 1e-7 atol =
            1e-9
        @test mfwd.load_weights == [0.7, 0.3]
        PETSc.destroy!(multi)
        PETSc.destroy!(dprob2)
        PETSc.destroy!(dprob)
    end

    heat_opt = HeatConductionProblem(
        (4, 2), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    dprob_opt = PETScDMPlexProblem(heat_opt; comm)
    opt = petsc_dmplex_optimize!(
        dprob_opt;
        volume_fraction=0.5,
        max_iter=4,
        penalty=3.0,
        xmin=xmin,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10),
    )
    @test 1 <= opt.iterations <= 4
    @test opt.history[2] < opt.history[1]
    @test all(isfinite, opt.history)
    @test opt.volume_fraction ≈ 0.5 atol = 1e-3
    PETSc.destroy!(dprob_opt)

    ndofs = TopOpt.TopOptProblems.ndofs(heat_opt.ch.dh)
    @test_throws DimensionMismatch PETScDMPlexProblem(
        heat_opt; comm, load_matrix=zeros(ndofs + 1, 1)
    )
    @test_throws ArgumentError PETScDMPlexProblem(
        heat_opt; comm, load_matrix=zeros(ndofs, 0)
    )
    badmat = zeros(ndofs, 1)
    badmat[1, 1] = Inf
    @test_throws ArgumentError PETScDMPlexProblem(heat_opt; comm, load_matrix=badmat)

    base = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    @test !isempty(base.ch.prescribed_dofs)
    fill!(base.ch.inhomogeneities, 1.0)
    @test_throws ArgumentError PETScDMPlexProblem(base; comm)

    base_zero = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    ndofs_base = TopOpt.TopOptProblems.ndofs(base_zero.ch.dh)
    F_zero = spzeros(ndofs_base, 1)
    multi_zero = MultiLoad(base_zero, F_zero)
    @test_throws ArgumentError PETScDMPlexProblem(multi_zero; comm, load_matrix=F_zero)
end

@testset "TopOptPETScExt: distributed VTK export" begin
    comm = MPI.COMM_WORLD
    @test PETScExt._dmda_vtk_corner_offsets(Val(2)) == ((0, 0), (1, 0), (1, 1), (0, 1))
    @test PETScExt._dmda_vtk_corner_offsets(Val(3)) == (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    )
    rank = MPI.Comm_rank(comm)
    tmpdir = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    try
        dmda = PETScDMDAProblem((4, 2), (1.0, 1.0), 1.0, 0.3; comm)
        fill!(dmda.density, 0.75)
        dmda_files = save_mesh(joinpath(tmpdir, "dmda_design"), dmda)
        if rank == 0
            @test length(dmda_files) == 1
            @test all(isfile, dmda_files)
            @test all(filesize(f) > 0 for f in dmda_files)
        else
            @test isempty(dmda_files)
        end
        @test_throws DimensionMismatch save_mesh(
            joinpath(tmpdir, "dmda_bad"), dmda, zeros(length(dmda.density) + 1)
        )
        @test_throws ArgumentError save_mesh(
            joinpath(tmpdir, "dmda_bad_obj"), dmda, (foo=1.0,)
        )
        dmda_result_files = save_mesh(
            joinpath(tmpdir, "dmda_result"), dmda, (density=copy(dmda.density),)
        )
        rank == 0 && @test length(dmda_result_files) == 1
        dmda_fwd = petsc_dmda_forward(dmda; density=dmda.density, penalty=1.0, xmin=1e-3)
        @test length(dmda_fwd.solutions) == 1
        @test length(dmda_fwd.solution) == length(dmda_fwd.solutions[1])
        @test length(dmda_fwd.solution) % dmda.dofs_per_node == 0
        dmda_field_files = save_mesh(joinpath(tmpdir, "dmda_field"), dmda, dmda_fwd)
        if rank == 0
            @test length(dmda_field_files) == 1
            @test occursin("displacement", read(dmda_field_files[1], String))
        else
            @test isempty(dmda_field_files)
        end
        @test_throws DimensionMismatch save_mesh(
            joinpath(tmpdir, "dmda_bad_field"), dmda, dmda.density; field=zeros(1)
        )
        PETSc.destroy!(dmda)

        dmda3 = PETScDMDAProblem((2, 2, 2), (1.0, 1.0, 1.0), 1.0, 0.3; comm)
        fill!(dmda3.density, 0.5)
        dmda3_files = save_mesh(joinpath(tmpdir, "dmda3d_design"), dmda3)
        rank == 0 && @test length(dmda3_files) == 1
        rank == 0 && @test all(isfile, dmda3_files)
        PETSc.destroy!(dmda3)

        problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
        dprob = PETScDMPlexProblem(problem; comm)
        fill!(dprob.density, 0.7)
        dplex_files = save_mesh(joinpath(tmpdir, "dmplex_design"), dprob)
        if rank == 0
            @test length(dplex_files) == 1
            @test all(isfile, dplex_files)
            @test all(filesize(f) > 0 for f in dplex_files)
        else
            @test isempty(dplex_files)
        end
        @test_throws DimensionMismatch save_mesh(
            joinpath(tmpdir, "dmplex_bad"), dprob, zeros(length(dprob.density) + 1)
        )
        dplex_result_files = save_mesh(
            joinpath(tmpdir, "dmplex_result"), dprob, (local_density=dprob.density,)
        )
        rank == 0 && @test length(dplex_result_files) == 1
        dplex_fwd = petsc_dmplex_forward(
            dprob; density=dprob.density, penalty=1.0, xmin=1e-3
        )
        @test length(dplex_fwd.solutions) == 1
        @test length(dplex_fwd.solution) > 0
        dplex_field_files = save_mesh(joinpath(tmpdir, "dmplex_field"), dprob, dplex_fwd)
        if rank == 0
            @test length(dplex_field_files) == 1
            @test occursin("displacement", read(dplex_field_files[1], String))
        else
            @test isempty(dplex_field_files)
        end
        PETSc.destroy!(dprob)
        @test_throws ArgumentError save_mesh(joinpath(tmpdir, "dmplex_dead"), dprob)

        heat_problem = HeatConductionProblem(
            (4, 2), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, cload=Dict(8 => 1.0)
        )
        heat_dprob = PETScDMPlexProblem(heat_problem; comm)
        fill!(heat_dprob.density, 0.7)
        heat_dplex_fwd = petsc_dmplex_forward(
            heat_dprob; density=heat_dprob.density, penalty=3.0, xmin=1e-3
        )
        @test length(heat_dplex_fwd.solution) ==
            length(PETScExt._dmplex_owned_node_ids(heat_dprob))
        heat_field_files = save_mesh(
            joinpath(tmpdir, "dmplex_heat_field"), heat_dprob, heat_dplex_fwd
        )
        if rank == 0
            @test length(heat_field_files) == 1
            @test occursin("temperature", read(heat_field_files[1], String))
        else
            @test isempty(heat_field_files)
        end
        PETSc.destroy!(heat_dprob)
    finally
        MPI.Barrier(comm)
        if rank == 0
            rm(tmpdir; recursive=true, force=true)
        end
        MPI.Barrier(comm)
    end
end

@testset "TopOptPETScExt: parallel HDF5 checkpoints" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    tmpdir = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    try
        dmda = PETScDMDAProblem((4, 2), (1.0, 1.0), 1.0, 0.3; comm)
        for (i, cell) in enumerate(dmda.owned_cells)
            dmda.density[i] = 0.45 + 0.05 * cell[1] + 0.01 * cell[2]
        end
        density0 = copy(dmda.density)
        fwd = petsc_dmda_forward(dmda; penalty=1.0, xmin=1e-3)
        path = joinpath(tmpdir, "dmda.h5")
        @test PETScExt.petsc_save_checkpoint(path, dmda, fwd) == path
        if rank == 0
            @test isfile(path)
            @test filesize(path) > 0
        end
        fill!(dmda.density, 0.1)
        loaded = PETScExt.petsc_load_checkpoint(path, dmda; field_name="displacement")
        @test loaded.density ≈ density0
        @test loaded.field ≈ fwd.solution
        @test loaded.field_name == "displacement"
        density_only = PETScExt.petsc_load_checkpoint(path, dmda)
        @test density_only.density ≈ density0
        @test density_only.field === nothing
        @test density_only.field_name === nothing

        custom_path = joinpath(tmpdir, "custom.h5")
        @test PETScExt.petsc_save_checkpoint(
            custom_path, dmda, density0; field=fwd.solution, field_name="u_custom"
        ) == custom_path
        custom_loaded = PETScExt.petsc_load_checkpoint(
            custom_path, dmda; field_name="u_custom"
        )
        @test custom_loaded.density ≈ density0
        @test custom_loaded.field ≈ fwd.solution
        @test custom_loaded.field_name == "u_custom"

        @test_throws ArgumentError PETScExt.petsc_save_checkpoint(
            joinpath(tmpdir, "bad_name.h5"), dmda; field=fwd.solution, field_name="density"
        )
        @test_throws ArgumentError PETScExt.petsc_save_checkpoint(
            joinpath(tmpdir, "empty_name.h5"), dmda; field=fwd.solution, field_name=""
        )
        @test_throws DimensionMismatch PETScExt.petsc_save_checkpoint(
            joinpath(tmpdir, "bad_field.h5"), dmda, density0; field=zeros(1)
        )
        @test_throws ArgumentError PETScExt.petsc_load_checkpoint(
            joinpath(tmpdir, "missing.h5"), dmda
        )
        PETSc.destroy!(dmda)
        @test_throws ArgumentError PETScExt.petsc_save_checkpoint(
            joinpath(tmpdir, "dead.h5"), dmda
        )
        @test_throws ArgumentError PETScExt.petsc_load_checkpoint(
            joinpath(tmpdir, "dead_load.h5"), dmda
        )

        heat = HeatConductionProblem(
            (4, 2), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, cload=Dict(8 => 1.0)
        )
        dprob = PETScDMPlexProblem(heat; comm)
        fill!(dprob.density, 0.65)
        hfwd = petsc_dmplex_forward(dprob; penalty=3.0, xmin=1e-3)
        hpath = joinpath(tmpdir, "heat.h5")
        @test PETScExt.petsc_save_checkpoint(hpath, dprob, hfwd) == hpath
        fill!(dprob.density, 0.2)
        hloaded = PETScExt.petsc_load_checkpoint(hpath, dprob; field_name="temperature")
        @test hloaded.density ≈ fill(0.65, length(dprob.density))
        @test hloaded.field ≈ hfwd.solution
        @test hloaded.field_name == "temperature"
        PETSc.destroy!(dprob)
    finally
        MPI.Barrier(comm)
        if rank == 0
            rm(tmpdir; recursive=true, force=true)
        end
        MPI.Barrier(comm)
    end
end

@testset "TopOptPETScExt: TAO optimization backend" begin
    res = PETScExt.petsc_tao_minimize(
        (x, g) -> begin
            g .= 2 .* (x .- 1)
            sum(abs2, x .- 1)
        end,
        [0.0, 0.0, 0.0];
        lower=[0.0, 0.0, 0.0],
        upper=[2.0, 2.0, 2.0],
        tao_type="blmvm",
        gatol=1e-8,
        grtol=1e-8,
        gttol=1e-8,
        max_iter=100,
        set_from_options=false,
    )
    @test res.x ≈ [1.0, 1.0, 1.0] atol = 1e-5
    @test res.minimum < 1e-8
    @test res.gradient_norm < 1e-6
    @test res.iterations >= 1
    @test res.function_evaluations >= 2

    res2 = PETScExt.petsc_tao_minimize(
        x -> sum(abs2, x .- 1),
        x -> 2 .* (x .- 1),
        [0.0, 0.0];
        lower=0.0,
        upper=2.0,
        tao_type="blmvm",
        gatol=1e-8,
        grtol=1e-8,
        gttol=1e-8,
        max_iter=100,
        set_from_options=false,
    )
    @test res2.x ≈ [1.0, 1.0] atol = 1e-5
    @test res2.minimum < 1e-8

    res3 = PETScExt.petsc_tao_minimize(
        x -> sum(abs2, x .- 2),
        x -> 2 .* (x .- 2),
        [0.0, 0.0];
        tao_type="lmvm",
        gatol=1e-8,
        grtol=1e-8,
        gttol=1e-8,
        max_iter=100,
        set_from_options=false,
    )
    @test res3.x ≈ [2.0, 2.0] atol = 1e-4
    @test res3.minimum < 1e-6

    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), Float64[]; set_from_options=false
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), [NaN]; set_from_options=false
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), [0.0]; lower=[NaN], set_from_options=false
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), [0.0]; lower=[2.0], upper=[1.0], set_from_options=false
    )
    @test_throws DimensionMismatch PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), [0.0]; lower=[0.0, 1.0], set_from_options=false
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), [0.0]; max_iter=-1, set_from_options=false
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), [0.0]; max_funcs=0, set_from_options=false
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), [0.0]; gatol=-1.0, set_from_options=false
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=x; x[1]), [0.0]; tao_type="", set_from_options=false
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=zero(x); NaN),
        [1.0];
        tao_type="lmvm",
        max_iter=1,
        set_from_options=false,
    )
    @test_throws ArgumentError PETScExt.petsc_tao_minimize(
        (x, g) -> (g.=NaN; 1.0), [1.0]; tao_type="lmvm", max_iter=1, set_from_options=false
    )

    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    N = length(solver.vars)
    penalty_weight = 1.0e3
    vfrac = 0.5
    fg = (x, g) -> begin
        c = comp(PseudoDensities(x))
        v = vol(PseudoDensities(x))
        g .= comp.grad
        if v > vfrac
            g .+= 2 * penalty_weight * (v - vfrac) .* vol.grad
        end
        return c + penalty_weight * max(zero(v), v - vfrac)^2
    end
    x0 = fill(0.5, N)
    f0 = fg(x0, zeros(N))
    tao = PETScExt.petsc_tao_minimize(
        fg,
        x0;
        lower=0.01,
        upper=1.0,
        tao_type="blmvm",
        gatol=1e-2,
        grtol=1e-3,
        gttol=1e-3,
        max_iter=8,
        max_funcs=100,
        set_from_options=false,
    )
    @test all(isfinite, tao.x)
    @test all(x -> 0.01 - 1e-12 <= x <= 1.0 + 1e-12, tao.x)
    @test tao.minimum < f0
    @test tao.iterations >= 1
end

@testset "TopOptPETScExt: DMDA transient heat TS" begin
    comm = MPI.COMM_WORLD
    heat_decay = PETScDMDAHeatProblem(
        (4, 2), (1.0, 1.0), 1.0; fixed=(node, comp) -> node[1] == 1 || node[1] == 5, comm
    )
    fill!(heat_decay.density, 1.0)
    res = PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.1, initial_temperature=1.0, penalty=1.0, xmin=1e-3
    )
    @test res.steps == 10
    @test res.final_time ≈ 1.0 atol = 1e-12
    @test all(isfinite, res.solution)
    @test maximum(res.solution) < 1.0
    @test minimum(res.solution) >= -1e-12
    @test res.snes_iterations >= 1
    @test res.ksp_iterations >= 1

    res_cn = PETScExt.petsc_dmda_transient_heat(
        heat_decay;
        final_time=1.0,
        dt=0.1,
        initial_temperature=1.0,
        penalty=1.0,
        xmin=1e-3,
        ts_type=:cn,
    )
    @test res_cn.steps == 10
    @test res_cn.final_time ≈ 1.0 atol = 1e-12
    @test all(isfinite, res_cn.solution)
    @test maximum(res_cn.solution) < 1.0

    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.3
    )
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=0.0, dt=0.1
    )
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.0
    )
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.1, capacity=0.0
    )
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.1, initial_temperature=NaN
    )
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.1, ts_type=:euler
    )
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.1, load_case=2
    )
    @test_throws DimensionMismatch PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.1, density=zeros(length(heat_decay.density) + 1)
    )
    PETSc.destroy!(heat_decay)
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat_decay; final_time=1.0, dt=0.1
    )

    heat = PETScDMDAHeatProblem(
        (4, 2),
        (1.0, 1.0),
        1.0;
        fixed=merge(
            Dict(((1, y), 1) => 100.0 for y in 1:3), Dict(((5, y), 1) => 0.0 for y in 1:3)
        ),
        loads=[((3, 2), 1, 1.0)],
        comm,
    )
    fill!(heat.density, 0.7)
    steady = petsc_dmda_forward(heat; density=heat.density, penalty=3.0, xmin=1e-3)
    transient = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=20.0,
        dt=0.2,
        initial_temperature=0.0,
        penalty=3.0,
        xmin=1e-3,
        ts_type=:beuler,
    )
    @test transient.steps == 100
    @test norm(transient.solution - steady.solution) / norm(steady.solution) < 1e-2
    @test maximum(transient.solution) <= 100.0 + 1e-8
    @test minimum(transient.solution) >= -1e-8
    PETSc.destroy!(heat)

    structural = PETScDMDAProblem((2, 2), (1.0, 1.0), 1.0, 0.3; comm)
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        structural; final_time=1.0, dt=0.1
    )
    PETSc.destroy!(structural)
end

if NPROCS == 1
    @testset "TopOptPETScExt: DMDA filter physical length scaling" begin
        prob = PETScDMDAProblem((2, 1), (4.0, 1.0), 1.0, 0.3; comm=MPI.COMM_WORLD)
        filter = PETScDMDAFilter(prob; rmin=2.0)
        out = similar(prob.density)
        PETScExt.apply!(out, filter, [1.0, 0.0])
        @test out ≈ [5 / 6, 1 / 6] atol = 1e-12
        PETSc.destroy!(filter)
        PETSc.destroy!(prob)
    end

    @testset "TopOptPETScExt: SNES solver backend" begin
        problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        direct = FEASolver(DirectSolver, problem; xmin=0.01)
        direct.vars .= 0.5
        direct()

        solver = FEASolver(
            PETScExt.PETScSNESSolver,
            problem;
            xmin=0.01,
            snes_type="newtonls",
            ksp_type="cg",
            pc_type="jacobi",
            ksp_rtol=1e-10,
            snes_rtol=1e-10,
            snes_atol=1e-10,
        )
        solver.vars .= 0.5
        solver()
        @test solver.u ≈ direct.u rtol = 1e-6 atol = 1e-8
        snes1 = PETScExt.petsc_snes(solver)
        @test snes1 !== nothing
        @test PETScExt.petsc_ksp(solver) === nothing

        solver.vars .= 0.6
        solver()
        @test PETScExt.petsc_snes(solver) === snes1
        direct.vars .= 0.6
        direct()
        @test solver.u ≈ direct.u rtol = 1e-6 atol = 1e-8

        solver(; ksp_type="gmres", ksp_rtol=1e-10, snes_rtol=1e-10)
        @test PETScExt.petsc_snes(solver) !== snes1
        @test solver.u ≈ direct.u rtol = 1e-6 atol = 1e-8

        n = 5
        K = spzeros(Float64, n, n)
        for i in 1:n
            K[i, i] = (i == 1 || i == n) ? 1.0 : 2.0
            i > 1 && (K[i, i - 1] = -1.0)
            i < n && (K[i, i + 1] = -1.0)
        end
        rhs = [1.0, -1.0, 0.0, 0.0, 0.0]
        lhs = zeros(n)
        TopOpt.FEA.solve_system!(
            PETScExt.PETScSNESSolver,
            solver,
            Symmetric(K),
            rhs,
            lhs;
            snes_type="newtonls",
            ksp_type="cg",
            pc_type="jacobi",
            ksp_rtol=1e-12,
            snes_rtol=1e-12,
            snes_atol=1e-12,
            nullspace_constant=true,
        )
        @test norm(K * lhs - rhs) / norm(rhs) < 1e-8
        PETScExt.destroy_petsc_state!(solver)
        @test PETScExt.petsc_snes(solver) === nothing
        solver()
        @test PETScExt.petsc_snes(solver) !== nothing
        PETScExt.destroy_petsc_state!(solver)
    end
end

@testset "TopOptPETScExt: DMPlex filter and optimization" begin
    comm = MPI.COMM_WORLD
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    dprob = PETScDMPlexProblem(problem; comm)
    n = length(dprob.density)
    filter = PETScDMPlexFilter(dprob; rmin=1.0)
    ones_local = ones(n)
    ones_filtered = similar(ones_local)
    PETScExt.apply!(ones_filtered, filter, ones_local)
    @test ones_filtered ≈ ones_local atol = 1e-10
    x = [0.2 + 0.05 * k for k in 1:n]
    y = [0.8 - 0.03 * k for k in 1:n]
    fx = similar(x)
    fy = similar(y)
    PETScExt.apply!(fx, filter, x)
    PETScExt.apply!(fy, filter, y)
    @test all(isfinite, fx)
    @test MPI.Allreduce(dot(x, fy), +, comm) ≈ MPI.Allreduce(dot(y, fx), +, comm) rtol =
        1e-9
    PETSc.destroy!(filter)

    unfiltered = petsc_dmplex_optimize!(
        dprob;
        volume_fraction=0.5,
        max_iter=5,
        penalty=3.0,
        xmin=1.0e-3,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
    )
    @test unfiltered.history[1] > unfiltered.history[end]
    @test unfiltered.volume_fraction ≈ 0.5 atol = 1e-3
    @test 1 <= unfiltered.iterations <= 5

    filtered = petsc_dmplex_optimize!(
        dprob;
        volume_fraction=0.5,
        max_iter=5,
        penalty=3.0,
        xmin=1.0e-3,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
        filter_rmin=1.0,
    )
    @test filtered.history[1] > filtered.history[end]
    @test filtered.volume_fraction ≈ 0.5 atol = 1e-3
    @test all(x -> 1.0e-3 - 1e-12 <= x <= 1.0 + 1e-12, filtered.density)

    external = PETScDMPlexFilter(dprob; rmin=0.75)
    @test_throws ArgumentError petsc_dmplex_optimize!(
        dprob; max_iter=1, filter=external, filter_rmin=0.75
    )
    filtered_external = petsc_dmplex_optimize!(
        dprob;
        volume_fraction=0.5,
        max_iter=3,
        penalty=3.0,
        xmin=1.0e-3,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
        filter=external,
    )
    @test filtered_external.history[1] > filtered_external.history[end]
    @test filtered_external.volume_fraction ≈ 0.5 atol = 1e-3
    PETSc.destroy!(external)
    PETSc.destroy!(dprob)
end

@testset "TopOptPETScExt: advanced solver features and nonlinear SNES" begin
    if NPROCS == 1
        @test "petsc" in PETScExt.petsc_available_direct_solvers()
        @test PETScExt.petsc_direct_solver_available("petsc")
        @test !PETScExt.petsc_direct_solver_available("not-a-petsc-factor-package")

        @test PETScExt.petsc_log_stage(() -> 42, "topopt_petsc_stage") == 42
        logfile = tempname() * ".txt"
        PETScExt.petsc_log_view(logfile)
        @test isfile(logfile)
        @test filesize(logfile) > 0

        # Tied/periodic-style elimination through the constraint helper.
        K = sparse([2.0 -1.0 0.0; -1.0 2.0 -1.0; 0.0 -1.0 2.0])
        f = [1.0, 2.0, 3.0]
        Kr, fr, old_to_new = PETScExt.petsc_tie_constraints(
            K, f; master_to_slaves=Dict(1 => [3])
        )
        @test size(Kr) == (2, 2)
        @test old_to_new == [1, 2, 1]
        @test fr == [4.0, 2.0]
        @test_throws ArgumentError PETScExt.petsc_tie_constraints(
            K, f; master_to_slaves=Dict(1 => [4])
        )
        @test_throws ArgumentError PETScExt.petsc_tie_constraints(
            K, f; master_to_slaves=Dict(1 => [1])
        )

        # Local PetscSF bcast/reduce.
        sf = PETScExt.petsc_sf_graph(collect(0:1), zeros(Int, 2), [1, 0])
        roots = [10.0, 20.0]
        leaves = [0.0, 0.0]
        PETScExt.petsc_sf_bcast!(leaves, sf, roots)
        @test leaves == [20.0, 10.0]
        reduced = [1.0, 2.0]
        PETScExt.petsc_sf_reduce!(reduced, sf, [3.0, 4.0]; op=:sum)
        @test reduced == [5.0, 5.0]
        @test_throws ArgumentError PETScExt.petsc_sf_bcast!(leaves, sf, roots; op=:bogus)
        PETSc.destroy!(sf)
        @test_throws ArgumentError PETScExt.petsc_sf_bcast!(leaves, sf, roots)

        # Field split configured after the first solve, plus a direct PC switch.
        problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
        direct = FEASolver(DirectSolver, problem; xmin=0.01)
        direct.vars .= 0.5
        direct()
        solver = FEASolver(
            PETScSolver, problem; xmin=0.01, ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10
        )
        solver.vars .= 0.5
        @test PETScExt.petsc_pc(solver) === nothing
        @test_throws ArgumentError PETScExt.petsc_field_split!(
            solver, [collect(1:2:length(direct.u)), collect(2:2:length(direct.u))]
        )
        solver()
        @test PETScExt.petsc_pc(solver) !== nothing
        ndof = length(solver.u)
        splits = [collect(1:2:ndof), collect(2:2:ndof)]
        cfg = PETScExt.petsc_field_split!(
            solver, splits; names=["u", "v"], split_type=:additive
        )
        @test cfg isa PETScExt.PetscFieldSplitConfig
        solver()
        @test solver.u ≈ direct.u rtol = 1e-6 atol = 1e-8
        PETScExt.destroy_petsc_state!(solver)
        @test PETScExt.petsc_pc(solver) === nothing

        # Scalable preconditioner pass-through (GAMG) and direct LU options.
        gamg = FEASolver(
            PETScSolver, problem; xmin=0.01, ksp_type="cg", pc_type="gamg", ksp_rtol=1e-10
        )
        gamg.vars .= 0.5
        gamg()
        @test gamg.u ≈ direct.u rtol = 1e-6 atol = 1e-8
        @test PETSc.type_name(PETScExt.petsc_pc(gamg)) === :gamg
        PETScExt.petsc_set_pc!(gamg, :jacobi)
        @test PETSc.type_name(PETScExt.petsc_pc(gamg)) === :jacobi
        PETScExt.destroy_petsc_state!(gamg)

        direct_pc = FEASolver(
            PETScSolver,
            problem;
            xmin=0.01,
            ksp_type="preonly",
            pc_type="lu",
            pc_factor_mat_solver_type="petsc",
        )
        direct_pc.vars .= 0.5
        direct_pc()
        @test direct_pc.u ≈ direct.u rtol = 1e-6 atol = 1e-8
        PETScExt.destroy_petsc_state!(direct_pc)

        # Nonlinear SNES: explicit sparse Jacobian, FD matrix-free, custom JVP.
        b = [2.0, -3.0]
        residual!(r, x) = (r .= x .^ 3 .+ x .- b)
        jacobian(x) = sparse(Diagonal(3 .* x .^ 2 .+ 1))
        sol_j = PETScExt.petsc_snes_solve(residual!, zeros(2); jacobian=jacobian)
        sol_fd = PETScExt.petsc_snes_solve(residual!, zeros(2))
        sol_mv = PETScExt.petsc_snes_solve(
            residual!, zeros(2); (matvec!)=(y, v, x) -> (y .= (3 .* x .^ 2 .+ 1) .* v)
        )
        for sol in (sol_j, sol_fd, sol_mv)
            r = zeros(2)
            residual!(r, sol.x)
            @test norm(r) < 1e-7
        end
        @test sol_j.x ≈ sol_fd.x atol = 1e-8
        @test_throws ArgumentError PETScExt.petsc_snes_solve(
            (r, x) -> (r .= NaN), zeros(2); jacobian=jacobian
        )
        @test_throws ArgumentError PETScExt.petsc_snes_solve(
            residual!, zeros(2); jacobian=jacobian, (matvec!)=(y, v, x) -> (y .= v)
        )
        # Changing sparsity pattern must fail fast.
        changing(x) = x[1] == 0 ? sparse([1.0 0.0; 0.0 1.0]) : sparse([1.0 1.0; 0.0 1.0])
        @test_throws ArgumentError PETScExt.petsc_snes_solve(
            residual!, zeros(2); jacobian=changing
        )
    end
end

@testset "TopOptPETScExt: constrained and distributed TAO" begin
    comm = MPI.COMM_WORLD
    obj(x, g) = (g.=2 .* (x .- 1.0); MPI.Allreduce(sum(abs2, x .- 1.0), +, comm))
    x0 = zeros(3)
    res = PETScExt.petsc_tao_minimize(
        obj,
        x0;
        comm,
        lower=0.0,
        upper=1.0,
        max_iter=50,
        gatol=1e-10,
        grtol=1e-10,
        gttol=1e-10,
    )
    @test res.x ≈ ones(3) atol = 1e-5
    @test res.minimum ≈ 0.0 atol = 1e-8

    monitor_values = Float64[]
    res_mon = PETScExt.petsc_tao_minimize(
        obj,
        x0;
        comm,
        lower=0.0,
        upper=1.0,
        max_iter=5,
        monitor=(x, f, evals) -> push!(monitor_values, f),
    )
    @test !isempty(monitor_values)
    @test all(isfinite, monitor_values)

    if NPROCS == 1
        quad(x, g) = (g.=2 .* x; sum(abs2, x))
        con(x) = [sum(x) - 1.0]
        jac_con(x) = sparse(ones(1, 4))
        equality = PETScExt.petsc_tao_minimize(
            quad,
            fill(0.5, 4);
            constraints=con,
            constraint_jacobian=jac_con,
            constraint_lower=[0.0],
            constraint_upper=[0.0],
            tao_type="almm",
            max_iter=100,
        )
        @test equality.x ≈ fill(0.25, 4) atol = 1e-4
        @test equality.constraint_norm < 1e-6
        inequality = PETScExt.petsc_tao_minimize(
            quad,
            fill(0.5, 4);
            constraints=con,
            constraint_jacobian=jac_con,
            tao_type="almm",
            max_iter=100,
        )
        @test inequality.x ≈ fill(0.25, 4) atol = 1e-4
        @test inequality.constraint_norm < 1e-6
        @test_throws ArgumentError PETScExt.petsc_tao_minimize(
            quad, fill(0.5, 4); constraints=con
        )
        @test_throws DimensionMismatch PETScExt.petsc_tao_minimize(
            quad,
            fill(0.5, 4);
            constraints=x -> [sum(x) - 1.0, 0.0],
            constraint_jacobian=x -> sparse(ones(1, 4)),
        )
        @test_throws ArgumentError PETScExt.petsc_tao_minimize(
            quad,
            fill(0.5, 4);
            constraints=con,
            constraint_jacobian=jac_con,
            constraint_lower=[2.0],
            constraint_upper=[1.0],
        )

        H(x) = 2 * sparse(I, 2, 2)
        hv!(y, v, x) = (y .= 2 .* v)
        r_h = PETScExt.petsc_tao_minimize(
            (x, g) -> (g.=2 .* x; sum(abs2, x)),
            [1.0, 2.0];
            hessian=H,
            tao_type="ntr",
            max_iter=20,
            gatol=1e-8,
            grtol=1e-8,
            gttol=1e-8,
        )
        r_hv = PETScExt.petsc_tao_minimize(
            (x, g) -> (g.=2 .* x; sum(abs2, x)),
            [1.0, 2.0];
            (hessian_vector!)=hv!,
            tao_type="ntr",
            max_iter=20,
            gatol=1e-8,
            grtol=1e-8,
            gttol=1e-8,
        )
        @test r_h.x ≈ zeros(2) atol = 1e-6
        @test r_hv.x ≈ zeros(2) atol = 1e-6
    else
        @test_throws DimensionMismatch PETScExt.petsc_tao_minimize(
            obj,
            x0;
            comm,
            constraints=x -> [sum(x) - 1.0],
            constraint_jacobian=x -> sparse(ones(1, 3)),
        )
    end
end

@testset "TopOptPETScExt: PetscSF communication across ranks" begin
    comm = MPI.COMM_WORLD
    if NPROCS == 2
        rank = MPI.Comm_rank(comm)
        if rank == 0
            sf = PETScExt.petsc_sf_graph(Int[0, 1], Int[], Int[]; comm)
            roots = [10.0, 20.0]
            leaves = Float64[]
            PETScExt.petsc_sf_bcast!(leaves, sf, roots)
            @test isempty(leaves)
        else
            sf = PETScExt.petsc_sf_graph(Int[], Int[0], Int[1]; comm)
            roots = Float64[]
            leaves = [0.0]
            PETScExt.petsc_sf_bcast!(leaves, sf, roots)
            @test leaves == [20.0]
        end
        PETSc.destroy!(sf)
    end
end

@testset "TopOptPETScExt: DMPlex labels, adaptivity, refinement and repartitioning" begin
    comm = MPI.COMM_WORLD
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    dprob = PETScDMPlexProblem(problem; comm)
    names = PETScExt.petsc_dm_labels(dprob)
    @test "depth" in names
    @test !isempty(PETScExt.petsc_dm_label_stratum(dprob, "depth", 0))
    PETScExt.petsc_dm_set_label!(dprob, "topopt_regions", 0, 7)
    @test PETScExt.petsc_dm_label_value(dprob, "topopt_regions", 0) == 7
    @test 0 in PETScExt.petsc_dm_label_stratum(dprob, "topopt_regions", 7)

    refined = PETScExt.petsc_dm_refine(dprob)
    @test refined !== nothing
    PETSc.destroy!(refined)
    repart = PETScExt.petsc_dmplex_repartition(dprob; overlap=0)
    @test repart isa PETSc.LibPETSc.AbstractPetscDM
    PETSc.destroy!(repart)
    @test_throws ArgumentError PETScExt.petsc_dmplex_repartition(dprob; overlap=-1)

    if NPROCS == 1
        dm = PETSc.DMPlex(PETSC_LIB, comm; dim=2, simplex=false, faces=[2, 2], setup=true)
        cells = PETScExt.petsc_dm_label_stratum(dm, "depth", 0)
        @test !isempty(cells)
        PETScExt.petsc_dm_set_label!(
            dm, "adapt", cells[1], Int(PETSc.LibPETSc.DM_ADAPT_REFINE)
        )
        adapted = PETScExt.petsc_dm_adapt_label(dm, "adapt")
        @test adapted !== nothing
        PETSc.destroy!(adapted)
        PETSc.destroy!(dm)
    end
    PETSc.destroy!(dprob)
end

@testset "TopOptPETScExt: HDF5 fields and trajectories" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    dprob = PETScDMPlexProblem(problem; comm)
    fields_file = MPI.bcast(rank == 0 ? tempname() * ".h5" : "", 0, comm)
    custom = collect(1.0:(length(dprob.density)))
    PETScExt.petsc_save_fields_hdf5(
        fields_file, dprob; fields=(; density=copy(dprob.density), custom)
    )
    loaded = PETScExt.petsc_load_fields_hdf5(
        fields_file,
        dprob,
        ("density", "custom");
        local_sizes=(density=length(dprob.density), custom=length(custom)),
    )
    @test loaded.density ≈ dprob.density
    @test loaded.custom ≈ custom
    @test_throws ArgumentError PETScExt.petsc_load_fields_hdf5(
        fields_file * ".missing", dprob, ("density",); local_sizes=length(dprob.density)
    )

    forward = petsc_dmplex_forward(dprob)
    trajectory_file = MPI.bcast(rank == 0 ? tempname() * ".h5" : "", 0, comm)
    PETScExt.petsc_save_trajectory(
        trajectory_file,
        dprob,
        [forward.solution, forward.solution];
        times=[0.0, 1.0],
        field_name="temperature",
    )
    trajectory = PETScExt.petsc_load_trajectory(
        trajectory_file, dprob; field_name="temperature"
    )
    @test trajectory.steps == 2
    @test trajectory.times ≈ [0.0, 1.0]
    @test trajectory.solutions[1] ≈ forward.solution
    @test trajectory.solutions[2] ≈ forward.solution
    @test_throws ArgumentError PETScExt.petsc_load_trajectory(
        trajectory_file, dprob; field_name="times"
    )
    @test_throws DimensionMismatch PETScExt.petsc_save_trajectory(
        trajectory_file,
        dprob,
        [forward.solution];
        times=[0.0, 1.0],
        field_name="temperature",
    )
    PETSc.destroy!(dprob)
end

@testset "TopOptPETScExt: transient heat adaptivity, time-dependent BCs, restart and adjoint" begin
    comm = MPI.COMM_WORLD
    heat = PETScDMDAHeatProblem(
        (4, 2), (1.0, 1.0), 1.0; fixed=(node, comp) -> node[1] == 1 || node[1] == 5, comm
    )
    density = fill(0.6, length(heat.density))
    monitored = Tuple{Int,Float64}[]
    res_mon = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=0.3,
        dt=0.1,
        initial_temperature=1.0,
        density,
        monitor=(step, t, u) -> push!(monitored, (step, Float64(t))),
    )
    @test length(monitored) >= 4
    @test monitored[1] == (0, 0.0)
    @test monitored[end][2] ≈ 0.3 atol = 1e-12
    @test res_mon.rejected_steps >= 0

    adaptive = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=0.5,
        dt=0.1,
        initial_temperature=1.0,
        density,
        adapt_type=:basic,
        rtol=1e-6,
        atol=1e-8,
        dt_min=1.0e-3,
        dt_max=0.2,
    )
    @test adaptive.final_time ≈ 0.5 atol = 1e-12
    @test all(isfinite, adaptive.solution)
    @test adaptive.steps >= 1

    prescribed(node, comp, t) = node[1] == 1 ? 100.0 * t : 0.0
    prescribed_dt(node, comp, t) = node[1] == 1 ? 100.0 : 0.0
    time_dep = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=0.4,
        dt=0.1,
        density,
        prescribed_function=prescribed,
        prescribed_derivative=prescribed_dt,
    )
    @test all(isfinite, time_dep.solution)
    @test MPI.Allreduce(maximum(time_dep.solution), max, comm) > 0.0
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat(
        heat; final_time=0.4, dt=0.1, density, prescribed_derivative=prescribed_dt
    )

    first_half = PETScExt.petsc_dmda_transient_heat(
        heat; final_time=1.0, dt=0.1, initial_temperature=0.0, density
    )
    full = PETScExt.petsc_dmda_transient_heat(
        heat; final_time=2.0, dt=0.1, initial_temperature=0.0, density
    )
    restarted = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=2.0,
        dt=0.1,
        start_time=1.0,
        initial_solution=first_half.solution,
        density,
    )
    @test maximum(abs.(full.solution .- restarted.solution)) < 1e-8
    @test_throws DimensionMismatch PETScExt.petsc_dmda_transient_heat(
        heat; final_time=1.0, dt=0.1, initial_solution=zeros(1), density
    )

    # Discrete adjoint gradient against finite differences.
    adj = PETScExt.petsc_dmda_transient_heat_adjoint(
        heat;
        final_time=0.3,
        dt=0.1,
        initial_temperature=1.0,
        terminal_gradient=ones(length(full.solution)),
        density,
    )
    @test all(isfinite, adj.gradient)
    if !isempty(density)
        eps_fd = 1.0e-6
        d_plus = copy(density)
        d_plus[1] += eps_fd
        f_plus = PETScExt.petsc_dmda_transient_heat(
            heat; final_time=0.3, dt=0.1, initial_temperature=1.0, density=d_plus
        )
        base_forward = PETScExt.petsc_dmda_transient_heat(
            heat; final_time=0.3, dt=0.1, initial_temperature=1.0, density
        )
        q = ones(length(base_forward.solution))
        fd_obj_plus = MPI.Allreduce(dot(q, f_plus.solution), +, comm)
        fd_obj_base = MPI.Allreduce(dot(q, base_forward.solution), +, comm)
        fd = (fd_obj_plus - fd_obj_base) / eps_fd
        @test MPI.Allreduce(adj.gradient[1], +, comm) ≈ fd atol = 1e-4 rtol = 1e-4
    end
end

@testset "TopOptPETScExt: distributed TAO TopOpt drivers" begin
    comm = MPI.COMM_WORLD
    prob = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm)
    fill!(prob.density, 0.75)
    dmda_result = PETScExt.petsc_tao_dmda_optimize!(
        prob;
        volume_fraction=0.5,
        max_iter=3,
        penalty=3.0,
        xmin=0.05,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    )
    @test length(dmda_result.density) == length(prob.density)
    @test 0.05 - 1e-10 <= minimum(dmda_result.density) <= 1.0 + 1e-10
    @test 0.05 - 1e-10 <= maximum(dmda_result.density) <= 1.0 + 1e-10
    @test isfinite(dmda_result.compliance)
    @test 1 <= dmda_result.iterations <= 3
    @test !isempty(dmda_result.history)
    @test abs(dmda_result.volume_fraction - 0.5) < 0.15
    @test isfinite(dmda_result.constraint_norm)
    PETSc.destroy!(prob)

    dprob = PETScDMPlexProblem(PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm)
    fill!(dprob.density, 0.75)
    dmplex_result = PETScExt.petsc_tao_dmplex_optimize!(
        dprob;
        volume_fraction=0.5,
        max_iter=3,
        penalty=3.0,
        xmin=0.05,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    )
    @test length(dmplex_result.density) == length(dprob.density)
    @test isfinite(dmplex_result.compliance)
    @test 1 <= dmplex_result.iterations <= 3
    @test abs(dmplex_result.volume_fraction - 0.5) < 0.1
    PETSc.destroy!(dprob)

    if NPROCS == 2
        quad_fg(x, g) = begin
            g .= 2 .* (x .- 1.0)
            return MPI.Allreduce(sum(abs2, x .- 1.0), +, comm)
        end
        counts = vec(MPI.Allgather(Int[length(zeros(2))], comm))
        rank = MPI.Comm_rank(comm)
        offset = rank == 0 ? 0 : sum(counts[1:rank])
        global_n = sum(counts)
        con(x) = [sum(x) / length(x) - 0.25]
        jac(x) =
            sparse(
                fill(1, length(x)),
                fill(1, length(x)),
                collect((offset + 1):(offset + length(x))),
                1,
                global_n,
            ) ./ length(x)
        res = PETScExt.petsc_tao_minimize(
            quad_fg,
            zeros(2);
            comm,
            constraints=con,
            constraint_jacobian=jac,
            constraint_lower=0.0,
            constraint_upper=0.0,
            tao_type="almm",
            max_iter=30,
            gatol=1e-7,
            grtol=1e-7,
            gttol=1e-7,
            catol=1e-7,
            crtol=1e-7,
        )
        @test all(isfinite, res.x)
        @test isfinite(res.minimum)
        @test res.constraint_norm < 0.1

        # Rank-0-only distributed constraint row, collective on all ranks.
        function con2(x)
            value = MPI.Allreduce(sum(x), +, comm) / global_n - 0.5
            return rank == 0 ? [value] : Float64[]
        end
        function jac2(x)
            rank == 0 || return spzeros(Float64, 0, global_n)
            rows = Int[]
            cols = Int[]
            for r in 0:(NPROCS - 1)
                off = r == 0 ? 0 : sum(counts[1:r])
                for j in 1:counts[r + 1]
                    push!(rows, 1)
                    push!(cols, off + j)
                end
            end
            return sparse(rows, cols, fill(1 / global_n, length(cols)), 1, global_n)
        end
        quad2_fg(x, g) = begin
            g .= 2 .* (x .- 0.5)
            return MPI.Allreduce(sum(abs2, x .- 0.5), +, comm)
        end
        res2 = PETScExt.petsc_tao_minimize(
            quad2_fg,
            zeros(2);
            comm,
            constraints=con2,
            constraint_jacobian=jac2,
            constraint_lower=0.0,
            constraint_upper=0.0,
            tao_type="almm",
            max_iter=20,
        )
        @test all(isfinite, res2.x)
        @test res2.constraint_norm < 0.1
    end
end

@testset "TopOptPETScExt: advanced transient and nonlinear physics" begin
    comm = MPI.COMM_WORLD
    heat = PETScDMDAHeatProblem(
        (4, 2), (1.0, 1.0), 1.0; fixed=(node, comp) -> node[1] == 1 || node[1] == 5, comm
    )
    density = fill(1.0, length(heat.density))
    linear = PETScExt.petsc_dmda_transient_heat(
        heat; final_time=0.3, dt=0.1, initial_temperature=1.0, density, penalty=1.0
    )
    nonlinear_linear = PETScExt.petsc_dmda_transient_heat_nonlinear(
        heat;
        final_time=0.3,
        dt=0.1,
        conductivity=T -> 1.0,
        conductivity_derivative=T -> 0.0,
        initial_temperature=1.0,
        density,
        penalty=1.0,
    )
    @test maximum(abs.(nonlinear_linear.solution .- linear.solution)) < 1e-6
    nonlinear = PETScExt.petsc_dmda_transient_heat_nonlinear(
        heat;
        final_time=0.2,
        dt=0.1,
        conductivity=T -> 1.0 + 0.1 * T,
        initial_temperature=1.0,
        density,
        penalty=1.0,
    )
    @test all(isfinite, nonlinear.solution)
    @test nonlinear.steps == 2
    @test nonlinear.snes_iterations >= 1
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat_nonlinear(
        heat; final_time=0.2, dt=0.1, conductivity=T -> NaN, initial_temperature=1.0
    )

    # Crank-Nicolson adjoint finite-difference check.
    q = ones(length(linear.solution))
    adj_cn = PETScExt.petsc_dmda_transient_heat_adjoint(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:cn,
        initial_temperature=1.0,
        terminal_gradient=q,
        density,
        penalty=1.0,
    )
    eps_fd = 1.0e-6
    dp = copy(density)
    dm = copy(density)
    dp[1] += eps_fd
    dm[1] -= eps_fd
    fp = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:cn,
        initial_temperature=1.0,
        density=dp,
        penalty=1.0,
    )
    fm = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:cn,
        initial_temperature=1.0,
        density=dm,
        penalty=1.0,
    )
    fd_cn =
        (
            MPI.Allreduce(dot(q, fp.solution), +, comm) -
            MPI.Allreduce(dot(q, fm.solution), +, comm)
        ) / (2eps_fd)
    @test MPI.Allreduce(adj_cn.gradient[1], +, comm) ≈ fd_cn atol = 1e-4 rtol = 1e-4
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat_adjoint(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:cn,
        terminal_gradient=q,
        density,
        prescribed_function=(node, comp, t) -> 0.0,
    )

    # Time-dependent Dirichlet adjoint finite-difference check.
    heat_td = PETScDMDAHeatProblem(
        (4, 2), (1.0, 1.0), 1.0; fixed=(node, comp) -> node[1] == 1 || node[1] == 5, comm
    )
    density_td = fill(0.8, length(heat_td.density))
    g(node, comp, t) = node[1] == 1 ? 10.0 * t : 0.0
    gd(node, comp, t) = node[1] == 1 ? 10.0 : 0.0
    fwd_td = PETScExt.petsc_dmda_transient_heat(
        heat_td;
        final_time=0.3,
        dt=0.1,
        initial_temperature=0.0,
        density=density_td,
        penalty=1.0,
        prescribed_function=g,
        prescribed_derivative=gd,
    )
    q_td = ones(length(fwd_td.solution))
    adj_td = PETScExt.petsc_dmda_transient_heat_adjoint(
        heat_td;
        final_time=0.3,
        dt=0.1,
        initial_temperature=0.0,
        terminal_gradient=q_td,
        density=density_td,
        penalty=1.0,
        prescribed_function=g,
        prescribed_derivative=gd,
    )
    dpt = copy(density_td)
    dmt = copy(density_td)
    dpt[1] += eps_fd
    dmt[1] -= eps_fd
    fpt = PETScExt.petsc_dmda_transient_heat(
        heat_td;
        final_time=0.3,
        dt=0.1,
        initial_temperature=0.0,
        density=dpt,
        penalty=1.0,
        prescribed_function=g,
        prescribed_derivative=gd,
    )
    fmt = PETScExt.petsc_dmda_transient_heat(
        heat_td;
        final_time=0.3,
        dt=0.1,
        initial_temperature=0.0,
        density=dmt,
        penalty=1.0,
        prescribed_function=g,
        prescribed_derivative=gd,
    )
    fd_td =
        (
            MPI.Allreduce(dot(q_td, fpt.solution), +, comm) -
            MPI.Allreduce(dot(q_td, fmt.solution), +, comm)
        ) / (2eps_fd)
    @test MPI.Allreduce(adj_td.gradient[1], +, comm) ≈ fd_td atol = 1e-4 rtol = 1e-4

    # Structural transient elasticity.
    structprob = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm, force=-1.0)
    fill!(structprob.density, 1.0)
    struct_result = PETScExt.petsc_dmda_transient_elasticity(
        structprob;
        final_time=0.2,
        dt=0.1,
        density=structprob.density,
        penalty=1.0,
        density_mass=1.0,
        damping_stiffness=0.01,
    )
    @test length(struct_result.displacement) == length(struct_result.velocity)
    @test all(isfinite, struct_result.displacement)
    @test all(isfinite, struct_result.velocity)
    @test maximum(abs, struct_result.displacement) > 0.0
    @test struct_result.steps == 2
    @test struct_result.final_time ≈ 0.2 atol = 1e-12
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_elasticity(
        structprob; final_time=0.2, dt=0.1, ts_type=:rk
    )
    PETSc.destroy!(structprob)
    PETSc.destroy!(heat)
    PETSc.destroy!(heat_td)
end

@testset "TopOptPETScExt: monolithic thermoelastic DMDA and field split" begin
    comm = MPI.COMM_WORLD
    nels = (3, 2)
    sizes = (1.0, 1.0)
    prob_u = PETScDMDAProblem(
        nels,
        sizes,
        1.0,
        0.3;
        comm,
        fixed=(node, comp) -> node[1] == 1,
        loads=[((4, 2), 2, -1.0)],
    )
    fill!(prob_u.density, 1.0)
    fwd_u = PETScExt.petsc_dmda_forward(prob_u; density=prob_u.density, penalty=1.0)
    fixed_T = Dict{Tuple{Tuple{Int,Int},Int},Float64}()
    for y in 1:3
        fixed_T[((1, y), 1)] = 10.0
        fixed_T[((4, y), 1)] = 0.0
    end
    prob_T = PETScDMDAHeatProblem(
        nels, sizes, 1.0; comm, fixed=fixed_T, loads=[((2, 2), 1, 2.0)]
    )
    fill!(prob_T.density, 1.0)
    fwd_T = PETScExt.petsc_dmda_forward(prob_T; density=prob_T.density, penalty=1.0)
    coupled0 = PETScDMDAThermoElasticProblem(
        nels,
        sizes,
        1.0,
        0.3,
        1.0;
        comm,
        alpha=0.0,
        fixed_u=(node, comp) -> node[1] == 1,
        fixed_T=fixed_T,
        loads=[((4, 2), 2, -1.0)],
        heat_loads=[((2, 2), 1, 2.0)],
    )
    fill!(coupled0.density, 1.0)
    res0 = PETScExt.petsc_dmda_thermoelastic_forward(
        coupled0; density=coupled0.density, penalty=1.0
    )
    @test res0.displacement ≈ fwd_u.solution atol = 1e-9
    @test res0.temperature ≈ fwd_T.solution atol = 1e-9

    coupled = PETScDMDAThermoElasticProblem(
        nels,
        sizes,
        1.0,
        0.3,
        1.0;
        comm,
        alpha=0.01,
        fixed_u=(node, comp) -> node[1] == 1,
        fixed_T=fixed_T,
        loads=[((4, 2), 2, -1.0)],
        heat_loads=[((2, 2), 1, 2.0)],
    )
    fill!(coupled.density, 1.0)
    direct = PETScExt.petsc_dmda_thermoelastic_forward(
        coupled; density=coupled.density, penalty=1.0
    )
    split = PETScExt.petsc_dmda_thermoelastic_forward(
        coupled; density=coupled.density, penalty=1.0, field_split=true
    )
    @test maximum(abs.(split.displacement .- direct.displacement)) < 1e-4
    @test maximum(abs.(split.temperature .- direct.temperature)) < 1e-4
    @test all(isfinite, direct.displacement)
    # Monolithic DMPlex thermoelasticity, field split, and adjoint sensitivities.
    dstruct = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0e-3)
    fixed_T_d = Dict(1 => 0.0, 5 => 10.0)
    dthermo = PETScExt.PETScDMPlexThermoElasticProblem(
        dstruct;
        k=1.0,
        alpha=0.01,
        Tref=0.0,
        fixed_T=fixed_T_d,
        heat_loads=Dict(8 => 1.0),
        comm,
    )
    fill!(dthermo.density, 0.5)
    dforward_t = PETScExt.petsc_dmplex_thermoelastic_forward(
        dthermo; density=dthermo.density, penalty=3.0
    )
    dforward_split = PETScExt.petsc_dmplex_thermoelastic_forward(
        dthermo; density=dthermo.density, penalty=3.0, field_split=true
    )
    @test length(dforward_t.solution) ==
        (2 + 1) * length(PETScExt._dmplex_owned_node_ids(dthermo.base))
    @test all(isfinite, dforward_t.displacement)
    @test all(isfinite, dforward_t.temperature)
    @test maximum(abs.(dforward_split.solution .- dforward_t.solution)) < 1e-5
    eps_dt = 1.0e-6
    for objective in (:mechanical, :thermal, :total)
        dsens = PETScExt.petsc_dmplex_thermoelastic_sensitivity(
            dthermo; density=dthermo.density, penalty=3.0, objective
        )
        dplus_t = copy(dthermo.density)
        dminus_t = copy(dthermo.density)
        dplus_t[1] += eps_dt
        dminus_t[1] -= eps_dt
        fd_dt =
            (
                PETScExt.petsc_dmplex_thermoelastic_sensitivity(
                    dthermo; density=dplus_t, penalty=3.0, objective
                ).objective - PETScExt.petsc_dmplex_thermoelastic_sensitivity(
                    dthermo; density=dminus_t, penalty=3.0, objective
                ).objective
            ) / (2eps_dt)
        @test MPI.Allreduce(dsens.gradient[1], +, comm) ≈ fd_dt atol = 1.0e-4 rtol = 1.0e-4
        @test isfinite(dsens.objective)
    end
    dcustom = PETScExt.petsc_dmplex_thermoelastic_sensitivity(
        dthermo;
        density=dthermo.density,
        penalty=3.0,
        objective=:custom,
        objective_vector=ones(length(dforward_t.solution)),
    )
    @test isfinite(dcustom.objective)
    @test all(isfinite, dcustom.gradient)
    @test_throws ArgumentError PETScExt.PETScDMPlexThermoElasticProblem(
        PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 1.0); k=-1.0
    )
    @test_throws ArgumentError PETScExt.PETScDMPlexThermoElasticProblem(
        dstruct; k=1.0, fixed_T=Dict(5 => 10.0), heat_loads=Dict(5 => 1.0), comm
    )
    heat_base = HeatConductionProblem(
        (3, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, cload=Dict(8 => 1.0)
    )
    @test_throws ArgumentError PETScExt.PETScDMPlexThermoElasticProblem(
        heat_base; k=1.0, comm
    )

    PETSc.destroy!(prob_u)
    PETSc.destroy!(prob_T)
    PETSc.destroy!(coupled0)
    PETSc.destroy!(coupled)
    PETSc.destroy!(dthermo)
end

@testset "TopOptPETScExt: DMPlex field transfer and device hooks" begin
    comm = MPI.COMM_WORLD
    src = PETScDMPlexProblem(PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm)
    tgt = PETScDMPlexProblem(PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm)
    nd = 2
    fill!(src.density, 0.4)
    field = collect(1.0:(nd * length(PETScExt._dmplex_owned_node_ids(src))))
    out = PETScExt.petsc_dmplex_transfer_fields(src, tgt; density=src.density, field)
    @test out.density ≈ src.density
    @test length(out.field) == length(PETScExt._dmplex_owned_node_ids(tgt)) * nd
    @test all(isfinite, out.field)

    src_ref = PETScDMPlexProblem(
        PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm
    )
    tgt_ref = PETScDMPlexProblem(
        PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0); comm
    )
    fill!(src_ref.density, 0.6)
    nearest = PETScExt.petsc_dmplex_transfer_density(src_ref, tgt_ref; method=:nearest)
    @test length(nearest) == length(tgt_ref.density)
    @test all(x -> x ≈ 0.6, nearest)
    @test_throws ArgumentError PETScExt.petsc_dmplex_transfer_density(
        src_ref, tgt_ref; method=:bogus
    )

    d = PETScExt.petsc_device_info()
    @test d.type in (:host, :cuda, :hip, :sycl)
    @test d.is_host == (d.type === :host)
    @test d.is_cuda == (d.type === :cuda)
    PETSc.destroy!(src)
    PETSc.destroy!(tgt)
    PETSc.destroy!(src_ref)
    PETSc.destroy!(tgt_ref)
end

@testset "TopOptPETScExt: distributed body forces and boundary tractions" begin
    comm = MPI.COMM_WORLD
    # DMDA structural pressure/traction and penalized body-force sensitivities.
    p_trac = PETScDMDAProblem(
        (3, 2),
        (1.0, 1.0),
        1.0,
        0.3;
        comm,
        fixed=(node, comp) -> node[1] == 1,
        tractions=[(face=:right, value=(0.0, -1.0))],
    )
    fill!(p_trac.density, 1.0)
    r_trac = petsc_dmda_forward(p_trac; penalty=1.0)
    @test isfinite(r_trac.compliance)
    @test r_trac.compliance > 0
    @test_throws ArgumentError PETScDMDAProblem(
        (3, 2),
        (1.0, 1.0),
        1.0,
        0.3;
        fixed=(node, comp) -> node[1] == 1,
        tractions=[(face=:bogus, value=(0.0, -1.0))],
    )
    @test_throws ArgumentError PETScDMDAHeatProblem(
        (3, 2),
        (1.0, 1.0),
        1.0;
        fixed=(node, comp) -> node[1] == 1,
        tractions=[(face=:right, pressure=1.0)],
    )
    p_body = PETScDMDAProblem(
        (3, 2),
        (1.0, 1.0),
        1.0,
        0.3;
        comm,
        fixed=(node, comp) -> node[1] == 1,
        body_force=x -> (0.0, -1.0),
    )
    fill!(p_body.density, 0.5)
    r_body = petsc_dmda_forward(p_body; penalty=3.0)
    eps = 1.0e-6
    dplus = copy(p_body.density)
    dminus = copy(p_body.density)
    dplus[1] += eps
    dminus[1] -= eps
    fd_body =
        (
            petsc_dmda_forward(p_body; density=dplus, penalty=3.0).compliance -
            petsc_dmda_forward(p_body; density=dminus, penalty=3.0).compliance
        ) / (2eps)
    @test MPI.Allreduce(r_body.gradient[1], +, comm) ≈ fd_body atol = 1e-4 rtol = 1e-4

    # Heat body source and boundary heat flux with inhomogeneous Dirichlet data.
    fixed_T = Dict(((1, y), 1) => 10.0 for y in 1:3)
    for y in 1:3
        fixed_T[((5, y), 1)] = 0.0
    end
    heat = PETScDMDAHeatProblem(
        (4, 2),
        (1.0, 1.0),
        1.0;
        comm,
        fixed=fixed_T,
        body_force=1.0,
        tractions=[(face=:top, value=0.5)],
    )
    fill!(heat.density, 0.8)
    r_heat = petsc_dmda_forward(heat; penalty=1.0)
    @test isfinite(r_heat.compliance)
    @test all(isfinite, r_heat.gradient)
    dplush = copy(heat.density)
    dminush = copy(heat.density)
    dplush[1] += eps
    dminush[1] -= eps
    fd_heat =
        (
            petsc_dmda_forward(heat; density=dplush, penalty=1.0).compliance -
            petsc_dmda_forward(heat; density=dminush, penalty=1.0).compliance
        ) / (2eps)
    @test MPI.Allreduce(r_heat.gradient[1], +, comm) ≈ fd_heat atol = 1e-4 rtol = 1e-4

    # DMPlex explicit traction and body force parity with DMDA.
    base = PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 0.0)
    dp_trac = PETScDMPlexProblem(base; comm, tractions=[(face="right", value=(0.0, -1.0))])
    fill!(dp_trac.density, 1.0)
    rd_trac = petsc_dmplex_forward(dp_trac; penalty=1.0)
    @test rd_trac.compliance ≈ r_trac.compliance atol = 1e-8 rtol = 1e-8
    dp_body = PETScDMPlexProblem(base; comm, body_force=x -> (0.0, -1.0))
    fill!(dp_body.density, 0.5)
    rd_body = petsc_dmplex_forward(dp_body; penalty=3.0)
    @test rd_body.compliance ≈ r_body.compliance atol = 1e-8 rtol = 1e-8
    @test_throws ArgumentError PETScDMPlexProblem(
        base; comm, tractions=[(face="missing", value=(0.0, -1.0))]
    )
    PETSc.destroy!(p_trac)
    PETSc.destroy!(p_body)
    PETSc.destroy!(heat)
    PETSc.destroy!(dp_trac)
    PETSc.destroy!(dp_body)
end

@testset "TopOptPETScExt: options, presets, transfer and stress recovery" begin
    comm = MPI.COMM_WORLD
    p = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm)
    fill!(p.density, 0.4)
    opts = PETScExt.petsc_solver_preset(:cg_mg)
    @test opts.ksp_type == "cg"
    @test opts.pc_type == "mg"
    @test_throws ArgumentError PETScExt.petsc_solver_preset(:missing)
    r = petsc_dmda_forward(p; density=p.density, penalty=1.0, ksp_opts=opts)
    @test isfinite(r.compliance)

    PETScExt.petsc_set_option!("topopt_test_option", "7")
    @test get(PETSc.global_options(PETSC_LIB), "topopt_test_option", "missing") == "7"
    PETScExt.petsc_clear_option!("topopt_test_option")
    @test get(PETSc.global_options(PETSC_LIB), "topopt_test_option", "missing") == "missing"
    opts_file = MPI.bcast(MPI.Comm_rank(comm) == 0 ? tempname() : "", 0, comm)
    if MPI.Comm_rank(comm) == 0
        write(opts_file, "-topopt_file_option 11\n")
    end
    MPI.Barrier(comm)
    @test PETScExt.petsc_load_options_file(opts_file; comm) == abspath(opts_file)
    @test get(PETSc.global_options(PETSC_LIB), "topopt_file_option", "missing") == "11"
    PETScExt.petsc_clear_option!("topopt_file_option")
    @test_throws ArgumentError PETScExt.petsc_load_options_file(
        opts_file * ".missing"; comm
    )
    @test PETScExt.petsc_options_prefix!(p, "topopt_") !== nothing
    @test PETSc.options_prefix(p.dm) == "topopt_"
    @test_throws ArgumentError PETScExt.petsc_apply_options!(p)

    q = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm)
    fill!(q.density, 0.4)
    transferred = PETScExt.petsc_dmda_transfer_fields(
        p, q; density=p.density, field=r.solution
    )
    @test transferred.density ≈ p.density
    @test transferred.field ≈ r.solution
    q_ref = PETScDMDAProblem((6, 4), (0.5, 0.5), 1.0, 0.3; comm)
    refined_density = PETScExt.petsc_dmda_transfer_density(p, q_ref; method=:nearest)
    @test length(refined_density) == length(q_ref.density)
    @test all(x -> x ≈ 0.4, refined_density)
    @test_throws ArgumentError PETScExt.petsc_dmda_transfer_density(p, q_ref; method=:bogus)

    stress_dmda = PETScExt.petsc_dmda_stress(p; penalty=1.0)
    @test length(stress_dmda.stress) == length(p.density)
    @test all(isfinite, stress_dmda.von_mises)
    @test length(stress_dmda.centroids) == length(p.density)
    dprob = PETScDMPlexProblem(PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm)
    fill!(dprob.density, 0.4)
    stress_dmplex = PETScExt.petsc_dmplex_stress(dprob; penalty=1.0)
    @test length(stress_dmplex.stress) == length(dprob.density)
    @test all(isfinite, stress_dmplex.von_mises)
    max_dmda = MPI.Allreduce(maximum(stress_dmda.von_mises), max, comm)
    max_dmplex = MPI.Allreduce(maximum(stress_dmplex.von_mises), max, comm)
    @test max_dmda ≈ max_dmplex atol = 1e-8 rtol = 1e-8
    PETSc.destroy!(p)
    PETSc.destroy!(q)
    PETSc.destroy!(q_ref)
    PETSc.destroy!(dprob)
end

@testset "TopOptPETScExt: nonlinear elasticity and native TSAdjoint" begin
    comm = MPI.COMM_WORLD
    nl_prob = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm, force=1.0e-5)
    fill!(nl_prob.density, 0.5)
    nl = PETScExt.petsc_dmda_nonlinear_elasticity(
        nl_prob;
        density=nl_prob.density,
        penalty=3.0,
        snes_rtol=1e-10,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10),
    )
    linear = petsc_dmda_forward(nl_prob; density=nl_prob.density, penalty=3.0)
    @test nl.compliance ≈ linear.compliance rtol = 1e-5
    @test nl.iterations >= 1
    @test all(isfinite, nl.solution)
    eps = 1.0e-6
    dplus = copy(nl_prob.density)
    dminus = copy(nl_prob.density)
    dplus[1] += eps
    dminus[1] -= eps
    nl_big_prob = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm, force=1.0e-3)
    fill!(nl_big_prob.density, 0.5)
    nl_big = PETScExt.petsc_dmda_nonlinear_elasticity(
        nl_big_prob; density=nl_big_prob.density, penalty=3.0
    )
    dplus_big = copy(nl_big_prob.density)
    dminus_big = copy(nl_big_prob.density)
    dplus_big[1] += eps
    dminus_big[1] -= eps
    fd_nl =
        (
            PETScExt.petsc_dmda_nonlinear_elasticity(
                nl_big_prob; density=dplus_big, penalty=3.0
            ).compliance - PETScExt.petsc_dmda_nonlinear_elasticity(
                nl_big_prob; density=dminus_big, penalty=3.0
            ).compliance
        ) / (2eps)
    @test MPI.Allreduce(nl_big.gradient[1], +, comm) ≈ fd_nl atol = 1e-4 rtol = 1e-4
    heat_bad = PETScDMDAHeatProblem((2, 2), (1.0, 1.0), 1.0; comm)
    @test_throws ArgumentError PETScExt.petsc_dmda_nonlinear_elasticity(heat_bad)

    # DMPlex finite-strain elasticity, adjoint gradient and Nonconvex adapter.
    dnl_prob = PETScDMPlexProblem(
        PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 1.0e-4); comm
    )
    fill!(dnl_prob.density, 0.5)
    dnl = PETScExt.petsc_dmplex_nonlinear_elasticity(
        dnl_prob;
        density=dnl_prob.density,
        penalty=3.0,
        snes_rtol=1e-10,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-10),
    )
    dlinear = petsc_dmplex_forward(dnl_prob; penalty=3.0)
    @test dnl.compliance ≈ dlinear.compliance rtol = 1e-4
    @test dnl.iterations >= 1
    @test all(isfinite, dnl.solution)
    @test length(dnl.solution) ==
        length(PETScExt._dmplex_owned_node_ids(dnl_prob)) *
          size(dnl_prob.elementinfo.metadata.node_dofs, 1)
    dnl_big_prob = PETScDMPlexProblem(
        PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm
    )
    fill!(dnl_big_prob.density, 0.5)
    dnl_big = PETScExt.petsc_dmplex_nonlinear_elasticity(
        dnl_big_prob; density=dnl_big_prob.density, penalty=3.0
    )
    dplus_d = copy(dnl_big_prob.density)
    dminus_d = copy(dnl_big_prob.density)
    dplus_d[1] += eps
    dminus_d[1] -= eps
    fd_dnl =
        (
            PETScExt.petsc_dmplex_nonlinear_elasticity(
                dnl_big_prob; density=dplus_d, penalty=3.0
            ).compliance - PETScExt.petsc_dmplex_nonlinear_elasticity(
                dnl_big_prob; density=dminus_d, penalty=3.0
            ).compliance
        ) / (2eps)
    @test MPI.Allreduce(dnl_big.gradient[1], +, comm) ≈ fd_dnl atol = 1e-4 rtol = 1e-4
    dnl_fun = PETScExt.PETScNonlinearComplianceFun(dnl_big_prob; penalty=3.0)
    dxdens = PseudoDensities(copy(dnl_big_prob.density))
    dnl_value, dnl_pullback = TopOpt.ChainRulesCore.rrule(dnl_fun, dxdens)
    @test dnl_value ≈ dnl_fun.last_compliance
    @test dnl_pullback(1.0)[2].x ≈ dnl_fun.grad
    @test dnl_fun.last_iterations >= 1
    heat_dplex_bad = PETScDMPlexProblem(
        HeatConductionProblem(
            (3, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, cload=Dict(8 => 1.0)
        );
        comm,
    )
    @test_throws ArgumentError PETScExt.petsc_dmplex_nonlinear_elasticity(heat_dplex_bad)
    PETSc.destroy!(heat_dplex_bad)
    PETSc.destroy!(dnl_prob)
    PETSc.destroy!(dnl_big_prob)
    PETSc.destroy!(nl_prob)
    PETSc.destroy!(nl_big_prob)
    PETSc.destroy!(heat_bad)

    heat = PETScDMDAHeatProblem(
        (4, 2), (1.0, 1.0), 1.0; comm, fixed=(node, comp) -> node[1] == 1 || node[1] == 5
    )
    fill!(heat.density, 1.0)
    q = ones(length(PETScExt._dmda_owned_nodes(heat)))
    for ts_type in (:beuler, :cn)
        manual = PETScExt.petsc_dmda_transient_heat_adjoint(
            heat;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=1.0,
            terminal_gradient=q,
            penalty=1.0,
        )
        native = PETScExt.petsc_dmda_transient_heat_adjoint_ts(
            heat;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=1.0,
            terminal_gradient=q,
            penalty=1.0,
        )
        @test native.objective ≈ manual.objective atol = 1e-8 rtol = 1e-8
        @test maximum(abs.(native.gradient .- manual.gradient)) < 1e-5
        @test native.steps == manual.steps
    end
    g_td(node, comp, t) = node[1] == 1 ? 10.0 * t : 0.0
    gd_td(node, comp, t) = node[1] == 1 ? 10.0 : 0.0
    td_native = PETScExt.petsc_dmda_transient_heat_adjoint_ts(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:beuler,
        initial_temperature=0.0,
        terminal_gradient=q,
        penalty=1.0,
        prescribed_function=g_td,
        prescribed_derivative=gd_td,
    )
    td_manual = PETScExt.petsc_dmda_transient_heat_adjoint(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:beuler,
        initial_temperature=0.0,
        terminal_gradient=q,
        penalty=1.0,
        prescribed_function=g_td,
        prescribed_derivative=gd_td,
    )
    @test td_native.objective ≈ td_manual.objective atol = 1e-8 rtol = 1e-8
    @test maximum(abs.(td_native.gradient .- td_manual.gradient)) < 1e-5
    td_cn = PETScExt.petsc_dmda_transient_heat_adjoint_ts(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:cn,
        initial_temperature=0.0,
        terminal_gradient=q,
        penalty=1.0,
        prescribed_function=g_td,
        prescribed_derivative=gd_td,
    )
    dptd = copy(heat.density)
    dptd[1] += 1.0e-6
    dntd = copy(heat.density)
    dntd[1] -= 1.0e-6
    fptd = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:cn,
        initial_temperature=0.0,
        density=dptd,
        penalty=1.0,
        prescribed_function=g_td,
        prescribed_derivative=gd_td,
    )
    fmtd = PETScExt.petsc_dmda_transient_heat(
        heat;
        final_time=0.3,
        dt=0.1,
        ts_type=:cn,
        initial_temperature=0.0,
        density=dntd,
        penalty=1.0,
        prescribed_function=g_td,
        prescribed_derivative=gd_td,
    )
    fd_td_cn =
        (
            MPI.Allreduce(dot(q, fptd.solution), +, comm) -
            MPI.Allreduce(dot(q, fmtd.solution), +, comm)
        ) / 2.0e-6
    @test MPI.Allreduce(td_cn.gradient[1], +, comm) ≈ fd_td_cn atol = 1e-4 rtol = 1e-4
    @test_throws ArgumentError PETScExt.petsc_dmda_transient_heat_adjoint_ts(
        heat; final_time=0.3, dt=0.1, terminal_gradient=q, prescribed_derivative=gd_td
    )
    PETSc.destroy!(heat)
end

@testset "TopOptPETScExt: multi-material, volume callbacks and adaptation" begin
    comm = MPI.COMM_WORLD
    p = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm)
    fill!(p.density, 0.5)
    cb = PETScExt.petsc_tao_volume_constraints(
        p; volume_fraction=0.5, constraints=[(cell -> cell[1] == 1, 0.5)]
    )
    vals = cb.constraints(copy(p.density))
    jac = cb.constraint_jacobian(copy(p.density))
    rank = MPI.Comm_rank(comm)
    global_design_len = MPI.Allreduce(length(p.density), +, comm)
    if rank == 0
        @test length(vals) == 2
        @test size(jac) == (2, global_design_len)
        @test all(isfinite, jac.nzval)
    else
        @test isempty(vals)
        @test size(jac, 1) == 0
    end
    mm = PETScExt.petsc_tao_dmda_multimaterial_optimize!(
        p;
        Es=[1.0e-3, 1.0, 2.0],
        densities=[0.0, 0.6, 1.0],
        volume_fraction=0.4,
        max_iter=2,
        penalty=3.0,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
    )
    @test size(mm.material_fractions, 1) == length(p.density)
    @test size(mm.material_fractions, 2) == 3
    @test all(x -> abs(x - 1) < 1e-12, sum(mm.material_fractions; dims=2))
    @test all(isfinite, mm.design)
    @test isfinite(mm.compliance)
    @test_throws ArgumentError PETScExt.petsc_tao_dmda_multimaterial_optimize!(
        p; Es=[1.0], max_iter=1
    )

    src = PETScDMPlexProblem(PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm)
    fill!(src.density, 0.4)
    src_forward = petsc_dmplex_forward(src; penalty=1.0)
    adapted = PETScExt.petsc_dm_refine(src)
    @test adapted !== nothing
    transfer = PETScExt.petsc_dmplex_adapt_transfer(
        src, adapted; density=src.density, field=src_forward.solution
    )
    @test length(transfer.density) > 0
    @test all(x -> x ≈ 0.4, transfer.density)
    @test !isempty(transfer.field)
    @test all(isfinite, transfer.field)
    @test_throws ArgumentError PETScExt.petsc_dmplex_adapt_transfer(
        src, adapted; method=:bogus
    )
    PETSc.destroy!(adapted)

    rebuilt = PETScExt.petsc_dmplex_rebuild_problem(
        PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0);
        comm,
        transfer_from=src,
        density=src.density,
        field=src_forward.solution,
    )
    @test rebuilt.density ≈ src.density
    @test !isempty(rebuilt.field)
    PETSc.destroy!(rebuilt.problem)
    PETSc.destroy!(p)
    PETSc.destroy!(src)
end

@testset "TopOptPETScExt: stress constraints, thermoelastic and transient DMPlex adjoints" begin
    comm = MPI.COMM_WORLD
    p = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm)
    fill!(p.density, 0.5)
    eps = 1.0e-6
    for (aggregation, kwargs) in
        ((:pnorm, (; p=6.0, normalize=false)), (:ks, (; gamma=10.0)))
        sc = PETScExt.petsc_dmda_stress_constraint(p; penalty=3.0, aggregation, kwargs...)
        dplus = copy(p.density)
        dminus = copy(p.density)
        dplus[1] += eps
        dminus[1] -= eps
        fd =
            (
                PETScExt.petsc_dmda_stress_constraint(
                    p; density=dplus, penalty=3.0, aggregation, kwargs...
                ).measure - PETScExt.petsc_dmda_stress_constraint(
                    p; density=dminus, penalty=3.0, aggregation, kwargs...
                ).measure
            ) / (2eps)
        @test MPI.Allreduce(sc.gradient[1], +, comm) ≈ fd atol = 1e-4 rtol = 1e-4
        @test length(sc.stress) == length(p.density)
        @test all(isfinite, sc.von_mises)
    end
    @test_throws ArgumentError PETScExt.petsc_dmda_stress_constraint(p; aggregation=:bogus)

    fixed_T = Dict{Tuple{Tuple{Int,Int},Int},Float64}()
    for y in 1:3
        fixed_T[((1, y), 1)] = 10.0
        fixed_T[((4, y), 1)] = 0.0
    end
    thermo = PETScDMDAThermoElasticProblem(
        (3, 2),
        (1.0, 1.0),
        1.0,
        0.3,
        1.0;
        comm,
        alpha=0.01,
        fixed_u=(node, comp) -> node[1] == 1,
        fixed_T,
        loads=[((4, 2), 2, -1.0)],
        heat_loads=[((2, 2), 1, 2.0)],
    )
    fill!(thermo.density, 0.5)
    for objective in (:mechanical, :thermal, :total)
        tsens = PETScExt.petsc_dmda_thermoelastic_sensitivity(
            thermo; penalty=3.0, objective
        )
        dplus = copy(thermo.density)
        dminus = copy(thermo.density)
        dplus[1] += eps
        dminus[1] -= eps
        fd =
            (
                PETScExt.petsc_dmda_thermoelastic_sensitivity(
                    thermo; density=dplus, penalty=3.0, objective
                ).objective - PETScExt.petsc_dmda_thermoelastic_sensitivity(
                    thermo; density=dminus, penalty=3.0, objective
                ).objective
            ) / (2eps)
        @test MPI.Allreduce(tsens.gradient[1], +, comm) ≈ fd atol = 1e-4 rtol = 1e-4
    end

    tforward = PETScExt.petsc_dmda_transient_thermoelasticity(
        thermo;
        final_time=0.2,
        dt=0.1,
        density=thermo.density,
        penalty=3.0,
        density_mass=1.0,
        heat_capacity=1.0,
        damping_stiffness=0.01,
    )
    q = ones(length(tforward.state))
    tadj = PETScExt.petsc_dmda_transient_thermoelasticity_adjoint(
        thermo;
        final_time=0.2,
        dt=0.1,
        terminal_gradient=q,
        density=thermo.density,
        penalty=3.0,
        density_mass=1.0,
        heat_capacity=1.0,
        damping_stiffness=0.01,
    )
    dplus = copy(thermo.density)
    dminus = copy(thermo.density)
    dplus[1] += eps
    dminus[1] -= eps
    fp = PETScExt.petsc_dmda_transient_thermoelasticity(
        thermo;
        final_time=0.2,
        dt=0.1,
        density=dplus,
        penalty=3.0,
        density_mass=1.0,
        heat_capacity=1.0,
        damping_stiffness=0.01,
    )
    fm = PETScExt.petsc_dmda_transient_thermoelasticity(
        thermo;
        final_time=0.2,
        dt=0.1,
        density=dminus,
        penalty=3.0,
        density_mass=1.0,
        heat_capacity=1.0,
        damping_stiffness=0.01,
    )
    fd_thermo_tr =
        (
            MPI.Allreduce(dot(q, fp.state), +, comm) -
            MPI.Allreduce(dot(q, fm.state), +, comm)
        ) / (2eps)
    @test MPI.Allreduce(tadj.gradient[1], +, comm) ≈ fd_thermo_tr atol = 1e-4 rtol = 1e-4

    hp = HeatConductionProblem(
        (4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, cload=Dict(8 => 1.0)
    )
    dp = PETScDMPlexProblem(hp; comm)
    fill!(dp.density, 1.0)
    qdp = ones(length(PETScExt._dmplex_owned_node_ids(dp)))
    for ts_type in (:beuler, :cn)
        dfer = PETScExt.petsc_dmplex_transient_heat(
            dp; final_time=0.3, dt=0.1, ts_type, initial_temperature=0.0, penalty=1.0
        )
        @test all(isfinite, dfer.solution)
        @test dfer.steps == 3
        adjacent = PETScExt.petsc_dmplex_transient_heat_adjoint_ts(
            dp;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=0.0,
            terminal_gradient=qdp,
            penalty=1.0,
        )
        dplus = copy(dp.density)
        dminus = copy(dp.density)
        dplus[1] += eps
        dminus[1] -= eps
        fp = PETScExt.petsc_dmplex_transient_heat(
            dp;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=0.0,
            density=dplus,
            penalty=1.0,
        )
        fm = PETScExt.petsc_dmplex_transient_heat(
            dp;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=0.0,
            density=dminus,
            penalty=1.0,
        )
        fd =
            (
                MPI.Allreduce(dot(qdp, fp.solution), +, comm) -
                MPI.Allreduce(dot(qdp, fm.solution), +, comm)
            ) / (2eps)
        @test MPI.Allreduce(adjacent.gradient[1], +, comm) ≈ fd atol = 1e-4 rtol = 1e-4
    end

    # Time-dependent Dirichlet values, events, and adaptive stepping on DMPlex.
    g_dp(node, comp, t) = node == 5 ? 1.0 * t : 0.0
    gd_dp(node, comp, t) = node == 5 ? 1.0 : 0.0
    for ts_type in (:beuler, :cn)
        tdep = PETScExt.petsc_dmplex_transient_heat(
            dp;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=0.0,
            penalty=1.0,
            prescribed_function=g_dp,
            prescribed_derivative=gd_dp,
        )
        tadj = PETScExt.petsc_dmplex_transient_heat_adjoint_ts(
            dp;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=0.0,
            penalty=1.0,
            terminal_gradient=ones(length(tdep.solution)),
            prescribed_function=g_dp,
            prescribed_derivative=gd_dp,
        )
        dplus = copy(dp.density)
        dminus = copy(dp.density)
        dplus[1] += eps
        dminus[1] -= eps
        fp = PETScExt.petsc_dmplex_transient_heat(
            dp;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=0.0,
            penalty=1.0,
            density=dplus,
            prescribed_function=g_dp,
            prescribed_derivative=gd_dp,
        )
        fm = PETScExt.petsc_dmplex_transient_heat(
            dp;
            final_time=0.3,
            dt=0.1,
            ts_type,
            initial_temperature=0.0,
            penalty=1.0,
            density=dminus,
            prescribed_function=g_dp,
            prescribed_derivative=gd_dp,
        )
        q_td = ones(length(tdep.solution))
        fd_td =
            (
                MPI.Allreduce(dot(q_td, fp.solution), +, comm) -
                MPI.Allreduce(dot(q_td, fm.solution), +, comm)
            ) / (2eps)
        @test MPI.Allreduce(tadj.gradient[1], +, comm) ≈ fd_td atol = 1e-4 rtol = 1e-4
    end
    @test_throws ArgumentError PETScExt.petsc_dmplex_transient_heat(
        dp; final_time=0.3, dt=0.1, prescribed_derivative=gd_dp
    )
    event_dp = PETScDMPlexProblem(
        HeatConductionProblem((4, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0); comm
    )
    fill!(event_dp.density, 1.0)
    ev_dp = PETScExt.petsc_dmplex_transient_heat(
        event_dp;
        final_time=1.0,
        dt=0.1,
        initial_temperature=1.0,
        penalty=1.0,
        event_function=(t, u) -> maximum(u) - 0.7,
        event_direction=-1,
        event_terminate=true,
    )
    @test ev_dp.final_time < 1.0
    @test maximum(ev_dp.solution) < 0.72
    adapt_dp = PETScExt.petsc_dmplex_transient_heat(
        dp;
        final_time=0.3,
        dt=0.1,
        adapt_type=:basic,
        rtol=1.0e-3,
        atol=1.0e-3,
        max_steps=200,
        initial_temperature=1.0,
        penalty=1.0,
    )
    @test adapt_dp.final_time ≈ 0.3 atol = 1.0e-10
    @test adapt_dp.steps >= 1
    @test adapt_dp.rejected_steps >= 0
    PETSc.destroy!(event_dp)
    PETSc.destroy!(p)
    PETSc.destroy!(thermo)
    PETSc.destroy!(dp)
end

@testset "TopOptPETScExt: Hessians, nonlinear adapter, multi-material filters and utilities" begin
    comm = MPI.COMM_WORLD
    # Distributed matrix-free TAO Hessian-vector product.
    quad_fg(x, g) = begin
        g .= 2 .* (x .- 1.0)
        return MPI.Allreduce(sum(abs2, x .- 1.0), +, comm)
    end
    hv!(y, v, x) = (y .= 2 .* v)
    hv_result = PETScExt.petsc_tao_minimize(
        quad_fg,
        zeros(2);
        comm,
        (hessian_vector!)=hv!,
        tao_type="ntr",
        max_iter=20,
        gatol=1e-8,
        grtol=1e-8,
        gttol=1e-8,
    )
    @test all(x -> abs(x - 1.0) < 1e-4, hv_result.x)

    p = PETScDMDAProblem((3, 2), (1.0, 1.0), 1.0, 0.3; comm, force=1.0e-3)
    fill!(p.density, 0.5)
    f = PETScExt.PETScNonlinearComplianceFun(p; penalty=3.0)
    xdens = PseudoDensities(copy(p.density))
    y, pb = TopOpt.ChainRulesCore.rrule(f, xdens)
    @test y ≈ f.last_compliance
    @test pb(1.0)[2].x ≈ f.grad
    @test f.last_iterations >= 1

    # Multi-material filter and projection.
    mm = PETScExt.petsc_tao_dmda_multimaterial_optimize!(
        p;
        Es=[1.0e-3, 1.0, 2.0],
        densities=[0.0, 0.6, 1.0],
        volume_fraction=0.4,
        max_iter=1,
        penalty=3.0,
        filter_rmin=1.5,
        projection_beta=4.0,
        projection_eta=0.5,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1e-8),
    )
    @test size(mm.material_fractions) == (length(p.density), 3)
    @test all(x -> abs(x - 1) < 1e-12, sum(mm.material_fractions; dims=2))
    @test mm.projection_beta == 4.0
    @test mm.filter_rmin == 1.5

    # FE interpolation parity, adaptive marking, and DMLabel faceset mapping.
    dprob = PETScDMPlexProblem(PointLoadCantilever((3, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm)
    fill!(dprob.density, 0.5)
    dmm = PETScExt.petsc_tao_dmplex_multimaterial_optimize!(
        dprob;
        Es=[1.0e-3, 1.0, 2.0],
        densities=[0.0, 0.6, 1.0],
        volume_fraction=0.4,
        max_iter=1,
        penalty=3.0,
        filter_rmin=1.5,
        projection_beta=4.0,
        projection_eta=0.5,
        ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    )
    @test size(dmm.material_fractions) == (length(dprob.density), 3)
    @test all(x -> abs(x - 1) < 1e-12, sum(dmm.material_fractions; dims=2))
    @test dmm.volume_fraction > 0
    @test dmm.projection_beta == 4.0
    @test dmm.filter_rmin == 1.5
    dforward = petsc_dmplex_forward(dprob; penalty=1.0)
    pts = [(1.0, 0.5), (0.5, 0.5)]
    dmplex_vals = PETScExt.petsc_dmplex_interpolate_field(dprob, dforward.solution, pts)
    @test size(dmplex_vals) == (2, 2)
    @test all(isfinite, dmplex_vals)

    indicator = [Float64(k) for k in 1:length(dprob.density)]
    marked = PETScExt.petsc_dmplex_mark_indicator(
        dprob, indicator; fraction=0.5, label_name="adapt"
    )
    refine_tag = Int(PETSc.LibPETSc.DM_ADAPT_REFINE)
    @test !isempty(PETScExt.petsc_dm_label_stratum(dprob, "adapt", refine_tag))
    @test isfinite(marked.threshold)

    fstart, fend = PETSc.LibPETSc.DMPlexGetDepthStratum(PETSC_LIB, dprob.dm, 1)
    for pt in fstart:(fend - 1)
        PETScExt.petsc_dm_set_label!(dprob, "test_facets", pt, 7)
    end
    fs = PETScExt.petsc_dmplex_label_faceset(dprob, "test_facets", 7; name="test_faceset")
    @test !isempty(fs)
    @test !isempty(PETScExt.petsc_dmplex_faceset_nodes(dprob, "test_faceset"))

    # Capability queries, reproducible random fields, and prefixes.
    caps = PETScExt.petsc_build_capabilities()
    @test caps isa NamedTuple
    @test caps.device in (:host, :cuda, :hip, :sycl)
    r1 = PETScExt.petsc_random_field(p; seed=11, low=0.1, high=0.9)
    r2 = PETScExt.petsc_random_field(p; seed=11, low=0.1, high=0.9)
    @test r1 == r2
    @test all(x -> 0.1 <= x <= 0.9, r1)
    pref = petsc_dmda_forward(
        p; density=p.density, penalty=1.0, petsc_prefix="test_prefix_"
    )
    @test isfinite(pref.compliance)
    @test PETScExt.petsc_solver_preset(:cg_hypre).pc_type == "hypre"
    @test PETScExt.petsc_solver_preset(
        :cg_mg; extra_options=(mg_levels_ksp_type="richardson",)
    ).mg_levels_ksp_type == "richardson"

    PETSc.destroy!(p)
    PETSc.destroy!(dprob)
end

@testset "TopOptPETScExt: DMPlex transient structural elasticity and adjoint" begin
    comm = MPI.COMM_WORLD
    sprob = PETScDMPlexProblem(PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0); comm)
    fill!(sprob.density, 1.0)
    forward = PETScExt.petsc_dmplex_transient_elasticity(
        sprob; final_time=0.2, dt=0.1, penalty=1.0, density_mass=1.0, damping_stiffness=0.01
    )
    @test forward.steps == 2
    @test forward.final_time ≈ 0.2 atol = 1e-12
    @test all(isfinite, forward.state)
    @test all(isfinite, forward.displacement)
    @test all(isfinite, forward.velocity)
    @test length(forward.state) == length(forward.displacement) + length(forward.velocity)
    @test maximum(abs, forward.displacement) > 0
    cn = PETScExt.petsc_dmplex_transient_elasticity(
        sprob; final_time=0.2, dt=0.1, penalty=1.0, ts_type=:cn
    )
    @test cn.steps == 2
    @test all(isfinite, cn.displacement)
    q = collect(1.0:length(forward.state))
    adj = PETScExt.petsc_dmplex_transient_elasticity_adjoint_ts(
        sprob;
        final_time=0.2,
        dt=0.1,
        penalty=1.0,
        density_mass=1.0,
        damping_stiffness=0.01,
        terminal_gradient=q,
    )
    eps_fd = 1.0e-6
    dplus = copy(sprob.density)
    dminus = copy(sprob.density)
    dplus[1] += eps_fd
    dminus[1] -= eps_fd
    fp = PETScExt.petsc_dmplex_transient_elasticity(
        sprob;
        final_time=0.2,
        dt=0.1,
        penalty=1.0,
        density_mass=1.0,
        damping_stiffness=0.01,
        density=dplus,
    )
    fm = PETScExt.petsc_dmplex_transient_elasticity(
        sprob;
        final_time=0.2,
        dt=0.1,
        penalty=1.0,
        density_mass=1.0,
        damping_stiffness=0.01,
        density=dminus,
    )
    fd =
        (
            MPI.Allreduce(dot(q, fp.state), +, comm) -
            MPI.Allreduce(dot(q, fm.state), +, comm)
        ) / (2eps_fd)
    @test MPI.Allreduce(adj.gradient[1], +, comm) ≈ fd atol = 1.0e-4 rtol = 1.0e-4
    @test adj.objective ≈ MPI.Allreduce(dot(q, forward.state), +, comm) atol = 1.0e-8
    @test all(isfinite, adj.initial_gradient)
    @test_throws ArgumentError PETScExt.petsc_dmplex_transient_elasticity(
        sprob; final_time=0.2, dt=0.1, ts_type=:rk
    )
    heat = PETScDMPlexProblem(
        HeatConductionProblem(
            (3, 2), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, cload=Dict(8 => 1.0)
        );
        comm,
    )
    @test_throws ArgumentError PETScExt.petsc_dmplex_transient_elasticity(
        heat; final_time=0.2, dt=0.1
    )
    PETSc.destroy!(heat)
    PETSc.destroy!(sprob)
end

@testset "TopOptPETScExt: distributed explicit SNES Jacobian and TAO Hessian" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nlocal = 3
    counts = vec(MPI.Allgather(Int[nlocal], comm))
    offset = rank == 0 ? 0 : sum(view(counts, 1:rank))
    global_n = sum(counts)
    function residual!(F, x)
        F .= 2 .* x .+ x .^ 3
        return nothing
    end
    function jacobian(x)
        rows = collect(1:nlocal)
        cols = offset .+ rows
        return sparse(rows, cols, 2 .+ 3 .* x .^ 2, nlocal, global_n)
    end
    snes = PETScExt.petsc_snes_solve(
        residual!,
        ones(nlocal);
        jacobian=jacobian,
        comm,
        snes_rtol=1.0e-12,
        snes_atol=1.0e-12,
        ksp_type="cg",
        pc_type="jacobi",
    )
    @test all(x -> abs(x) < 1.0e-8, snes.x)
    @test_throws DimensionMismatch PETScExt.petsc_snes_solve(
        residual!, ones(nlocal); jacobian=x -> spzeros(Float64, nlocal, global_n + 1), comm
    )
    quad(x, g) = begin
        g .= 2 .* (x .- 1.0)
        return MPI.Allreduce(sum(abs2, x .- 1.0), +, comm)
    end
    function hessian(x)
        rows = collect(1:nlocal)
        cols = offset .+ rows
        return sparse(rows, cols, fill(2.0, nlocal), nlocal, global_n)
    end
    tao = PETScExt.petsc_tao_minimize(
        quad,
        zeros(nlocal);
        comm,
        hessian,
        tao_type="ntr",
        max_iter=20,
        gatol=1.0e-8,
        grtol=1.0e-8,
        gttol=1.0e-8,
    )
    @test all(x -> abs(x - 1.0) < 1.0e-4, tao.x)
    @test_throws DimensionMismatch PETScExt.petsc_tao_minimize(
        quad,
        zeros(nlocal);
        comm,
        hessian=x -> spzeros(Float64, nlocal, global_n + 1),
        tao_type="ntr",
    )
end

@testset "TopOptPETScExt: generic TS solver callbacks" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nlocal = 2
    counts = vec(MPI.Allgather(Int[nlocal], comm))
    offset = rank == 0 ? 0 : sum(view(counts, 1:rank))
    global_n = sum(counts)
    residual!(F, x, xdot, t) = (F.=xdot .+ x .^ 2; nothing)
    function jacobian(x, xdot, t, shift)
        rows = collect(1:nlocal)
        cols = offset .+ rows
        return sparse(rows, cols, shift .+ 2 .* x, nlocal, global_n)
    end
    mv!(y, v, x, xdot, t, shift) = (y .= (shift .+ 2 .* x) .* v)
    diag!(x, xdot, t, shift, d) = (d .= shift .+ 2 .* x)
    explicit = PETScExt.petsc_ts_solve(
        residual!,
        ones(nlocal);
        final_time=0.5,
        dt=0.05,
        comm,
        jacobian=jacobian,
        ksp_type="cg",
        pc_type="jacobi",
    )
    matfree = PETScExt.petsc_ts_solve(
        residual!,
        ones(nlocal);
        final_time=0.5,
        dt=0.05,
        comm,
        (matvec!)=mv!,
        diagonal=diag!,
        ksp_type="gmres",
        pc_type="jacobi",
    )
    fd = PETScExt.petsc_ts_solve(
        residual!,
        ones(nlocal);
        final_time=0.5,
        dt=0.05,
        comm,
        ksp_type="gmres",
        pc_type="none",
    )
    exact = 1.0 / 1.5
    for r in (explicit, matfree, fd)
        @test r.steps == 10
        @test r.final_time ≈ 0.5 atol = 1e-12
        @test all(x -> abs(x - exact) < 0.01, r.solution)
        @test r.residual_evaluations >= 1
    end
    @test explicit.solution ≈ matfree.solution atol = 1e-6
    @test explicit.solution ≈ fd.solution atol = 1e-5
    monitored = Float64[]
    mon = PETScExt.petsc_ts_solve(
        residual!,
        ones(nlocal);
        final_time=0.3,
        dt=0.1,
        comm,
        jacobian=jacobian,
        ksp_type="cg",
        pc_type="jacobi",
        monitor=(step, t, u) -> push!(monitored, t),
    )
    @test mon.steps == 3
    @test length(monitored) >= 4
    @test monitored[end] == 0.3
    event = PETScExt.petsc_ts_solve(
        residual!,
        ones(nlocal);
        final_time=1.0,
        dt=0.1,
        comm,
        jacobian=jacobian,
        ksp_type="cg",
        pc_type="jacobi",
        event_function=(t, u) -> maximum(u) - 0.7,
        event_direction=-1,
        event_terminate=true,
    )
    @test event.final_time < 1.0
    @test all(u -> maximum(abs.(u .- 0.7)) < 0.02, event.solution)
    @test_throws DimensionMismatch PETScExt.petsc_ts_solve(
        residual!,
        ones(nlocal);
        final_time=0.2,
        dt=0.1,
        comm,
        jacobian=(x, xdot, t, shift) -> spzeros(Float64, nlocal, global_n + 1),
    )
    @test_throws ArgumentError PETScExt.petsc_ts_solve(
        residual!, ones(nlocal); final_time=0.2, dt=0.1, jacobian=jacobian, (matvec!)=mv!
    )
    @test_throws ArgumentError PETScExt.petsc_ts_solve(
        (F, x, xdot, t) -> (F .= NaN),
        ones(nlocal);
        final_time=0.2,
        dt=0.1,
        ksp_type="gmres",
        pc_type="none",
    )
end

@testset "TopOptPETScExt: TS event handling" begin
    if NPROCS == 1
        heat = PETScDMDAHeatProblem(
            (4, 2), (1.0, 1.0), 1.0; fixed=(node, comp) -> node[1] == 1 || node[1] == 5
        )
        fill!(heat.density, 1.0)
        event_result = PETScExt.petsc_dmda_transient_heat(
            heat;
            final_time=1.0,
            dt=0.1,
            initial_temperature=1.0,
            penalty=1.0,
            event_function=(t, u) -> maximum(u) - 0.8,
            event_nevents=1,
            event_direction=-1,
            event_terminate=true,
        )
        @test event_result.steps < 10
        @test event_result.final_time < 1.0
        @test maximum(event_result.solution) < 0.85
        PETSc.destroy!(heat)
    end
end
