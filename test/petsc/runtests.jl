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
const PETScDMDAFilter = PETScExt.PETScDMDAFilter
const petsc_dmda_cantilever = PETScExt.petsc_dmda_cantilever
const petsc_dmda_optimize! = PETScExt.petsc_dmda_optimize!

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
    PETSc.destroy!(prob3.dm)
    PETSc.destroy!(prob3.dm_cells)

    PETSc.destroy!(prob.dm)
    PETSc.destroy!(prob.dm_cells)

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
