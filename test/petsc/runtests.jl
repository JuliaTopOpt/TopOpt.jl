using Test
using LinearAlgebra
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
    PETSc.destroy!(prob.dm)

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
