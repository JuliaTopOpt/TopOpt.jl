using TopOpt, Test, LinearAlgebra, SparseArrays, Ferrite
using TopOpt.FEA:
    EnergyCriteria,
    DefaultCriteria,
    matrix_free_apply2f!,
    _energy_criterion_converged,
    _matrix_free_meandiag,
    getcompliance
using TopOpt.TopOptProblems: assemble!, GlobalFEAInfo, ElementFEAInfo, make_cload
using TopOpt.Utilities: getpenalty, meandiag

mutable struct FullMatrixPreconditioner
    diag::Vector{Float64}
end
Base.size(p::FullMatrixPreconditioner) = (length(p.diag), length(p.diag))
function TopOpt.FEA.Preconditioners.UpdatePreconditioner!(
    p::FullMatrixPreconditioner, K::AbstractMatrix
)
    Kd = K isa Symmetric ? K.data : K
    p.diag .= diag(Kd)
    return p
end
function LinearAlgebra.ldiv!(y, p::FullMatrixPreconditioner, b)
    y .= b ./ p.diag
    return y
end

@testset "DirectSolver factorization lifecycle" begin
    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    ginfo = GlobalFEAInfo(problem)
    @test ginfo.cholK === nothing
    @test ginfo.qrK === nothing

    solver = FEASolver(DirectSolver, problem)
    # Assembling invalidates any factorization, so reuse_fact without a
    # factorization must fail fast instead of using identity placeholders.
    @test_throws ArgumentError solver(true)
    solver()
    @test solver.globalinfo.cholK !== nothing
    @test solver(true; assemble_K=false) === nothing
    @test all(isfinite, solver.u)

    # A fresh assembly invalidates the cached factorization.
    solver.vars[1] = 0.9
    solver()
    @test solver.globalinfo.cholK !== nothing
    assemble!(
        solver.globalinfo,
        problem,
        solver.elementinfo,
        solver.vars,
        getpenalty(solver),
        solver.xmin,
    )
    @test solver.globalinfo.cholK === nothing
    solver.K_assembled = true
    @test_throws ArgumentError solver(true; assemble_K=false)

    # QR mode follows the same invalidation/fail-fast contract.
    solver_qr = FEASolver(DirectSolver, problem; qr=true)
    @test solver_qr.globalinfo.qrK === nothing
    @test_throws ArgumentError solver_qr(true)
    solver_qr.vars .= 0.5
    solver_qr()
    @test solver_qr.globalinfo.qrK !== nothing
    @test solver_qr(true; assemble_K=false) === nothing
    solver_ref = FEASolver(DirectSolver, problem)
    solver_ref.vars .= 0.5
    solver_ref()
    @test solver_qr.u ≈ solver_ref.u rtol = 1e-8
end

@testset "Float32 direct solver and lazy GlobalFEAInfo factors" begin
    problem = PointLoadCantilever((4, 2), (1.0f0, 1.0f0), 1.0f0, 0.3f0, 1.0f0)
    @test TopOpt.TopOptProblems.floattype(problem) == Float32
    solver = FEASolver(DirectSolver, problem; xmin=0.01f0)
    @test eltype(solver.globalinfo.K) == Float32
    @test eltype(solver.globalinfo.f) == Float32
    @test solver.globalinfo.cholK === nothing
    solver.vars .= 1.0f0
    solver()
    @test eltype(solver.u) == Float32
    @test all(isfinite, solver.u)
    @test solver.globalinfo.cholK !== nothing
    @test eltype(solver.globalinfo.cholK) == Float32

    k32 = spdiagm(0 => Float32[2, 3, 4])
    f32 = Float32[1, 2, 3]
    g32 = GlobalFEAInfo(k32, f32)
    @test g32.cholK === nothing
    @test g32.qrK === nothing
end

@testset "Matrix-free penalized meandiag and inhomogeneous BCs" begin
    problem = HeatConductionProblem(
        (4, 4), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    direct = FEASolver(DirectSolver, problem; xmin=0.01)
    mf = FEASolver(CGMatrixFreeSolver, problem; xmin=0.01)
    x = fill(0.7, length(direct.vars))
    x[1] = 1.0
    x[end] = 0.3
    direct.vars .= x
    mf.vars .= x
    direct()
    mf()
    pdofs = problem.ch.prescribed_dofs
    @test mf.u[pdofs] ≈ direct.u[pdofs] atol = 1e-4
    @test mf.u[pdofs] ≈ problem.ch.inhomogeneities atol = 1e-4
    @test mf.u ≈ direct.u atol = 1e-5

    # The penalized meandiag is recomputed for the current design, matching the
    # mean diagonal of the uncondensed assembled matrix.
    mf_meandiag = _matrix_free_meandiag(mf)
    @test isfinite(mf_meandiag) && mf_meandiag > 0
    @test mf_meandiag ≈ mf.meandiag
    mf.vars .= 0.2
    mf()
    @test !isapprox(_matrix_free_meandiag(mf), mf_meandiag; rtol=1e-3)

    # applyzero=true must zero prescribed RHS entries rather than writing M*v.
    spl = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    ch = ConstraintHandler(spl.ch.dh)
    add!(
        ch,
        Dirichlet(
            :u, getnodeset(spl.ch.dh.grid, "fixed_all"), (x, t) -> [0.1, 0.0], [1, 2]
        ),
    )
    close!(ch)
    update!(ch, 0.0)
    sprob = PointLoadCantilever(
        spl.rect_grid, spl.E, spl.ν, ch, spl.force, spl.force_dof, spl.metadata
    )
    smf = FEASolver(CGMatrixFreeSolver, sprob; xmin=0.001)
    f = ones(length(smf.u))
    matrix_free_apply2f!(
        f, smf.elementinfo, 5.0, smf.vars, sprob, smf.penalty, smf.xmin, true
    )
    @test all(f[d] == 0 for d in ch.prescribed_dofs)
    for i in eachindex(f)
        i in ch.prescribed_dofs || @test f[i] == 1.0
    end
end

@testset "Matrix-free solver skips global stiffness assembly" begin
    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    direct = FEASolver(DirectSolver, problem; xmin=0.01)
    mf = FEASolver(CGMatrixFreeSolver, problem; xmin=0.01, abstol=1e-9)
    @test nnz(mf.globalinfo.K.data) == 0
    @test length(mf.globalinfo.K.data.nzval) == 0

    x = fill(0.7, length(direct.vars))
    x[1] = 1.0
    x[end] = 0.3
    direct.vars .= x
    mf.vars .= x
    direct()
    mf()
    @test mf.u ≈ direct.u rtol = 1e-5
    @test nnz(mf.globalinfo.K.data) == 0
    @test length(mf.globalinfo.K.data.nzval) == 0
    @test getcompliance(mf) ≈ getcompliance(direct) rtol = 1e-5

    # assemble_K=false reuses the load/BC setup for an unchanged design.
    u_ref = copy(mf.u)
    mf(; assemble_K=false)
    @test mf.u ≈ u_ref rtol = 1e-8
    mf.vars[1] = 0.6
    @test_throws ArgumentError mf(; assemble_K=false)

    # Diagonal preconditioners are updated from element matrices without
    # assembling the global stiffness matrix.
    diag_prec = TopOpt.FEA.Preconditioners.DiagonalPreconditioner(ones(length(direct.u)))
    mf_diag = FEASolver(
        CGMatrixFreeSolver, problem; xmin=0.01, abstol=1e-9, preconditioner=diag_prec
    )
    mf_diag.vars .= x
    mf_diag()
    @test nnz(mf_diag.globalinfo.K.data) == 0
    @test mf_diag.preconditioner_initialized[]
    @test mf_diag.u ≈ direct.u rtol = 1e-5

    # A preconditioner that needs the full matrix triggers assembly on demand.
    full_prec = FullMatrixPreconditioner(ones(length(direct.u)))
    mf_full = FEASolver(
        CGMatrixFreeSolver, problem; xmin=0.01, abstol=1e-9, preconditioner=full_prec
    )
    mf_full.vars .= x
    mf_full()
    @test nnz(mf_full.globalinfo.K.data) > 0
    @test mf_full.preconditioner_initialized[]
    @test mf_full.u ≈ direct.u rtol = 1e-5
end

@testset "EnergyCriteria stopping contract and reset" begin
    problem = PointLoadCantilever((6, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    direct = FEASolver(DirectSolver, problem)
    direct.vars .= 0.5
    direct()

    energy = EnergyCriteria()
    solver = FEASolver(CGAssemblySolver, problem; abstol=1e-7, conv=energy)
    solver.vars .= 0.5
    solver()
    @test solver.u ≈ direct.u rtol = 1e-4
    @test isfinite(energy.energy) && energy.energy > 0

    # A stale energy value must not affect the next solve.
    energy.energy = 1e100
    solver.vars .= 0.7
    direct.vars .= 0.7
    direct()
    solver()
    @test solver.u ≈ direct.u rtol = 1e-4
    @test isfinite(energy.energy) && energy.energy > 0

    # Non-finite/negative energy fails fast.
    op = MatrixOperator([1.0;;], [1.0], energy)
    @test_throws DomainError _energy_criterion_converged(
        op, [-1.0], [0.0], 1e-6, EnergyCriteria()
    )
end

@testset "Custom and matrix RHS handling" begin
    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem)
    solver.vars .= 0.8
    n = length(solver.u)

    # assemble_f=false without an explicit rhs refuses stale workspace data.
    @test_throws ArgumentError solver(; assemble_f=false)
    @test_throws DimensionMismatch solver(; rhs=zeros(n + 1), assemble_f=false)
    rhs = rand(n)
    @test_throws DimensionMismatch solver(; rhs=rand(n + 1, 2), lhs=zeros(n, 2))
    @test_throws DimensionMismatch solver(; rhs=rand(n, 2), lhs=zeros(n, 3))
    @test_throws ArgumentError solver(; rhs=rand(n, 2), lhs=zeros(n))
    @test_throws DimensionMismatch solver(; rhs=rand(n + 1, 2), lhs=zeros(n, 2))

    # Custom RHS with homogeneous BCs applies zero BCs consistently for both
    # vector and single-column matrix RHS.
    rhs = rand(n)
    rhs[problem.ch.prescribed_dofs] .= 3.0
    lhs = zeros(n)
    solver(; rhs=rhs, lhs=lhs, assemble_f=false)
    K = solver.globalinfo.K
    rhs_ref = copy(rhs)
    Ferrite.apply_zero!(rhs_ref, problem.ch)
    expected = K \ rhs_ref
    @test lhs ≈ expected rtol = 1e-8
    @test all(lhs[problem.ch.prescribed_dofs] .== 0)

    Y = zeros(n, 1)
    solver(; rhs=Matrix(reshape(rhs, n, 1)), lhs=Y, assemble_f=false)
    @test vec(Y) ≈ expected rtol = 1e-8

    # Inhomogeneous Dirichlet values with custom RHS apply the lift
    # consistently: prescribed DOFs carry the Dirichlet values and the free
    # response equals the homogeneous solve plus the lift-only solution.
    heat = HeatConductionProblem(
        (4, 4), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    hsolver = FEASolver(DirectSolver, heat)
    hsolver.vars .= 1.0
    nh = length(hsolver.u)
    rhs_in = zeros(nh)
    rhs_in[end] = 2.0
    u_full = zeros(nh)
    hsolver(; rhs=rhs_in, lhs=u_full, assemble_f=false)
    pdofs = heat.ch.prescribed_dofs
    @test u_full[pdofs] ≈ heat.ch.inhomogeneities atol = 1e-8

    u_hom = zeros(nh)
    hsolver(; rhs=rhs_in, lhs=u_hom, assemble_f=false, apply_inhomogeneous=false)
    @test all(u_hom[pdofs] .== 0)
    u_lift = zeros(nh)
    hsolver(; rhs=zeros(nh), lhs=u_lift, assemble_f=false)
    @test u_full ≈ u_hom + u_lift atol = 1e-8

    Y_inhom = zeros(nh, 2)
    hsolver(; rhs=hcat(rhs_in, zeros(nh)), lhs=Y_inhom, assemble_f=false)
    @test Y_inhom[:, 1] ≈ u_full atol = 1e-8
    @test Y_inhom[:, 2] ≈ u_lift atol = 1e-8

    # The default assembled load still handles inhomogeneous BCs correctly.
    hsolver()
    @test hsolver.u[pdofs] ≈ heat.ch.inhomogeneities atol = 1e-8
end

@testset "Public FEA exports and three-argument FEASolver" begin
    @test HeatTransfer isa Type
    @test LinearElasticity isa Type
    @test AbstractPhysics isa Type
    @test AbstractLinearSolver isa Type
    @test AbstractFEASolver isa Type
    @test ConvergenceCriteria isa Type
    @test SolverResult isa Type

    heat = HeatConductionProblem(
        (4, 4), (1.0, 1.0), 1.0; Tleft=0.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    solver = FEASolver(HeatTransfer, DirectSolver, heat)
    solver.vars .= 1.0
    solver()
    @test all(isfinite, solver.u)
    @test solver isa GenericFEASolver{<:Any,HeatTransfer,DirectSolver}
end
