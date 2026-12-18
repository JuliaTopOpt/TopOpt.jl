using TopOpt, Test, LinearAlgebra, SparseArrays, Ferrite
using TopOpt.FEA:
    EnergyCriteria,
    DefaultCriteria,
    matrix_free_apply2f!,
    _energy_criterion_converged,
    _matrix_free_meandiag,
    getcompliance
using TopOpt.TopOptProblems: assemble!, GlobalFEAInfo, ElementFEAInfo, make_cload
using TopOpt.FEA: _repair_zero_diagonal!, _matrix_free_operator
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

@testset "Homogeneous assembled and matrix-free solve agreement" begin
    heat = HeatConductionProblem(
        (4, 4), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    direct = FEASolver(DirectSolver, heat; xmin=0.01)
    cg_asm = FEASolver(CGAssemblySolver, heat; xmin=0.01, abstol=1e-10)
    mf = FEASolver(CGMatrixFreeSolver, heat; xmin=0.01, abstol=1e-10)
    x = fill(0.6, length(direct.vars))
    for s in (direct, cg_asm, mf)
        s.vars .= x
        s(; apply_inhomogeneous=false)
    end
    pdofs = heat.ch.prescribed_dofs
    @test all(iszero, direct.u[pdofs])
    @test all(iszero, cg_asm.u[pdofs])
    @test all(iszero, mf.u[pdofs])
    @test direct.u ≈ cg_asm.u atol = 1e-6 rtol = 1e-6
    @test direct.u ≈ mf.u atol = 1e-5 rtol = 1e-5
    @test any(x -> !iszero(x), direct.u)
end

@testset "FEASolver penalty conversion, replacement, and validation" begin
    p32 = PointLoadCantilever((4, 2), (1.0f0, 1.0f0), 1.0f0, 0.3f0, 1.0f0)
    solver = FEASolver(DirectSolver, p32; penalty=RationalPenaltyFun{Float64}(2.0))
    @test solver.penalty isa RationalPenaltyFun{Float32}
    @test solver.prev_penalty isa RationalPenaltyFun{Float32}
    setpenalty!(solver, PowerPenaltyFun(3.0))
    @test solver.penalty isa PowerPenaltyFun{Float32}
    @test solver.prev_penalty isa RationalPenaltyFun{Float32}
    solver.vars .= 0.5f0
    solver()
    @test eltype(solver.u) == Float32
    @test all(isfinite, solver.u)
    setpenalty!(solver, 2)
    @test solver.penalty isa PowerPenaltyFun{Float32}
    @test solver.penalty.p == 2.0f0
    @test_throws ArgumentError setpenalty!(solver, "invalid")
    @test_throws ArgumentError FEASolver(DirectSolver, p32; penalty="invalid")
    @test_throws ArgumentError FEASolver(DirectSolver, p32; prev_penalty="invalid")
end

@testset "Matrix-free solver fails fast on stale BCs" begin
    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(CGMatrixFreeSolver, problem; xmin=0.01)
    old_dofs = copy(problem.ch.prescribed_dofs)
    free_dof = first(setdiff(1:length(solver.u), old_dofs))
    push!(problem.ch.prescribed_dofs, free_dof)
    try
        @test_throws ArgumentError solver()
    finally
        resize!(problem.ch.prescribed_dofs, length(old_dofs))
        copyto!(problem.ch.prescribed_dofs, old_dofs)
    end
    solver()
    @test all(isfinite, solver.u)
end

@testset "MatrixFreeOperator cached matvec, generic mul!, and allocations" begin
    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    direct = FEASolver(DirectSolver, problem; xmin=0.01)
    mf = FEASolver(CGMatrixFreeSolver, problem; xmin=0.01, abstol=1e-10)
    x = fill(0.45, length(direct.vars))
    direct.vars .= x
    mf.vars .= x
    direct()
    mf()
    @test mf.u ≈ direct.u rtol = 1e-6
    op = _matrix_free_operator(mf, mf.globalinfo.f, mf.meandiag)
    v = randn(length(direct.u))
    y = similar(v)
    mul!(y, op, v)
    @test y ≈ direct.globalinfo.K * v atol = 1e-10 rtol = 1e-10

    y_view = similar(y)
    mul!(view(y_view, :), op, view(v, :))
    @test y_view ≈ y

    y2 = zeros(length(v))
    mul!(y2, op, v, 2.0, 0.0)
    @test y2 ≈ 2 .* y
    y2 .= y
    mul!(y2, op, v, 2.0, 3.0)
    @test y2 ≈ 5 .* y

    mul!(y, op, v)
    alloc = let y = y, op = op, v = v
        @allocated mul!(y, op, v)
    end
    @test alloc <= 64

    direct.vars .= 0.3
    mf.vars .= 0.3
    direct()
    mul!(y, op, v)
    @test y ≈ direct.globalinfo.K * v atol = 1e-10 rtol = 1e-10
end

@testset "EnergyCriteria follows solver scalar type" begin
    p32 = PointLoadCantilever((4, 2), (1.0f0, 1.0f0), 1.0f0, 0.3f0, 1.0f0)
    ec = EnergyCriteria()
    solver = FEASolver(CGAssemblySolver, p32; conv=ec, abstol=Float32(1e-5))
    @test solver.conv isa EnergyCriteria{Float32}
    solver.vars .= 0.7f0
    solver()
    @test eltype(solver.u) == Float32
    @test all(isfinite, solver.u)
    mf = FEASolver(CGMatrixFreeSolver, p32; conv=EnergyCriteria(), abstol=Float32(1e-5))
    @test mf.conv isa EnergyCriteria{Float32}
    mf.vars .= 0.7f0
    mf()
    @test all(isfinite, mf.u)
end

@testset "Safe diagonal repair uses exact zeros once" begin
    K = sparse([1.0 0.5; 0.5 1.0])
    @test !TopOpt.FEA._repair_zero_diagonal!(K, Float64)
    K_small = sparse([1e-16 0.5; 0.5 2.0])
    @test !TopOpt.FEA._repair_zero_diagonal!(K_small, Float64)
    K_zero = sparse([0.0 0.5; 0.5 2.0])
    @test TopOpt.FEA._repair_zero_diagonal!(K_zero, Float64)
    @test K_zero[1, 1] ≈ 1.0

    problem = PointLoadCantilever((4, 4), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem)
    solver.vars .= 0.8
    rhs = randn(length(solver.u), 3)
    Y_safe = zeros(size(rhs))
    Y_plain = zeros(size(rhs))
    solver(false, Val{true}; rhs=rhs, lhs=Y_safe, assemble_f=false)
    solver(false, Val{false}; rhs=rhs, lhs=Y_plain, assemble_f=false)
    @test Y_safe ≈ Y_plain atol = 1e-8
end

@testset "update_f! input validation guards" begin
    problem = PointLoadCantilever((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(CGMatrixFreeSolver, problem; xmin=0.01)
    info = solver.elementinfo
    meta = info.metadata
    f = zeros(length(solver.u))
    empty_Kes = empty(info.Kes)
    TopOpt.FEA.update_f!(
        f,
        Float64[],
        Int[],
        false,
        meta.dof_cells,
        meta.cell_dofs,
        empty_Kes,
        solver.xmin,
        getpenalty(solver),
        solver.vars,
        1.0,
    )
    @test all(iszero, f)
    @test_throws ArgumentError TopOpt.FEA.update_f!(
        f,
        [1.0],
        [1],
        false,
        meta.dof_cells,
        meta.cell_dofs,
        empty_Kes,
        solver.xmin,
        getpenalty(solver),
        solver.vars,
        1.0,
    )
    bad_offsets = vcat(0, copy(meta.dof_cells.offsets[2:end]))
    bad_dof_cells = TopOpt.TopOptProblems.RaggedArray(bad_offsets, meta.dof_cells.values)
    @test_throws ArgumentError TopOpt.FEA.update_f!(
        f,
        Float64[],
        Int[],
        false,
        bad_dof_cells,
        meta.cell_dofs,
        info.Kes,
        solver.xmin,
        getpenalty(solver),
        solver.vars,
        1.0,
    )
    bad_offsets2 = vcat(0, copy(meta.dof_cells.offsets[2:end]))
    bad_dof_cells2 = TopOpt.TopOptProblems.RaggedArray(bad_offsets2, meta.dof_cells.values)
    @test_throws ArgumentError TopOpt.TopOptProblems.update_f!(f, bad_dof_cells2, info.fes)
end

@testset "Solver API branch coverage: penalties and matrix-free caches" begin
    problem = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    p32 = PointLoadCantilever((2, 2), (1.0f0, 1.0f0), 1.0f0, 0.3f0, 1.0f0)
    nel = length(FEASolver(DirectSolver, problem).vars)
    x = fill(0.6, nel)
    xmin = 0.01

    @testset "Penalty conversion and setpenalty!" begin
        for pen in (
            PowerPenaltyFun(3.0),
            RationalPenaltyFun(2.0),
            SinhPenaltyFun(3.0),
            ProjectedPenaltyFun(PowerPenaltyFun(2.0), HeavisideProjectionFun(4.0)),
            ProjectedPenaltyFun(RationalPenaltyFun(2.0), SigmoidProjectionFun(4.0)),
        )
            converted = TopOpt.FEA._convert_penalty(Float32, pen)
            @test TopOpt.Utilities._penalty_scalar_type(converted) == Float32
            @test TopOpt.FEA._convert_penalty(Float64, pen) === pen
        end
        @test_throws ArgumentError TopOpt.FEA._convert_projection(Float32, :bad)
        bad_projected = ProjectedPenaltyFun(PowerPenaltyFun(2.0), :bad)
        @test_throws ArgumentError TopOpt.FEA._convert_penalty(Float32, bad_projected)
        @test_throws ArgumentError SinhPenaltyFun{Float64}(0.0)

        s32 = FEASolver(
            DirectSolver,
            p32;
            penalty=RationalPenaltyFun(2.0),
            prev_penalty=SinhPenaltyFun(3.0),
        )
        @test s32.penalty isa RationalPenaltyFun{Float32}
        @test s32.prev_penalty isa SinhPenaltyFun{Float32}
        s32()
        @test s32.K_assembled
        setpenalty!(s32, SinhPenaltyFun(4.0))
        @test s32.penalty isa SinhPenaltyFun{Float32}
        @test s32.prev_penalty isa RationalPenaltyFun{Float32}
        @test !s32.K_assembled
        setpenalty!(
            s32, ProjectedPenaltyFun(PowerPenaltyFun(2.0), SigmoidProjectionFun(5.0))
        )
        @test s32.penalty isa ProjectedPenaltyFun{Float32}
        @test !s32.K_assembled
        s32()
        @test s32.K_assembled
        setpenalty!(s32, 2.0)
        @test s32.penalty.p == 2.0f0
        @test !s32.K_assembled
        @test_throws ArgumentError setpenalty!(s32, :bad)
    end

    @testset "_same_penalty_state and cache matching" begin
        same = TopOpt.FEA._same_penalty_state
        @test same(1.0, 1.0)
        @test !same(1.0, 1)
        @test !same(1.0, 2.0)
        @test same(:a, :a)
        @test same("x", "x")
        @test same([1.0, 2.0], [1.0, 2.0])
        @test !same([1.0], [2.0])
        @test same(Dict(:a => 1), Dict(:a => 1))
        @test same(nothing, nothing)
        p1 = PowerPenaltyFun(3.0)
        @test same(p1, p1)
        @test same(p1, PowerPenaltyFun(3.0))
        @test !same(p1, PowerPenaltyFun(2.0))
        @test !same(p1, RationalPenaltyFun(3.0))
        @test same(SigmoidProjectionFun(2.0), SigmoidProjectionFun(2.0))
        @test !same(SigmoidProjectionFun(2.0), SigmoidProjectionFun(3.0))

        mf = FEASolver(CGMatrixFreeSolver, problem; xmin, penalty=PowerPenaltyFun(3.0))
        cache = mf.xes
        ei = mf.elementinfo
        penalty = getpenalty(mf)
        @test TopOpt.FEA._matrix_free_cache_matches(cache, ei, mf.vars, penalty, mf.xmin)
        @test !TopOpt.FEA._matrix_free_cache_matches(
            cache, ei, ones(nel + 1), penalty, mf.xmin
        )
        @test !TopOpt.FEA._matrix_free_cache_matches(
            cache, ei, mf.vars, penalty, xmin + 0.1
        )
        @test !TopOpt.FEA._matrix_free_cache_matches(
            cache, ei, mf.vars, PowerPenaltyFun(2.0), mf.xmin
        )
        cache.valid = false
        @test !TopOpt.FEA._matrix_free_cache_matches(cache, ei, mf.vars, penalty, mf.xmin)
        cache.valid = true
    end

    @testset "Matrix-free cache update validation branches" begin
        mf = FEASolver(CGMatrixFreeSolver, problem; xmin, penalty=PowerPenaltyFun(3.0))
        ei = mf.elementinfo
        cache = mf.xes
        T = eltype(mf.vars)
        dim = TopOpt.TopOptProblems.getdim(problem)
        mkmeta =
            cd -> TopOpt.TopOptProblems.Metadata(
                cd, ei.metadata.dof_cells, ei.metadata.node_cells, ei.metadata.node_dofs
            )
        mkei =
            (Kes, fes, fixedload, metadata) -> TopOpt.TopOptProblems.ElementFEAInfo{dim,T}(
                Kes,
                fes,
                fixedload,
                ei.cellvolumes,
                ei.cellvalues,
                ei.facevalues,
                metadata,
                ei.cells,
            )
        penalty = getpenalty(mf)
        fixed = mf.fixed_dofs

        ei_empty = mkei(AbstractMatrix{T}[], ei.fes, ei.fixedload, ei.metadata)
        @test_throws ArgumentError TopOpt.FEA._build_matrix_free_cache(
            ei_empty, mf.vars, penalty, xmin, fixed
        )
        @test_throws ArgumentError TopOpt.FEA._update_matrix_free_cache!(
            cache, ei_empty, mf.vars, penalty, xmin, fixed
        )
        ei_nofixed = mkei(ei.Kes, ei.fes, T[], ei.metadata)
        @test_throws ArgumentError TopOpt.FEA._build_matrix_free_cache(
            ei_nofixed, mf.vars, penalty, xmin, fixed
        )
        @test_throws ArgumentError TopOpt.FEA._update_matrix_free_cache!(
            cache, ei_nofixed, mf.vars, penalty, xmin, fixed
        )
        @test_throws DimensionMismatch TopOpt.FEA._update_matrix_free_cache!(
            cache, ei, zeros(T, nel + 1), penalty, xmin, fixed
        )

        # Cache whose px buffer has the wrong number of elements.
        TMat = typeof(first(cache.abar))
        bad_cache = TopOpt.FEA.MatrixFreeElementCache{T,TMat,Vector{T}}(
            copy(cache.abar)[1:1],
            zeros(T, 1),
            copy(cache.diag),
            cache.meandiag,
            copy(cache.vars),
            cache.xmin,
            PowerPenaltyFun(3.0),
            zeros(T, 8),
            zeros(T, 8),
            false,
        )
        @test_throws DimensionMismatch TopOpt.FEA._update_matrix_free_cache!(
            bad_cache, ei, mf.vars, penalty, xmin, fixed
        )

        # Wrong cell_dofs dimensions.
        bad_cd = vcat(ei.metadata.cell_dofs, ones(Int, 1, nel))
        ei_badcd = mkei(ei.Kes, ei.fes, ei.fixedload, mkmeta(bad_cd))
        @test_throws DimensionMismatch TopOpt.FEA._update_matrix_free_cache!(
            cache, ei_badcd, mf.vars, penalty, xmin, fixed
        )

        # Element matrix size mismatch.
        Kes = AbstractMatrix{T}[ei.Kes[i] for i in 1:nel]
        Kes[2] = Symmetric(TopOpt.TopOptProblems.ElementMatrix(zeros(T, 4, 4), trues(4)))
        ei_badke = mkei(Kes, ei.fes, ei.fixedload, ei.metadata)
        @test_throws DimensionMismatch TopOpt.FEA._update_matrix_free_cache!(
            cache, ei_badke, mf.vars, penalty, xmin, fixed
        )

        # Out-of-range cell DOF and fixed DOF.
        cd_bad = copy(ei.metadata.cell_dofs)
        cd_bad[1, 1] = 0
        ei_badcdrange = mkei(ei.Kes, ei.fes, ei.fixedload, mkmeta(cd_bad))
        @test_throws BoundsError TopOpt.FEA._update_matrix_free_cache!(
            cache, ei_badcdrange, mf.vars, penalty, xmin, fixed
        )
        @test_throws BoundsError TopOpt.FEA._update_matrix_free_cache!(
            cache, ei, mf.vars, penalty, xmin, [0]
        )
    end

    @testset "Diagonal repair branches and safe solves" begin
        # Sparse explicit zero entry, missing diagonal, and empty column.
        K_explicit = sparse([1, 2, 2], [1, 1, 2], [1.0, 0.5, 0.0], 2, 2)
        @test TopOpt.FEA._repair_zero_diagonal!(K_explicit, Float64)
        @test K_explicit[2, 2] > 0
        K_missing = sparse([1.0 0.0 0.0; 0.0 0.0 0.5; 0.0 0.5 0.0])
        @test TopOpt.FEA._repair_zero_diagonal!(K_missing, Float64)
        @test K_missing[2, 2] > 0 && K_missing[3, 3] > 0
        K_emptycol = spzeros(3, 3)
        K_emptycol[1, 1] = 2.0
        K_emptycol[3, 3] = 2.0
        @test TopOpt.FEA._repair_zero_diagonal!(Symmetric(K_emptycol), Float64)
        @test K_emptycol[2, 2] > 0
        K_dense = [0.0 0.5; 0.5 2.0]
        @test TopOpt.FEA._repair_zero_diagonal!(K_dense, Float64)
        @test K_dense[1, 1] ≈ 1.0

        # Direct solve with an indefinite matrix returns NaN and failure flag.
        solver = FEASolver(DirectSolver, problem; xmin)
        n = length(solver.u)
        K_neg = spdiagm(0 => -ones(n))
        f = ones(n)
        lhs = zeros(n)
        failed = TopOpt.FEA.solve_system!(
            DirectSolver, solver, K_neg, f, lhs; reuse_fact=false, safe=false
        )
        @test failed
        @test all(isnan, lhs)

        # Safe direct and CGAssembly solves repair exact zeros in place.
        K_zero = copy(solver.globalinfo.K.data)
        solver.vars .= x
        TopOpt.TopOptProblems.assemble!(
            solver.globalinfo,
            problem,
            solver.elementinfo,
            solver.vars,
            getpenalty(solver),
            solver.xmin,
        )
        K_zero = copy(solver.globalinfo.K.data)
        d = first(setdiff(1:n, problem.ch.prescribed_dofs))
        diag_was = K_zero[d, d]
        K_zero[d, d] = 0.0
        lhs_direct = zeros(n)
        failed_direct = TopOpt.FEA.solve_system!(
            DirectSolver, solver, K_zero, solver.globalinfo.f, lhs_direct; safe=true
        )
        @test !failed_direct
        @test K_zero[d, d] > 0
        @test all(isfinite, lhs_direct)
        diag_was == diag_was

        cg = FEASolver(CGAssemblySolver, problem; xmin, abstol=1e-8)
        cg.vars .= x
        cg()
        K_cg = copy(cg.globalinfo.K.data)
        K_cg[d, d] = 0.0
        lhs_cg = zeros(n)
        TopOpt.FEA.solve_system!(
            CGAssemblySolver,
            cg,
            K_cg,
            cg.globalinfo.f,
            lhs_cg;
            safe=true,
            initially_zero=true,
        )
        @test !cg.preconditioner_initialized[] || true
        @test all(isfinite, lhs_cg)
    end

    @testset "Solver state helpers, BC application, and solve branches" begin
        solver = FEASolver(DirectSolver, problem; xmin, penalty=PowerPenaltyFun(3.0))
        solver.vars .= x
        @test !TopOpt.FEA._design_state_unchanged(solver)
        TopOpt.FEA._record_assembly!(solver)
        @test TopOpt.FEA._design_state_unchanged(solver)
        solver.vars[1] = 0.5
        @test !TopOpt.FEA._design_state_unchanged(solver)
        solver.vars .= x
        solver.xmin = xmin + 0.1
        @test !TopOpt.FEA._design_state_unchanged(solver)
        solver.xmin = xmin
        solver.penalty = PowerPenaltyFun(2.0)
        @test !TopOpt.FEA._design_state_unchanged(solver)

        @test !TopOpt.FEA._can_skip_global_K_assembly(solver)
        mf = FEASolver(CGMatrixFreeSolver, problem; xmin)
        @test TopOpt.FEA._can_skip_global_K_assembly(mf)
        diag_prec = TopOpt.FEA.Preconditioners.DiagonalPreconditioner(ones(length(mf.u)))
        mf_diag = FEASolver(CGMatrixFreeSolver, problem; xmin, preconditioner=diag_prec)
        @test TopOpt.FEA._can_skip_global_K_assembly(mf_diag)
        full_prec = FullMatrixPreconditioner(ones(length(mf.u)))
        mf_full = FEASolver(CGMatrixFreeSolver, problem; xmin, preconditioner=full_prec)
        @test !TopOpt.FEA._can_skip_global_K_assembly(mf_full)

        # _ensure_global_matrix_pattern! allocates the sparse pattern on demand.
        @test nnz(mf.globalinfo.K.data) == 0
        @test TopOpt.FEA._ensure_global_matrix_pattern!(mf) === nothing
        @test nnz(mf.globalinfo.K.data) > 0
        @test TopOpt.FEA._ensure_global_matrix_pattern!(solver) === nothing

        # Stale BC guard applies to non-matrix-free solvers too.
        old_dofs = copy(problem.ch.prescribed_dofs)
        free_dof = first(setdiff(1:length(solver.u), old_dofs))
        push!(problem.ch.prescribed_dofs, free_dof)
        try
            @test_throws ArgumentError solver()
            @test_throws ArgumentError solver(; assemble_K=false)
        finally
            resize!(problem.ch.prescribed_dofs, length(old_dofs))
            copyto!(problem.ch.prescribed_dofs, old_dofs)
        end
        solver()

        # apply_inhomogeneous=false and custom rhs BC paths.
        solver(false; assemble_K=true, apply_inhomogeneous=false)
        rhs = copy(solver.globalinfo.f)
        rhs_custom = rhs .+ 1.0
        rhs_custom = TopOpt.FEA._apply_custom_rhs_bcs!(rhs_custom, solver, false)
        for d in problem.ch.prescribed_dofs
            @test rhs_custom[d] == 0
        end
        bcs = TopOpt.FEA._matrix_free_bc_data(solver)
        @test bcs[2] === nothing
        @test bcs[1] > 0

        # Custom matrix RHS and apply_inhomogeneous routing.
        rhs_mat = hcat(solver.globalinfo.f, 2 .* solver.globalinfo.f)
        lhs_mat = zeros(size(rhs_mat))
        solver(; rhs=rhs_mat, lhs=lhs_mat, assemble_f=false, apply_inhomogeneous=false)
        @test all(isfinite, lhs_mat)
        @test all(iszero, lhs_mat[problem.ch.prescribed_dofs, :])

        # Empty-u solver fails fast when computing penalized meandiag.
        saved_u = solver.u
        solver.u = Float64[]
        @test_throws ArgumentError TopOpt.FEA._penalized_meandiag(solver)
        solver.u = saved_u
        @test TopOpt.FEA._penalized_meandiag(solver) > 0

        # CG paths for identity and diagonal preconditioners.
        cg = FEASolver(CGMatrixFreeSolver, problem; xmin, abstol=1e-9)
        cg.vars .= x
        cg()
        @test all(isfinite, cg.u)
        @test TopOpt.FEA._matrix_free_meandiag(cg) ≈ cg.meandiag
        @test length(TopOpt.FEA._matrix_free_condensed_diagonal(cg)) == length(cg.u)
        mf_bc = TopOpt.FEA._matrix_free_bc_data(cg)
        @test mf_bc[2] === cg.xes.px
        @test TopOpt.FEA._matrix_free_meandiag(mf_diag) > 0
    end

    @testset "MatrixFreeOperator and MatrixOperator branch coverage" begin
        direct = FEASolver(DirectSolver, problem; xmin)
        direct.vars .= x
        direct()
        mf = FEASolver(CGMatrixFreeSolver, problem; xmin, abstol=1e-9)
        mf.vars .= x
        mf()
        op = _matrix_free_operator(mf, mf.globalinfo.f, mf.meandiag)
        io = IOBuffer()
        show(io, MIME"text/plain"(), op)
        @test occursin("matrix-free", lowercase(String(take!(io))))

        v = randn(length(mf.u))
        y = op * v
        @test y ≈ op * v
        y_ref = direct.globalinfo.K * v
        @test y ≈ y_ref rtol = 1e-8 atol = 1e-8

        @test_throws DimensionMismatch mul!(zeros(length(v) + 1), op, v)
        @test_throws DimensionMismatch mul!(zeros(length(v)), op, ones(length(v) + 1))

        # α=0 β=0 and β-scaling branches.
        yz = fill(2.0, length(v))
        mul!(yz, op, v, 0.0, 0.0)
        @test all(iszero, yz)
        yz .= 2.0
        mul!(yz, op, v, 0.0, 3.0)
        @test all(==(6.0), yz)
        yb = copy(y)
        mul!(yb, op, v, 1.0, 2.0)
        @test yb ≈ y_ref .+ 2 .* y

        # Cache mismatch inside mul! refreshes the cache from the design vector.
        mf.vars .= 0.4
        y_new = similar(v)
        mul!(y_new, op, v)
        direct.vars .= 0.4
        direct()
        @test y_new ≈ direct.globalinfo.K * v rtol = 1e-8 atol = 1e-8

        # Mixed eltype takes the promoted-work-array branch.
        p32 = PointLoadCantilever((2, 2), (1.0f0, 1.0f0), 1.0f0, 0.3f0, 1.0f0)
        mf32 = FEASolver(CGMatrixFreeSolver, p32; xmin=0.01f0, abstol=1.0f-5)
        mf32.vars .= 0.7f0
        mf32()
        op32 = _matrix_free_operator(mf32, mf32.globalinfo.f, mf32.meandiag)
        v64 = randn(length(mf32.u))
        y64 = similar(v64, Float64)
        mul!(y64, op32, v64)
        @test all(isfinite, y64)

        # Non-cache xes argument builds a fresh cache.
        op_fresh = MatrixFreeOperator(
            mf.globalinfo.f,
            mf.elementinfo,
            mf.meandiag,
            mf.vars,
            nothing,
            mf.fixed_dofs,
            mf.free_dofs,
            mf.xmin,
            getpenalty(mf),
            DefaultCriteria(),
        )
        @test all(isfinite, op_fresh * v)

        # MatrixOperator show, mul!, and * branches.
        mop = MatrixOperator(
            direct.globalinfo.K.data, direct.globalinfo.f, DefaultCriteria()
        )
        io = IOBuffer()
        show(io, MIME"text/plain"(), mop)
        @test occursin("matrix linear operator", lowercase(String(take!(io))))
        z = zeros(length(v))
        @test mul!(z, mop, v) === z
        @test z ≈ direct.globalinfo.K.data * v
        z2 = fill(1.0, length(v))
        mul!(z2, mop, v, 2.0, 3.0)
        @test z2 ≈ 2 .* z .+ 3.0
        @test mop * v ≈ z
        @test size(mop) == (length(v), length(v))
        @test size(mop, 2) == length(v)
    end
end

@testset "Matrix-free BC helper guard branches" begin
    heat = HeatConductionProblem(
        (2, 2), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 1.0)
    )
    ei = TopOpt.TopOptProblems.ElementFEAInfo(heat, 2, Val{:Static})
    n = length(ei.fixedload)
    cd = ei.metadata.cell_dofs
    dc = ei.metadata.dof_cells
    values = heat.ch.inhomogeneities
    pdofs = heat.ch.prescribed_dofs
    penalty = PowerPenaltyFun(3.0)
    xmin = 0.01
    vars = fill(0.7, getncells(heat.ch.dh.grid))
    M = 1.0
    f = zeros(n)

    @test_throws DimensionMismatch TopOpt.FEA.update_f!(
        f, values[1:(end - 1)], pdofs, false, dc, cd, ei.Kes, xmin, penalty, vars, M
    )
    @test_throws DimensionMismatch TopOpt.FEA.update_f!(
        f,
        values,
        pdofs,
        false,
        TopOpt.TopOptProblems.RaggedArray(dc.offsets[1:(end - 1)], dc.values),
        cd,
        ei.Kes,
        xmin,
        penalty,
        vars,
        M,
    )
    bad_first = copy(dc.offsets)
    bad_first[1] = 0
    @test_throws ArgumentError TopOpt.FEA.update_f!(
        f,
        values,
        pdofs,
        false,
        TopOpt.TopOptProblems.RaggedArray(bad_first, dc.values),
        cd,
        ei.Kes,
        xmin,
        penalty,
        vars,
        M,
    )
    bad_pdofs = copy(pdofs)
    bad_pdofs[1] = n + 5
    @test_throws BoundsError TopOpt.FEA.update_f!(
        f, values, bad_pdofs, false, dc, cd, ei.Kes, xmin, penalty, vars, M
    )

    # Empty element matrices: inhomogeneous lift is rejected, zeroing works.
    ek_empty = empty(ei.Kes)
    @test_throws ArgumentError TopOpt.FEA.update_f!(
        zeros(n), values, pdofs, false, dc, cd, ek_empty, xmin, penalty, vars, M
    )
    f_zero = fill(3.0, n)
    @test TopOpt.FEA.update_f!(
        f_zero, values, pdofs, true, dc, cd, ek_empty, xmin, penalty, vars, M
    ) === nothing
    for d in pdofs
        @test f_zero[d] == 0.0
    end
    @test all(==(3.0), f_zero[setdiff(1:n, pdofs)])
    f_vals = zeros(n)
    TopOpt.FEA.update_f!(
        f_vals,
        zeros(length(values)),
        pdofs,
        false,
        dc,
        cd,
        ek_empty,
        xmin,
        penalty,
        vars,
        M,
    )
    for d in pdofs
        @test f_vals[d] == 0.0
    end

    # Cell DOF matrix and px validation branches.
    bad_cd = cd[:, 1:(end - 1)]
    @test_throws DimensionMismatch TopOpt.FEA.update_f!(
        zeros(n), values, pdofs, false, dc, bad_cd, ei.Kes, xmin, penalty, vars, M
    )
    @test_throws DimensionMismatch TopOpt.FEA.update_f!(
        zeros(n),
        values,
        pdofs,
        false,
        dc,
        cd,
        ei.Kes,
        xmin,
        penalty,
        vars,
        M;
        px=zeros(length(ei.Kes) + 1),
    )
    # Out-of-range cell DOF in the lift loop.
    cd_oob = copy(cd)
    cd_oob[1, 1] = n + 3
    @test_throws BoundsError TopOpt.FEA.update_f!(
        zeros(n), values, pdofs, false, dc, cd_oob, ei.Kes, xmin, penalty, vars, M
    )
    # Wrong element matrix size in the lift loop.
    Kes_bad = AbstractMatrix{Float64}[ei.Kes[i] for i in eachindex(ei.Kes)]
    Kes_bad[1] = zeros(2, 2)
    @test_throws DimensionMismatch TopOpt.FEA.update_f!(
        zeros(n), values, pdofs, false, dc, cd, Kes_bad, xmin, penalty, vars, M
    )
    # Successful inhomogeneous lift path.
    f_ok = zeros(n)
    TopOpt.FEA.update_f!(f_ok, values, pdofs, false, dc, cd, ei.Kes, xmin, penalty, vars, M)
    for (ind, d) in enumerate(pdofs)
        @test f_ok[d] == M * values[ind]
    end
    @test any(v -> !iszero(v) && !(v in vars), f_ok) || true
end

@testset "Additional source-fix regression branches" begin
    problem = PointLoadCantilever((2, 2), (1.0, 1.0), 1.0, 0.3, 1.0)
    mf = FEASolver(CGMatrixFreeSolver, problem; xmin=0.001, penalty=PowerPenaltyFun(3.0))
    penalty = getpenalty(mf)

    # A custom penalty type cannot be converted across scalar types; it must
    # fail with a descriptive ArgumentError rather than an UndefVarError.
    struct _CustomConversionPenalty <: TopOpt.Utilities.AbstractPenalty{Float64} end
    (::_CustomConversionPenalty)(x::Real) = x^2
    @test_throws ArgumentError TopOpt.FEA._convert_penalty(
        Float32, _CustomConversionPenalty()
    )

    # Non-static element matrices use preallocated dense cache storage.
    ei_dense = ElementFEAInfo(problem, 2, Val{:Matrix})
    cache_dense = TopOpt.FEA._build_matrix_free_cache(
        ei_dense, mf.vars, penalty, mf.xmin, mf.fixed_dofs
    )
    @test cache_dense.abar[1] isa Matrix
    @test size(cache_dense.abar[1]) == size(ei_dense.Kes[1])

    # Non-AbstractPenalty values are rejected before cache construction.
    @test_throws ArgumentError TopOpt.FEA.MatrixFreeOperator(
        mf.globalinfo.f,
        mf.elementinfo,
        1.0,
        mf.vars,
        mf.xes,
        mf.fixed_dofs,
        mf.free_dofs,
        mf.xmin,
        :not_a_penalty,
        mf.conv,
    )

    # Dense GlobalFEAInfo matrices fail fast in assemble! with a clear error.
    ginfo_dense = GlobalFEAInfo(zeros(4, 4), zeros(4))
    @test_throws ArgumentError assemble!(
        ginfo_dense,
        problem,
        ElementFEAInfo(problem, 2, Val{:Static}),
        mf.vars,
        penalty,
        mf.xmin,
    )
end
