using Test
using TopOpt
using TopOpt: TopOptProblems
using LinearAlgebra
using ChainRulesCore
using Zygote
using FiniteDifferences

const FDM_MANUFACTURABILITY = FiniteDifferences

struct UnknownManufacturabilityRepresentation <: AbstractDesignRepresentation end

function _manufacturability_2d_problem(
    nels=(4, 4), sizes=(1.0, 1.0); celltype=:Linear, domain_mask=nothing
)
    grid = RectilinearGrid(nels, sizes; celltype)
    xmax = nels[1] * sizes[1]
    ymid = nels[2] * sizes[2] / 2
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[((xmax, ymid), (0.0, -1.0))],
        planestress=true,
        domain_mask=domain_mask,
    )
end

function _manufacturability_3d_problem(nels=(2, 2, 2), sizes=(1.0, 1.0, 1.0))
    grid = RectilinearGrid(nels, sizes)
    xmax = nels[1] * sizes[1]
    ymid = nels[2] * sizes[2] / 2
    zmid = nels[3] * sizes[3] / 2
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
        loads=[((xmax, ymid, zmid), (0.0, 0.0, -1.0))],
        planestress=false,
    )
end

_smooth_abs(d, eps) = sqrt(d * d + eps * eps) - eps

@testset "PerimeterFun" begin
    problem = _manufacturability_2d_problem((4, 4), (1.0, 1.0))
    solver = FEASolver(DirectSolver, problem; xmin=0.0, penalty=PowerPenaltyFun(3.0))
    eps = 1e-3
    perim = PerimeterFun(solver; eps)

    @test Nonconvex.NonconvexCore.getdim(perim) == 1
    @test occursin("perimeter", sprint(show, MIME("text/plain"), perim))

    ncells = getncells(problem)
    @test perim(PseudoDensities(fill(0.5, ncells))) == 0.0
    @test all(iszero, Zygote.gradient(x -> perim(PseudoDensities(x)), fill(0.5, ncells))[1])

    # Left half solid, right half void: four unit-length interior facets with
    # jump one out of 24 total unit-length interior facets.
    rho = [(ix <= 2 ? 1.0 : 0.0) for iy in 1:4 for ix in 1:4]
    phi1 = _smooth_abs(1.0, eps)
    @test perim(PseudoDensities(rho)) ≈ 4 * phi1 / 24
    unnormalized = PerimeterFun(solver; eps, normalize=false)
    @test unnormalized(PseudoDensities(rho)) ≈ 4 * phi1

    # Reflecting the density field preserves the perimeter on a uniform grid.
    reflected = [rho[((e - 1) ÷ 4) * 4 + (4 - ((e - 1) % 4))] for e in 1:ncells]
    @test perim(PseudoDensities(reflected)) ≈ perim(PseudoDensities(rho))

    # Excluding cell 2 removes its three interior facets, including one of the
    # four interface facets.
    mask = trues(ncells)
    mask[2] = false
    pmask = PerimeterFun(solver; eps, mask)
    @test pmask(PseudoDensities(rho)) ≈ 3 * phi1 / (24 - 3)
    gmask = Zygote.gradient(x -> pmask(PseudoDensities(x)), rho)[1]
    @test gmask[2] == 0.0
    @test all(isfinite, gmask)

    # Excluded cells do not affect value or gradient.
    rho_alt = copy(rho)
    rho_alt[2] = 0.9
    @test pmask(PseudoDensities(rho_alt)) == pmask(PseudoDensities(rho))
    gmask_alt = Zygote.gradient(x -> pmask(PseudoDensities(x)), rho_alt)[1]
    @test gmask_alt == gmask

    no_domain = PerimeterFun(solver; eps, mask=falses(ncells))
    @test no_domain(PseudoDensities(fill(0.7, ncells))) == 0.0
    @test all(
        iszero, Zygote.gradient(x -> no_domain(PseudoDensities(x)), fill(0.7, ncells))[1]
    )

    @test_throws DimensionMismatch PerimeterFun(solver; mask=trues(ncells - 1))

    # Gradient matches finite differences and vector-input fallback wraps with
    # the standard warning.
    rho_nonuniform = [0.15 + 0.05 * (i % 7) for i in 1:ncells]
    g_zyg = Zygote.gradient(x -> perim(PseudoDensities(x)), rho_nonuniform)[1]
    g_fd = FDM_MANUFACTURABILITY.grad(
        FDM_MANUFACTURABILITY.central_fdm(5, 1),
        x -> perim(PseudoDensities(x)),
        rho_nonuniform,
    )[1]
    @test g_zyg ≈ g_fd rtol = 1e-6 atol = 1e-9
    @test_throws DimensionMismatch perim(PseudoDensities(zeros(ncells - 1)))
    @test_logs (:warn, r"vector input was passed") perim(rho_nonuniform)

    _, pb = ChainRulesCore.rrule(perim, PseudoDensities(rho_nonuniform))
    @test pb(ZeroTangent())[2] isa ZeroTangent

    # Validation of eps.
    @test_throws "eps must be finite" PerimeterFun(solver; eps=NaN)
    @test_throws "eps must be finite" PerimeterFun(solver; eps=Inf)
    @test_throws "eps must be positive" PerimeterFun(solver; eps=0.0)
    @test_throws "eps must be positive" PerimeterFun(solver; eps=-1e-3)
    @test_throws ArgumentError PerimeterFun(solver; eps=1.0 + 0.0im)
    @test_throws ArgumentError PerimeterFun(solver; normalize=:yes)

    # Quadratic 2D rectilinear mesh.
    qproblem = _manufacturability_2d_problem((3, 2), (1.0, 1.0); celltype=:Quadratic)
    qsolver = FEASolver(DirectSolver, qproblem; xmin=0.0, penalty=PowerPenaltyFun(3.0))
    qperim = PerimeterFun(qsolver; eps)
    qncells = getncells(qproblem)
    @test qperim(PseudoDensities(fill(0.4, qncells))) == 0.0
    qrho = [(ix == 1 ? 1.0 : 0.0) for iy in 1:2 for ix in 1:3]
    @test qperim(PseudoDensities(qrho)) ≈ 2 * phi1 / 7
    q_nonuniform = [0.2 + 0.1 * i for i in 1:qncells]
    qg = Zygote.gradient(x -> qperim(PseudoDensities(x)), q_nonuniform)[1]
    qg_fd = FDM_MANUFACTURABILITY.grad(
        FDM_MANUFACTURABILITY.central_fdm(5, 1),
        x -> qperim(PseudoDensities(x)),
        q_nonuniform,
    )[1]
    @test qg ≈ qg_fd rtol = 1e-6 atol = 1e-9

    # 3D rectilinear mesh: left x-half solid, right x-half void.
    p3 = _manufacturability_3d_problem((2, 2, 2), (1.0, 1.0, 1.0))
    s3 = FEASolver(DirectSolver, p3; xmin=0.0, penalty=PowerPenaltyFun(3.0))
    perim3 = PerimeterFun(s3; eps)
    n3 = getncells(p3)
    @test perim3(PseudoDensities(fill(0.6, n3))) == 0.0
    rho3 = [(i % 2 == 1 ? 1.0 : 0.0) for i in 1:n3]
    @test perim3(PseudoDensities(rho3)) ≈ phi1 / 3
    rho3_nonuniform = [0.1 + 0.08 * i for i in 1:n3]
    g3 = Zygote.gradient(x -> perim3(PseudoDensities(x)), rho3_nonuniform)[1]
    g3_fd = FDM_MANUFACTURABILITY.grad(
        FDM_MANUFACTURABILITY.central_fdm(5, 1),
        x -> perim3(PseudoDensities(x)),
        rho3_nonuniform,
    )[1]
    @test g3 ≈ g3_fd rtol = 1e-6 atol = 1e-9
end

@testset "SymmetricDensityRepresentation" begin
    problem = _manufacturability_2d_problem((4, 2), (1.0, 1.0))
    rep = SymmetricDensityRepresentation(problem; axes=1)
    @test rep isa AbstractDesignRepresentation
    @test design_dimension(rep) == 4
    @test rep.axes == (1,)
    @test occursin("symmetric", sprint(show, MIME("text/plain"), rep))

    x = [0.1, 0.3, 0.5, 0.7]
    rho = rep(x)
    @test rho isa PseudoDensities
    @test rho.x ≈ [0.1, 0.3, 0.3, 0.1, 0.5, 0.7, 0.7, 0.5]
    M = permutedims(reshape(rho.x, 4, 2))
    @test M == reverse(M; dims=2)

    @test rep(PseudoDensities(x)).x == rho.x

    # Zygote gradient of a nonlinear objective matches finite differences.
    fobj = x -> sum(abs2, rep(x))
    g_zyg = Zygote.gradient(fobj, x)[1]
    g_fd = FDM_MANUFACTURABILITY.grad(FDM_MANUFACTURABILITY.central_fdm(5, 1), fobj, x)[1]
    @test g_zyg ≈ g_fd rtol = 1e-6 atol = 1e-9

    # The pullback sums cotangents over each orbit.
    _, pb = ChainRulesCore.rrule(rep, x)
    Δ = collect(1.0:8.0)
    _, dx = pb(Δ)
    @test dx ≈ [Δ[1] + Δ[4], Δ[2] + Δ[3], Δ[5] + Δ[8], Δ[6] + Δ[7]]
    @test pb(ZeroTangent())[2] isa ZeroTangent

    # Four-fold symmetry from combined x and y reflections.
    problem4 = _manufacturability_2d_problem((4, 4), (1.0, 1.0))
    rep4 = SymmetricDensityRepresentation(problem4; axes=(1, 2))
    @test design_dimension(rep4) == 4
    @test rep4.axes == (1, 2)
    x4 = collect(1.0:4.0)
    rho4 = rep4(x4)
    M4 = permutedims(reshape(rho4.x, 4, 4))
    @test M4 == reverse(M4; dims=1)
    @test M4 == reverse(M4; dims=2)
    # Axes given as a non-tuple collection are accepted and normalized.
    rep4vec = SymmetricDensityRepresentation(problem4; axes=[2, 1])
    @test rep4vec.axes == (1, 2)
    @test rep4vec(x4).x == rho4.x

    # Odd cell count along a mirrored axis leaves the middle orbit as a
    # singleton.
    problem_odd = _manufacturability_2d_problem((3, 2), (1.0, 1.0))
    rep_odd = SymmetricDensityRepresentation(problem_odd; axes=(1,))
    @test design_dimension(rep_odd) == 4
    @test rep_odd([0.2, 0.4, 0.6, 0.8]).x ≈ [0.2, 0.4, 0.2, 0.6, 0.8, 0.6]

    # 3D symmetry.
    p3 = _manufacturability_3d_problem((2, 2, 2), (1.0, 1.0, 1.0))
    rep3 = SymmetricDensityRepresentation(p3; axes=(1, 2))
    @test design_dimension(rep3) == 2
    @test all(rep3([0.25, 0.75]).x[1:4] .== 0.25)
    @test all(rep3([0.25, 0.75]).x[5:8] .== 0.75)
    rep3_all = SymmetricDensityRepresentation(p3; axes=(1, 2, 3))
    @test design_dimension(rep3_all) == 1
    @test all(rep3_all([0.4]).x .== 0.4)

    # Domain mask: excluded cell is zeroed and receives zero cotangent.
    mask = trues(8)
    mask[4] = false
    masked_problem = _manufacturability_2d_problem((4, 2), (1.0, 1.0); domain_mask=mask)
    rep_mask = SymmetricDensityRepresentation(masked_problem)
    @test rep_mask.mask == mask
    xm = [0.2, 0.4, 0.6, 0.8]
    @test rep_mask(xm).x ≈ [0.2, 0.4, 0.4, 0.0, 0.6, 0.8, 0.8, 0.6]
    _, pb_mask = ChainRulesCore.rrule(rep_mask, xm)
    _, dx_mask = pb_mask(ones(8))
    @test dx_mask ≈ [1.0, 2.0, 2.0, 2.0]
    @test Zygote.gradient(x -> sum(rep_mask(x)), xm)[1] ≈ dx_mask
    @test rep_mask(PseudoDensities(xm)).x == rep_mask(xm).x

    rep_none = SymmetricDensityRepresentation(problem; mask=falses(8))
    @test all(iszero, rep_none(xm).x)
    @test all(iszero, Zygote.gradient(x -> sum(rep_none(x)), xm)[1])

    # Conversion to element-density representation preserves problem and mask.
    drep = DensityRepresentation(rep_mask)
    @test drep isa DensityRepresentation
    @test drep.problem === masked_problem
    @test drep.mask == rep_mask.mask
    drep_plain = DensityRepresentation(rep)
    @test drep_plain.problem === problem
    @test drep_plain.mask === nothing
    @test_throws ArgumentError DensityRepresentation(
        UnknownManufacturabilityRepresentation()
    )

    # Error branches.
    @test_throws DimensionMismatch SymmetricDensityRepresentation(problem; mask=trues(7))
    @test_throws DimensionMismatch rep(zeros(3))
    @test_throws DimensionMismatch rep(zeros(5))
    @test_throws ArgumentError SymmetricDensityRepresentation(problem; axes=0)
    @test_throws ArgumentError SymmetricDensityRepresentation(problem; axes=3)
    @test_throws ArgumentError SymmetricDensityRepresentation(problem; axes=())
    @test_throws ArgumentError SymmetricDensityRepresentation(problem; axes=(1, 1))
    @test_throws ArgumentError SymmetricDensityRepresentation(problem; axes=(1.5,))
    bad_rep = SymmetricDensityRepresentation(problem; mask=falses(8))
    _, pb_bad = ChainRulesCore.rrule(bad_rep, x)
    @test_throws DimensionMismatch pb_bad(ones(7))

    # A non-mirror-symmetric mesh fails fast.
    lbeam = LBeam(Float64; length=6, height=6, upperslab=3, lowerslab=3, mesh=:lshape)
    @test_throws ArgumentError SymmetricDensityRepresentation(lbeam; axes=(1,))
    @test_throws "mirror-symmetric" SymmetricDensityRepresentation(lbeam; axes=(1,))
end

@testset "Manufacturability diagnostics" begin
    # grayness
    @test grayness([0.0, 0.0, 1.0, 1.0]) == 0.0
    @test grayness(PseudoDensities([1.0, 0.0, 1.0])) == 0.0
    @test grayness(fill(0.5, 4)) ≈ 1.0
    @test grayness(PseudoDensities(fill(0.5, 3))) ≈ 1.0
    @test grayness([0.0, 0.5, 1.0]) ≈ 1 / 3
    @test grayness([-1.0, 0.0, 1.0]; lower=-1.0, upper=1.0) ≈ 1 / 3
    @test grayness(PseudoDensities([0.25, 0.75])) ≈ 0.75
    @test_throws ArgumentError grayness(Float64[])
    @test_throws ArgumentError grayness([0.0, NaN])
    @test_throws ArgumentError grayness([0.0, Inf])
    @test_throws "upper must be greater than lower" grayness(
        [0.0, 1.0]; lower=1.0, upper=1.0
    )
    @test_throws "upper must be greater than lower" grayness(
        [0.0, 1.0]; lower=2.0, upper=1.0
    )
    @test_throws "lower must be finite" grayness([0.0, 1.0]; lower=NaN, upper=1.0)
    @test_throws "upper must be finite" grayness([0.0, 1.0]; lower=0.0, upper=Inf)

    # checkerboard_measure on matrices
    uniform = fill(0.5, 5, 6)
    @test checkerboard_measure(uniform) == 0.0
    checker = [mod(i + j, 2) == 0 ? 1.0 : 0.0 for i in 1:5, j in 1:6]
    @test checkerboard_measure(checker) ≈ 1.0
    @test checkerboard_measure(PseudoDensities(checker)) ≈ 1.0
    smooth = [0.1 * i + 0.05 * j for i in 1:5, j in 1:5]
    @test checkerboard_measure(smooth) < 0.1
    @test checkerboard_measure(checker; tol=1.5) == 0.0
    @test checkerboard_measure(0.05 .* checker; tol=0.1) == 0.0
    @test checkerboard_measure(0.05 .* checker; tol=0.01) ≈ 0.05
    @test_throws "at least 3 rows and 3 columns" checkerboard_measure(zeros(2, 2))
    @test_throws "tol must be nonnegative" checkerboard_measure(uniform; tol=-0.1)
    @test_throws "tol must be finite" checkerboard_measure(uniform; tol=NaN)
    @test_throws "values must all be finite" checkerboard_measure(
        [0.0 0.0 0.0; 0.0 NaN 0.0; 0.0 0.0 0.0]
    )

    # Problem overload on a 2D RectilinearGrid.
    grid = RectilinearGrid((5, 4), (0.5, 0.25))
    problem = ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[((2.5, 0.5), (0.0, -1.0))],
        planestress=true,
    )
    pattern = [mod(i + j, 2) == 0 ? 1.0 : 0.0 for i in 1:4, j in 1:5]
    xpattern = vec(permutedims(pattern))
    @test checkerboard_measure(problem, xpattern) ≈ checkerboard_measure(pattern)
    @test checkerboard_measure(problem, PseudoDensities(xpattern)) ≈
        checkerboard_measure(pattern)
    @test checkerboard_measure(problem, zeros(getncells(problem))) == 0.0
    @test_throws DimensionMismatch checkerboard_measure(problem, zeros(19))
    @test_throws ArgumentError checkerboard_measure(problem, zeros(4, 5))

    # Non-rectilinear and 3D grids fail fast.
    lbeam = LBeam(Float64; length=6, height=6, upperslab=3, lowerslab=3, mesh=:lshape)
    @test_throws ArgumentError checkerboard_measure(lbeam, ones(getncells(lbeam)))
    @test_throws "RectilinearGrid" checkerboard_measure(lbeam, ones(getncells(lbeam)))
    p3 = _manufacturability_3d_problem((2, 2, 2), (1.0, 1.0, 1.0))
    @test_throws ArgumentError checkerboard_measure(p3, ones(getncells(p3)))
    @test_throws "2D RectilinearGrid" checkerboard_measure(p3, ones(getncells(p3)))
end
