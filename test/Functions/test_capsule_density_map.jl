using Test
using TopOpt
using Zygote
using ChainRulesCore
using LinearAlgebra

function feature_test_problem(; nelx=10, nely=4, planestress=true)
    grid = RectilinearGrid((nelx, nely), (1.0, 1.0))
    load_coord = (Float64(nelx), Float64(nely ÷ 2))
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[(load_coord, (0.0, -1.0))],
        planestress=planestress,
    )
end

function feature_test_problem3d(; nels=(4, 2, 2))
    grid = RectilinearGrid(nels, (1.0, 1.0, 1.0))
    load_coord = (4.0, 1.0, 1.0)
    return ElasticityProblem(
        grid,
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
        loads=[(load_coord, (0.0, 0.0, -1.0))],
        planestress=false,
    )
end

function finite_difference_gradient(f, x; h=1e-6)
    g = zeros(length(x))
    for i in eachindex(x)
        xp = copy(x)
        xm = copy(x)
        xp[i] += h
        xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2h)
    end
    return g
end

function nearest_cell(problem, point)
    centroids = TopOpt.getcentroids(problem)
    return argmin([sum(abs2, c .- point) for c in centroids])
end

@testset "CapsuleDensityMap constructor and forward map" begin
    problem = feature_test_problem()
    @test_throws "nfeatures must be" CapsuleDensityMap(
        problem; nfeatures=0, interface_width=0.5
    )
    @test_throws "interface_width must be" CapsuleDensityMap(
        problem; nfeatures=1, interface_width=0.0
    )
    @test_throws "boundary must be" CapsuleDensityMap(
        problem; nfeatures=1, interface_width=0.5, boundary=:bad
    )
    @test_throws "combine must be" CapsuleDensityMap(
        problem; nfeatures=1, interface_width=0.5, combine=:bad
    )
    @test_throws "p must be" CapsuleDensityMap(
        problem; nfeatures=1, interface_width=0.5, p=0.0
    )
    @test_throws "alpha_power must be" CapsuleDensityMap(
        problem; nfeatures=1, interface_width=0.5, alpha_power=0.5
    )
    @test_throws DimensionMismatch CapsuleDensityMap(
        problem; nfeatures=1, interface_width=0.5, mask=falses(3)
    )

    rep = CapsuleDensityMap(problem; nfeatures=1, interface_width=0.5)
    @test design_dimension(rep) == 5
    @test occursin("capsule-to-density map", sprint(show, MIME("text/plain"), rep))

    x = [1.0, 1.5, 9.0, 1.5, 0.8]
    rho = rep(x)
    @test rho isa PseudoDensities
    @test length(rho) == 40
    @test all(0 .<= rho.x .<= 1)
    @test minimum(rho.x) == 0.0
    @test maximum(rho.x) == 1.0
    center = nearest_cell(problem, [5.5, 1.5])
    far = nearest_cell(problem, [5.5, 3.5])
    side = nearest_cell(problem, [5.5, 0.5])
    @test rho.x[center] ≈ 1.0
    @test rho.x[far] == 0.0
    t = 0.3
    quintic = 6 * t^5 - 15 * t^4 + 10 * t^3
    @test rho.x[side] ≈ quintic

    linear = CapsuleDensityMap(problem; nfeatures=1, interface_width=0.5, boundary=:linear)
    @test linear(x).x[side] ≈ t

    @test_throws DimensionMismatch rep(x[1:(end - 1)])
end

@testset "CapsuleDensityMap alpha and gradients" begin
    problem = feature_test_problem()
    rep = CapsuleDensityMap(problem; nfeatures=1, interface_width=0.5)
    x = [2.0, 1.8, 8.0, 2.2, 0.7]
    weights = [0.2 + 0.7 * sin(1.3 * i)^2 for i in 1:40]
    f = z -> dot(weights, rep(z).x)
    g = Zygote.gradient(f, x)[1]
    @test g ≈ finite_difference_gradient(f, x) rtol = 1e-5 atol = 1e-8

    linear = CapsuleDensityMap(problem; nfeatures=1, interface_width=0.5, boundary=:linear)
    fl = z -> dot(weights, linear(z).x)
    @test Zygote.gradient(fl, x)[1] ≈ finite_difference_gradient(fl, x) rtol = 1e-5 atol =
        1e-8

    rep_alpha = CapsuleDensityMap(
        problem; nfeatures=1, interface_width=0.5, alpha=true, alpha_power=2.0
    )
    @test design_dimension(rep_alpha) == 6
    xa = [2.0, 1.8, 8.0, 2.2, 0.7, 0.6]
    @test rep_alpha(xa).x ≈ 0.6^2 .* rep(xa[1:5]).x
    xa_zero = copy(xa)
    xa_zero[6] = 0.0
    @test all(iszero, rep_alpha(xa_zero).x)
    xa_one = copy(xa)
    xa_one[6] = 1.0
    @test rep_alpha(xa_one).x ≈ rep(xa[1:5]).x

    fa = z -> dot(weights, rep_alpha(z).x)
    @test Zygote.gradient(fa, xa)[1] ≈ finite_difference_gradient(fa, xa) rtol = 1e-5 atol =
        1e-8

    _, pb = ChainRulesCore.rrule(rep, x)
    @test pb(ChainRulesCore.ZeroTangent())[2] == zero(x)
    @test_throws DimensionMismatch pb(ones(3))
end

@testset "CapsuleDensityMap overlap combination" begin
    problem = feature_test_problem()
    x2 = [1.0, 1.2, 9.0, 1.2, 0.2, 1.0, 1.8, 9.0, 1.8, 0.2]
    rep_max = CapsuleDensityMap(
        problem; nfeatures=2, interface_width=0.5, combine=:max, p=4
    )
    rep_pn = CapsuleDensityMap(
        problem; nfeatures=2, interface_width=0.5, combine=:pnorm, p=4
    )
    @test design_dimension(rep_max) == 10
    idx = nearest_cell(problem, [5.5, 1.5])
    vmax = rep_max(x2).x[idx]
    vpn = rep_pn(x2).x[idx]
    @test vmax > 0
    @test vpn ≈ 2.0^(1 / 4) * vmax
    @test all(0 .<= rep_pn(x2).x .<= 1)

    weights = [0.1 + 0.5 * sin(0.7 * i)^2 for i in 1:40]
    fpn = z -> dot(weights, rep_pn(z).x)
    @test Zygote.gradient(fpn, x2)[1] ≈ finite_difference_gradient(fpn, x2) rtol = 1e-5 atol =
        1e-8
end

@testset "CapsuleDensityMap mask and bounds" begin
    problem = feature_test_problem()
    x = [1.0, 1.5, 9.0, 1.5, 0.8]
    mask = trues(40)
    mask[1:5] .= false
    rep = CapsuleDensityMap(problem; nfeatures=1, interface_width=0.5, mask=mask)
    rho = rep(x)
    @test all(iszero, rho.x[.!mask])
    masked = CapsuleDensityMap(problem; nfeatures=1, interface_width=0.5, mask=falses(40))
    @test all(iszero, masked(x).x)
    @test all(iszero, Zygote.gradient(z -> sum(masked(z).x), x)[1])

    lower, upper = feature_variable_bounds(rep)
    @test length(lower) == 5
    @test length(upper) == 5
    @test lower[1:2] == rep.box_min
    @test upper[3:4] == rep.box_max
    @test lower[5] == 0.0
    @test upper[5] ≈ norm(rep.box_max .- rep.box_min)

    rep_alpha = CapsuleDensityMap(problem; nfeatures=2, interface_width=0.5, alpha=true)
    lower_a, upper_a = feature_variable_bounds(rep_alpha)
    @test length(lower_a) == 12
    @test lower_a[6] == 0.0 && upper_a[6] == 1.0
    @test lower_a[12] == 0.0 && upper_a[12] == 1.0

    lower_c, upper_c = feature_variable_bounds(
        rep; endpoint_bounds=([0.0, 0.0], [1.0, 2.0]), radius_bounds=(0.1, 0.3)
    )
    @test lower_c[1:2] == [0.0, 0.0]
    @test upper_c[3:4] == [1.0, 2.0]
    @test lower_c[5] == 0.1 && upper_c[5] == 0.3

    @test_throws "lower bound exceeds upper bound" feature_variable_bounds(
        rep; endpoint_bounds=([0.0, 2.0], [1.0, 1.0])
    )
    @test_throws "radius lower bound must be nonnegative" feature_variable_bounds(
        rep; radius_bounds=(-1.0, 1.0)
    )
    @test_throws DimensionMismatch feature_variable_bounds(
        rep; endpoint_bounds=([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    )
    @test_throws "alpha lower bound" feature_variable_bounds(rep; alpha_bounds=(1.0, 0.0))
end

@testset "CapsuleDensityMap 3D and composability" begin
    problem = feature_test_problem()
    solver = FEASolver(
        DirectSolver, problem; xmin=1e-3, penalty=LinearPenaltyFun{Float64}()
    )
    rep = CapsuleDensityMap(problem; nfeatures=1, interface_width=0.5)
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    x = [2.0, 1.8, 8.0, 2.2, 0.7]
    rho = rep(x)
    J = comp(rho)
    V = vol(rho)
    @test isfinite(J) && 0 <= V <= 1
    fcomp = z -> comp(rep(z))
    @test Zygote.gradient(fcomp, x)[1] ≈ finite_difference_gradient(fcomp, x; h=1e-4) rtol =
        1e-4 atol = 1e-7

    p3 = feature_test_problem3d()
    rep3 = CapsuleDensityMap(p3; nfeatures=1, interface_width=0.5, alpha=true)
    @test design_dimension(rep3) == 8
    x3 = [0.5, 0.5, 0.5, 3.5, 0.5, 0.5, 0.6, 0.8]
    rho3 = rep3(x3)
    @test length(rho3) == 16
    @test all(0 .<= rho3.x .<= 1)
    @test maximum(rho3.x) > 0
    weights3 = [0.1 + 0.5 * sin(0.9 * i)^2 for i in 1:16]
    f3 = z -> dot(weights3, rep3(z).x)
    @test Zygote.gradient(f3, x3)[1] ≈ finite_difference_gradient(f3, x3) rtol = 1e-4 atol =
        1e-7
end
