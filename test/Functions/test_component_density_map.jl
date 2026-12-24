using Test
using TopOpt
using Zygote
using LinearAlgebra

function mmc_test_problem(; nelx=20, nely=10, h=0.1)
    return ElasticityProblem(
        RectilinearGrid((nelx, nely), (h, h)),
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[((nelx * h, nely * h / 2), (0.0, -1.0))],
        planestress=true,
    )
end

function mmc_fd_directional(f, x, v; h=1e-6)
    return (f(x .+ h .* v) - f(x .- h .* v)) / (2h)
end

@testset "MorphableComponentDensityMap" begin
    problem = mmc_test_problem()
    rep = MorphableComponentDensityMap(problem; ncomponents=2)
    @test design_dimension(rep) == 12
    @test occursin("moving morphable components", sprint(show, MIME"text/plain"(), rep))

    @testset "TDF of one component" begin
        # a horizontal bar centred at (1, 0.5), half-length 0.6, half-width 0.2
        d = [1.0, 0.5, 0.6, 0.2, 0.2, 0.0]
        x = [d; [0.5, 0.5, 0.1, 0.1, 0.1, 0.0]]
        Φ = component_tdfs(rep, x)
        nodes = rep.nodes
        n_center = argmin(vec(sum(abs2, nodes .- [1.0, 0.5]; dims=1)))
        @test Φ[n_center, 1] ≈ 1
        # on the long axis at x' = 0.3: φ = 1 - 0.3 / 0.6
        n_axis = argmin(vec(sum(abs2, nodes .- [1.3, 0.5]; dims=1)))
        @test Φ[n_axis, 1] ≈ 0.5 atol = 1e-12
        # on the end point of the long axis the TDF is zero
        n_end = argmin(vec(sum(abs2, nodes .- [1.6, 0.5]; dims=1)))
        @test abs(Φ[n_end, 1]) < 1e-12
        # far away it is negative
        n_far = argmin(vec(sum(abs2, nodes .- [0.0, 0.0]; dims=1)))
        @test Φ[n_far, 1] < 0
        # rotating by π leaves a symmetric bar unchanged
        xr = copy(x)
        xr[6] = π
        @test component_tdfs(rep, xr)[:, 1] ≈ Φ[:, 1]
    end

    @testset "linear half-width variation" begin
        # vertical half-width at x' = ±L equals t1 and t2: the point (x0 + L', y0 + t)
        # just inside the narrow end lies outside the bar near the wide end and vice versa
        x = [1.0, 0.5, 0.8, 0.1, 0.3, 0.0, 0.5, 0.5, 0.1, 0.1, 0.1, 0.0]
        Φ = component_tdfs(rep, x)
        n_wide = argmin(vec(sum(abs2, rep.nodes .- [1.5, 0.7]; dims=1)))
        n_narrow = argmin(vec(sum(abs2, rep.nodes .- [0.5, 0.7]; dims=1)))
        @test Φ[n_wide, 1] > 0
        @test Φ[n_narrow, 1] < 0
    end

    @testset "densities, Heaviside and combination" begin
        x = [1.0, 0.5, 0.6, 0.2, 0.2, 0.0, 1.0, 0.5, 0.2, 0.45, 0.45, π / 2]
        ρ = rep(x)
        @test ρ isa PseudoDensities
        @test length(ρ.x) == 200
        @test all(rep.void_density - 1e-12 .<= ρ.x .<= 1 + 1e-12)
        @test maximum(ρ.x) ≈ 1
        @test minimum(ρ.x) ≈ rep.void_density
        # KS is an upper bound of the maximum, within log(n)/λ
        Φ = component_tdfs(rep, x)
        φ = nodal_tdf(rep, x)
        @test all(φ .>= vec(maximum(Φ; dims=2)) .- 1e-12)
        @test all(φ .<= vec(maximum(Φ; dims=2)) .+ log(2) / rep.lambda .+ 1e-12)
        # plain maximum
        repmax = MorphableComponentDensityMap(problem; ncomponents=2, lambda=Inf)
        @test nodal_tdf(repmax, x) ≈ vec(maximum(Φ; dims=2))
        # voids are the complement of the union of the components
        repv = MorphableComponentDensityMap(problem; ncomponents=2, void=true)
        @test nodal_tdf(repv, x) ≈ -φ
        @test occursin("voids", sprint(show, MIME"text/plain"(), repv))
        # element densities are averages of the nodal Heaviside values
        e = 1
        nds = rep.cellnodes[e]
        H(v) =
            if v > rep.interface_width
                1.0
            elseif v < -rep.interface_width
                rep.void_density
            else
                3 * (1 - rep.void_density) / 4 *
                (v / rep.interface_width - v^3 / (3 * rep.interface_width^3)) +
                (1 + rep.void_density) / 2
            end
        @test ρ.x[e] ≈ sum(H(φ[k]) for k in nds) / 4
    end

    @testset "mask" begin
        mask = trues(200)
        mask[1:10] .= false
        repm = MorphableComponentDensityMap(problem; ncomponents=2, mask=mask)
        x = [1.0, 0.5, 2.0, 0.6, 0.6, 0.0, 0.5, 0.5, 0.1, 0.1, 0.1, 0.0]
        ρ = repm(x)
        @test all(iszero, ρ.x[1:10])
        g = Zygote.gradient(x -> sum(abs2, repm(x).x[1:10]), x)[1]
        @test g === nothing || all(iszero, g)
    end

    @testset "bounds" begin
        lo, hi = feature_variable_bounds(rep)
        @test length(lo) == length(hi) == 12
        @test lo[1:2] ≈ [0.0, 0.0] && hi[1:2] ≈ [2.0, 1.0]
        @test lo[3] ≈ 0.1 && hi[3] ≈ hypot(2, 1) / 2
        @test lo[4] ≈ 0.01 && hi[4] ≈ 0.5
        @test lo[6] ≈ -π && hi[6] ≈ π
        @test lo[7:12] == lo[1:6]
        lo2, hi2 = feature_variable_bounds(rep; thickness_bounds=(0.02, 0.1))
        @test lo2[[4, 5, 10, 11]] == fill(0.02, 4)
        @test_throws ArgumentError feature_variable_bounds(rep; length_bounds=(0.0, 1.0))
        @test_throws ArgumentError feature_variable_bounds(rep; angle_bounds=(1.0, -1.0))
    end

    @testset "argument checks" begin
        @test_throws ArgumentError MorphableComponentDensityMap(problem; ncomponents=0)
        @test_throws ArgumentError MorphableComponentDensityMap(problem; ncomponents=1, p=1)
        @test_throws ArgumentError MorphableComponentDensityMap(
            problem; ncomponents=1, interface_width=0
        )
        @test_throws ArgumentError MorphableComponentDensityMap(
            problem; ncomponents=1, void_density=1
        )
        @test_throws ArgumentError MorphableComponentDensityMap(
            problem; ncomponents=1, lambda=-1
        )
        @test_throws DimensionMismatch MorphableComponentDensityMap(
            problem; ncomponents=1, mask=trues(3)
        )
        @test_throws DimensionMismatch rep(zeros(5))
        @test_throws DimensionMismatch initial_components(
            rep; grid=(1, 1, 1), half_length=0.2, half_width=0.1, angle=0.3
        )
        @test_throws ArgumentError initial_components(
            rep; grid=(2, 1), half_length=0.2, half_width=0.1, angle=0.3
        )
    end

    @testset "initial_components (2D)" begin
        x0 = initial_components(
            rep; grid=(1, 1), half_length=0.4, half_width=0.05, angle=0.5
        )
        @test x0 ≈ [1.0, 0.5, 0.4, 0.05, 0.05, 0.5, 1.0, 0.5, 0.4, 0.05, 0.05, -0.5]
        r16 = MorphableComponentDensityMap(problem; ncomponents=16)
        x16 = initial_components(
            r16; grid=(4, 2), half_length=0.4, half_width=0.05, angle=0.5
        )
        @test length(x16) == 96
        @test sort(unique(x16[1:6:end])) ≈ [0.25, 0.75, 1.25, 1.75]
        @test sort(unique(x16[2:6:end])) ≈ [0.25, 0.75]
        @test DensityRepresentation(r16) isa DensityRepresentation
    end

    @testset "gradients through compliance and volume" begin
        solver = FEASolver(
            DirectSolver, problem; xmin=1e-6, penalty=LinearPenaltyFun{Float64}()
        )
        comp = ComplianceFun(solver)
        vol = VolumeFun(solver)
        x = [0.9, 0.55, 0.95, 0.12, 0.17, 0.25, 1.1, 0.45, 0.9, 0.15, 0.11, -0.3]
        v = normalize([0.3, -0.7, 0.2, 0.5, -0.4, 0.9, -0.2, 0.6, -0.5, 0.3, 0.8, -0.1])
        for r in (
            rep,
            MorphableComponentDensityMap(problem; ncomponents=2, void=true),
            MorphableComponentDensityMap(
                problem; ncomponents=2, p=4, lambda=20, interface_width=0.3
            ),
        )
            for f in (x -> comp(r(x)), x -> vol(r(x)), x -> sum(r(x).x .^ 2))
                g = Zygote.gradient(f, x)[1]
                fd = mmc_fd_directional(f, x, v)
                @test dot(g, v) ≈ fd rtol = 1e-4
            end
        end
        # the component centre lies on a node: the TDF is not differentiable
        # there, and the gradient must stay finite
        xc = [1.0, 0.5, 0.6, 0.2, 0.2, 0.0, 0.5, 0.5, 0.3, 0.1, 0.1, 0.0]
        g = Zygote.gradient(x -> comp(rep(x)), xc)[1]
        @test all(isfinite, g)
    end

    @testset "3D components" begin
        p3 = ElasticityProblem(
            RectilinearGrid((8, 4, 4), (0.25, 0.25, 0.25)),
            1.0,
            0.3;
            supports=[(x -> abs(x[1]) <= 1e-9, 1:3)],
            loads=[((2.0, 0.5, 0.5), (0.0, 0.0, -1.0))],
        )
        r3 = MorphableComponentDensityMap(p3; ncomponents=4)
        @test r3.dim == 3
        @test design_dimension(r3) == 36
        @test occursin("3D", sprint(show, MIME"text/plain"(), r3))
        lo, hi = feature_variable_bounds(r3)
        @test length(lo) == 36
        @test lo[1:3] ≈ [0, 0, 0] && hi[1:3] ≈ [2, 1, 1]
        @test lo[7:9] ≈ fill(-π, 3)
        x3 = initial_components(
            r3; grid=(1, 1, 1), half_length=0.6, half_width=0.15, angle=0.4
        )
        @test length(x3) == 36
        @test x3[1:3] ≈ [1.0, 0.5, 0.5]
        # an axis-aligned box: TDF 1 at the centre, 0 at the end of each axis
        d = [1.0, 0.5, 0.5, 0.75, 0.25, 0.5, 0.0, 0.0, 0.0]
        xa = [d; d; d; d]
        Φ = component_tdfs(r3, xa)
        node(pt) = argmin(vec(sum(abs2, r3.nodes .- pt; dims=1)))
        @test Φ[node([1.0, 0.5, 0.5]), 1] ≈ 1
        @test abs(Φ[node([1.75, 0.5, 0.5]), 1]) < 1e-12
        @test abs(Φ[node([1.0, 0.75, 0.5]), 1]) < 1e-12
        @test abs(Φ[node([1.0, 0.5, 1.0]), 1]) < 1e-12
        # γ = π/2 swaps the x' and y' axes: the half-length now lies along y
        dr = [1.0, 0.5, 0.5, 0.5, 0.25, 0.5, 0.0, 0.0, π / 2]
        Φr = component_tdfs(r3, [dr; dr; dr; dr])
        @test abs(Φr[node([1.0, 1.0, 0.5]), 1]) < 1e-12
        @test Φr[node([1.5, 0.5, 0.5]), 1] < 0
        ρ = r3(x3)
        @test length(ρ.x) == 128
        @test all(r3.void_density - 1e-12 .<= ρ.x .<= 1 + 1e-12)
        solver = FEASolver(DirectSolver, p3; xmin=1e-6, penalty=LinearPenaltyFun{Float64}())
        comp = ComplianceFun(solver)
        v = normalize(collect(range(-1, 1; length=36)) .+ 0.3 .* sin.(1:36))
        for r in (r3, MorphableComponentDensityMap(p3; ncomponents=4, void=true))
            f = x -> comp(r(x))
            g = Zygote.gradient(f, x3)[1]
            @test dot(g, v) ≈ mmc_fd_directional(f, x3, v) rtol = 1e-4
        end
    end
end
