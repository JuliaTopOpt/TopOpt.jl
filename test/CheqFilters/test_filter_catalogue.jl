using TopOpt, LinearAlgebra, SparseArrays, Test, Zygote
using TopOpt.CheqFilters: element_weight_matrix, design_dependent, gradient!

# Brute-force references written directly from the equations of Sigmund (2007),
# "Morphology-based black and white filters for topology optimization", over
# all element pairs (no neighbour search).
function centroids_of(problem)
    grid = problem.ch.dh.grid
    return [sum(grid.nodes[n].x for n in c.nodes) / length(c.nodes) for c in grid.cells]
end
function brute_weights(problem, R, w)
    xc = centroids_of(problem)
    n = length(xc)
    W = zeros(n, n)
    for e in 1:n, i in 1:n
        d = norm(xc[i] - xc[e])
        d <= R * (1 + 1e-12) && (W[e, i] = w(d))
    end
    return W
end
function fd_check(f, x; h=1e-6)
    d = randn(length(x))
    g = Zygote.gradient(f, x)[1]
    fd = (f(x + h * d) - f(x - h * d)) / (2h)
    return abs(dot(g, d) - fd) / max(abs(fd), 1e-12)
end

@testset "Filter catalogue" begin
    problem = HalfMBB((12, 6), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
    n = length(solver.vars)
    v = solver.elementinfo.cellvolumes
    R = 2.5
    x = 0.1 .+ 0.8 .* rand(n)

    @testset "kernel selection" begin
        @test filter_kernel(:two_stage) isa TwoStageKernel
        @test filter_kernel(:cone) isa ConeKernel
        @test filter_kernel(:gaussian) isa GaussianKernel
        @test filter_kernel(:gaussian).σ_ratio ≈ 1 / 3
        @test filter_kernel(:constant) isa ConstantKernel
        @test filter_kernel(:helmholtz) isa HelmholtzKernel
        @test filter_kernel(:pde) isa HelmholtzKernel
        @test filter_kernel(GaussianKernel(0.5)).σ_ratio == 0.5
        @test_throws ArgumentError filter_kernel(:bogus)
        @test_throws ArgumentError GaussianKernel(0.0)
        @test DensityFilterFun(solver; rmin=R).kernel isa TwoStageKernel  # default unchanged
    end

    @testset "density filter matrices match Sigmund (2007) eq. (12)" begin
        for (k, w) in (
            (:cone, d -> R - d),                                # eq. (13)
            (GaussianKernel(0.5), d -> exp(-(d / (R / 2))^2 / 2)),  # eq. (14), σ = R/2
            (:constant, d -> 1.0),                              # eq. (15)
        )
            W = brute_weights(problem, R, w)
            P = (W .* v') ./ sum(W .* v'; dims=2)
            f = DensityFilterFun(solver; rmin=R, kernel=k)
            @test Matrix(f.jacobian) ≈ P atol = 1e-12
            @test f(PseudoDensities(x)).x ≈ P * x
            @test fd_check(z -> sum(abs2, f(PseudoDensities(z)).x), x) < 1e-6
        end
        # the cone filter of the 88-line code: same weights on a uniform mesh
        W88 = brute_weights(problem, 1.5, d -> max(0.0, 1.5 - d))
        f88 = DensityFilterFun(solver; rmin=1.5, kernel=:cone)
        @test Matrix(f88.jacobian) ≈ W88 ./ sum(W88; dims=2)
        # the two-stage filter is wider than the cone filter of the same radius
        @test nnz(sparse(DensityFilterFun(solver; rmin=2.0).jacobian)) >
            nnz(sparse(DensityFilterFun(solver; rmin=2.0, kernel=:cone).jacobian))
    end

    @testset "element_weight_matrix" begin
        W = element_weight_matrix(problem, R, ConeKernel())
        @test Matrix(W) ≈ brute_weights(problem, R, d -> R - d)
        @test all(diag(W) .> 0)
        @test_throws ArgumentError element_weight_matrix(problem, R, TwoStageKernel())
        @test_throws ArgumentError element_weight_matrix(problem, -1.0, ConeKernel())
    end

    @testset "Helmholtz (PDE) filter" begin
        f = DensityFilterFun(solver; rmin=R, kernel=:helmholtz)
        P = f.jacobian
        @test P isa HelmholtzFilterOperator
        @test P.r ≈ R / (2 * sqrt(3))
        @test size(P) == (n, n)
        @test P * ones(n) ≈ ones(n)                 # Neumann BC: constants pass
        @test dot(v, P * x) ≈ dot(v, x)             # volume preserving
        Pm = reduce(hcat, [P * Matrix(1.0I, n, n)[:, j] for j in 1:n])
        @test Diagonal(v) * Pm ≈ (Diagonal(v) * Pm)'  # V P is symmetric
        @test all(Pm .> -1e-12)
        y = randn(n)
        @test P' * y ≈ Pm' * y
        @test P[3, 5] ≈ Pm[3, 5]
        @test fd_check(z -> sum(abs2, f(PseudoDensities(z)).x), x) < 1e-6
        # a larger radius smooths more (the element → node → element projection
        # smooths a little even as r → 0, so P is never the identity)
        var_(z) = sum(abs2, z .- sum(z) / length(z))
        Psmall = DensityFilterFun(solver; rmin=0.5, kernel=:helmholtz).jacobian
        @test var_(P * x) < var_(Psmall * x) < var_(x)
        io = IOBuffer()
        show(io, MIME"text/plain"(), P)
        @test occursin("Helmholtz", String(take!(io)))
    end

    @testset "metadata only for the two-stage kernel" begin
        meta = TopOpt.CheqFilters.FilterMetadata(solver, R, Int)
        @test_throws ArgumentError DensityFilterFun(solver, R; metadata=meta, kernel=:cone)
        @test_throws ArgumentError SensFilterFun(solver, R; metadata=meta, kernel=:cone)
    end

    @testset "sensitivity filter schemes match Sigmund (2007)" begin
        dc = -rand(n)
        Wc = brute_weights(problem, R, d -> R - d)
        H = Wc ./ sum(Wc; dims=2)
        ε = 1e-3
        ref = Dict(
            :plain => H * dc,                                         # eq. (31)
            :sigmund => (H * (x .* dc)) ./ max.(x, ε),                # eq. (16)
            :sigmund_volume => v .* (H * (x .* dc ./ v)) ./ max.(x, ε),  # eq. (17)
            :borrvall => (Wc * (x .* dc)) ./ (Wc * x),                # eq. (30)
        )
        for (scheme, r) in ref
            f = SensFilterFun(solver; rmin=R, kernel=:cone, scheme)
            out = similar(dc)
            gradient!(out, f, dc, x)
            @test out ≈ r
            # the pullback through y = f(ρ) applies the same filter at ρ
            g = Zygote.gradient(z -> dot(f(PseudoDensities(z)).x, dc), x)[1]
            @test g ≈ r
            @test design_dependent(f) == (scheme != :plain)
        end
        # mean filter, eq. (32): constant kernel, plain scheme
        Wk = brute_weights(problem, R, d -> 1.0)
        fm = SensFilterFun(solver; rmin=R, kernel=:constant)
        @test Zygote.gradient(z -> dot(fm(PseudoDensities(z)).x, dc), x)[1] ≈
            (Wk * dc) ./ sum(Wk; dims=2)[:]
        # bilateral, eqs. (33)-(34), σr relative to max|dc|
        σr = 0.5
        Wg = brute_weights(problem, R, d -> exp(-(d / (R / 2))^2 / 2))
        s = maximum(abs, dc)
        A = [
            Wg[e, i] * exp(-((dc[i] - dc[e]) / (σr * s))^2 / 2) * v[i] for
            e in 1:n, i in 1:n
        ]
        fb = SensFilterFun(
            solver; rmin=R, kernel=GaussianKernel(0.5), scheme=:bilateral, σr
        )
        out = similar(dc)
        gradient!(out, fb, dc)
        @test out ≈ (A * dc) ./ sum(A; dims=2)[:]
        # design-dependent schemes need the design
        fs = SensFilterFun(solver; rmin=R, kernel=:cone, scheme=:sigmund)
        @test_throws ArgumentError gradient!(similar(dc), fs, dc)
        @test_throws ArgumentError gradient!(similar(dc), fs, dc, nothing)
        @test_throws ArgumentError SensFilterFun(solver; rmin=R, scheme=:bogus)
        @test_throws ArgumentError SensFilterFun(solver; rmin=R, scheme=:borrvall)  # two-stage
        @test_throws ArgumentError SensFilterFun(
            solver; rmin=R, kernel=:helmholtz, scheme=:bilateral
        )
        @test_throws ArgumentError SensFilterFun(solver; rmin=R, kernel=:cone, ε=0)
        @test_throws ArgumentError SensFilterFun(solver; rmin=R, kernel=:cone, σr=-1)
        # PDE sensitivity filter (Lazarov & Sigmund 2011): sigmund scheme with P
        fh = SensFilterFun(solver; rmin=R, kernel=:helmholtz, scheme=:sigmund)
        Ph = DensityFilterFun(solver; rmin=R, kernel=:helmholtz).jacobian
        out = similar(dc)
        gradient!(out, fh, dc, x)
        @test out ≈ (Ph * (x .* dc)) ./ max.(x, ε)
        # the default is unchanged: two-stage, plain
        f0 = SensFilterFun(solver; rmin=R)
        @test f0.kernel isa TwoStageKernel && f0.scheme === :plain
        out0 = similar(dc)
        @test gradient!(out0, f0, dc) ≈ f0.operator * dc
    end

    @testset "morphology filters, Sigmund (2007) eqs. (18)-(24)" begin
        β = 6.0
        Wk = brute_weights(problem, R, d -> 1.0)
        Ŵ = Wk ./ sum(Wk; dims=2)
        D(z) = log.(Ŵ * exp.(β .* z)) ./ β                 # eq. (18)
        E(z) = 1 .- log.(Ŵ * exp.(β .* (1 .- z))) ./ β     # eq. (19)
        refs = Dict(
            :dilate => D(x),
            :erode => E(x),
            :close => E(D(x)),            # dilation followed by erosion
            :open => D(E(x)),             # erosion followed by dilation
            :close_open => E(D(D(E(x)))), # opening followed by closing
            :open_close => D(E(E(D(x)))), # closing followed by opening
            :open_close_mean => (E(D(x)) .+ D(E(x))) ./ 2,  # eq. (24)
        )
        for (op, r) in refs
            f = MorphologyFilterFun(solver; rmin=R, operation=op, β)
            @test f(PseudoDensities(x)).x ≈ r
            @test fd_check(z -> sum(abs2, f(PseudoDensities(z)).x), x) < 1e-6
        end
        f = MorphologyFilterFun(solver; rmin=R, operation=:dilate, β=1e-4)
        @test f(PseudoDensities(x)).x ≈ Ŵ * x rtol = 1e-4  # β → 0: plain average
        f.β = 500.0
        @test maximum(
            abs.(f(PseudoDensities(x)).x .- [maximum(x[Wk[e, :] .> 0]) for e in 1:n])
        ) < 0.02
        # large β does not overflow
        @test all(
            isfinite, MorphologyFilterFun(solver; rmin=R, β=700.0)(PseudoDensities(x)).x
        )
        @test_throws ArgumentError MorphologyFilterFun(solver; rmin=R, operation=:bogus)
        @test_throws ArgumentError MorphologyFilterFun(solver; rmin=R, β=0.0)
        @test_throws ArgumentError MorphologyFilterFun(solver; rmin=R, kernel=:helmholtz)
    end

    @testset "bilateral density filter, Sigmund (2007) eqs. (26)-(27)" begin
        σr = 0.4
        Wg = brute_weights(problem, R, d -> exp(-(d / (R / 2))^2 / 2))
        A = [Wg[e, i] * exp(-((x[i] - x[e]) / σr)^2 / 2) * v[i] for e in 1:n, i in 1:n]
        f = BilateralDensityFilterFun(solver; rmin=R, σr)
        @test f(PseudoDensities(x)).x ≈ (A * x) ./ sum(A; dims=2)[:]
        @test fd_check(z -> sum(abs2, f(PseudoDensities(z)).x), x) < 1e-6
        # σr → ∞: the plain Gaussian density filter
        fbig = BilateralDensityFilterFun(solver; rmin=R, σr=1e6)
        fg = DensityFilterFun(solver; rmin=R, kernel=GaussianKernel(0.5))
        @test fbig(PseudoDensities(x)).x ≈ fg(PseudoDensities(x)).x
        @test_throws ArgumentError BilateralDensityFilterFun(solver; rmin=R, σr=0)
    end

    @testset "modified Heaviside projection, Sigmund (2007) eq. (29)" begin
        P = ModifiedHeavisideProjectionFun(8.0)
        @test P(0.0) ≈ 0 atol = 1e-15
        @test P(1.0) ≈ 1
        t = 0.3
        @test P(t) ≈ exp(-8 * (1 - t)) - (1 - t) * exp(-8)
        P.β = 2.0
        @test P.e ≈ exp(-2.0)
        @test_throws ArgumentError (P.foo = 1)
        @test P(PseudoDensities([0.0, 1.0])).x ≈ [0.0, 1.0] atol = 1e-15
    end

    @testset "BESO/GESO with the sensitivity filter switches" begin
        p2 = PointLoadCantilever((16, 8), (1.0, 1.0), 1.0, 0.3, 1.0)
        s2 = FEASolver(DirectSolver, p2; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
        comp = ComplianceFun(s2)
        vol = VolumeFun(s2)
        ref = BESO(comp, vol, 0.5, SensFilterFun(s2; rmin=2.0); maxiter=100)(
            ones(length(s2.vars))
        )
        for (k, sc) in (
            (:cone, :plain),
            (:constant, :plain),
            (:helmholtz, :plain),
            (:gaussian, :bilateral),
        )
            filt = SensFilterFun(s2; rmin=2.0, kernel=k, scheme=sc)
            r = BESO(comp, vol, 0.5, filt; maxiter=100)(ones(length(s2.vars)))
            @test isfinite(r.objval)
            # decaying kernels give a design close to the default filter's; the mean
            # filter (constant kernel) can disconnect the load path on this coarse mesh
            k === :constant || @test r.objval < 1.5 * ref.objval
        end
        # binary designs: density-weighted schemes divide void sensitivities by ε
        for sc in (:sigmund, :sigmund_volume, :borrvall)
            filt = SensFilterFun(s2; rmin=2.0, kernel=:cone, scheme=sc)
            @test_throws ArgumentError BESO(comp, vol, 0.5, filt)
            @test_throws ArgumentError GESO(comp, vol, 0.5, filt)
        end
    end

    @testset "operators, displays and positional constructors" begin
        P = DensityFilterFun(solver; rmin=R, kernel=:helmholtz).jacobian
        @test (P')' === P
        @test parent(P') === P
        @test size(P', 1) == n
        @test eltype(P') == Float64
        @test occursin("Helmholtz", sprint(show, P))
        Pm = Matrix(P)
        @test Pm ≈ reduce(hcat, [P * Matrix(1.0I, n, n)[:, j] for j in 1:n])
        @test Matrix(P') ≈ Pm'

        for f in (
            MorphologyFilterFun(solver; rmin=R, operation=:close, β=2.0),
            BilateralDensityFilterFun(solver; rmin=R, σr=0.5),
        )
            @test TopOpt.Nonconvex.NonconvexCore.getdim(f) == n
            io = IOBuffer()
            show(io, MIME"text/plain"(), f)
            @test occursin("filter", String(take!(io)))
        end

        @test_throws ArgumentError filter_kernel(3)

        # positional constructors keep their pre-switch meaning (two-stage, :plain)
        df = DensityFilterFun(solver; rmin=R)
        df3 = DensityFilterFun(df.metadata, df.rmin, df.jacobian)
        @test df3.kernel isa TwoStageKernel
        @test df3(PseudoDensities(x)).x ≈ df(PseudoDensities(x)).x
        sf = SensFilterFun(solver; rmin=R)
        sf6 = SensFilterFun(
            sf.elementinfo,
            sf.metadata,
            sf.rmin,
            sf.nodal_grad,
            sf.cell_weights,
            sf.operator,
        )
        @test sf6.kernel isa TwoStageKernel && sf6.scheme === :plain
        dy = randn(n)
        @test gradient!(similar(dy), sf6, dy) ≈ gradient!(similar(dy), sf, dy)

        # metadata without a cached operator builds the two-stage matrix
        meta = TopOpt.CheqFilters.FilterMetadata(solver, R, Int)
        dfm = DensityFilterFun(solver; rmin=R, metadata=meta)
        @test dfm(PseudoDensities(x)).x ≈ df(PseudoDensities(x)).x
    end
end
