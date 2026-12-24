# Computes the data for the moving-morphable-components figures of the
# feature-mapping part with TopOpt.jl's MorphableComponentDensityMap, using the cantilever
# benchmark of the MMC2d code (Du et al. 2022): a 2 × 1 domain with 200 × 100
# plane-stress elements, E = 1, ν = 0.3, clamped left edge, unit downward load
# at the middle of the right edge, volume fraction 0.4, 16 initial components
# in crossing pairs, p = 6, λ = 100, ε = 0.2, linear (ersatz) material law.
#
# Usage: julia --project=docs/tutorials mmc_run.jl OUTDIR
using TopOpt, Zygote, LinearAlgebra, Printf

out = ARGS[1]
mkpath(out)
const NX, NY, H = 200, 100, 0.01
const V = 0.4

problem = ElasticityProblem(
    RectilinearGrid((NX, NY), (H, H)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads=[((NX * H, NY * H / 2), (0.0, -1.0))],
    planestress=true,
)
solver = FEASolver(DirectSolver, problem; xmin=1e-6, penalty=LinearPenaltyFun{Float64}())
comp = ComplianceFun(solver)
vol = VolumeFun(solver)

writevec(name, v) = open(io -> println(io, join(v, " ")), joinpath(out, name), "w")
# Densities in image order: one line per design, rows from the top.
img(ρ) = join((@sprintf("%.4f", ρ[i + (j - 1) * NX]) for j in NY:-1:1 for i in 1:NX), " ")

function run(rep, x0; maxiter, s_init, name)
    xs = Vector{Vector{Float64}}()
    obj = x -> begin
        Zygote.ignore_derivatives(() -> push!(xs, copy(x)))
        comp(rep(x))
    end
    m = Model(obj)
    lo, hi = feature_variable_bounds(rep)
    addvar!(m, lo, hi)
    add_ineq_constraint!(m, x -> vol(rep(x)) - V)
    opts = MMAOptions(; maxiter, s_init, tol=Tolerance(; kkt=1e-5, f=1e-6), verbose=false)
    t = @elapsed r = optimize(m, MMA87(), x0; options=opts)
    xs = [xs[k] for k in eachindex(xs) if k == 1 || xs[k] != xs[k - 1]]
    xs[end] == r.minimizer || push!(xs, copy(r.minimizer))
    open(joinpath(out, "$(name)_hist.txt"), "w") do io
        println(io, "# k compliance volume")
        for (k, x) in enumerate(xs)
            ρ = rep(x)
            @printf(io, "%d %.6f %.6f\n", k - 1, comp(ρ), vol(ρ))
        end
    end
    open(joinpath(out, "$(name)_x.txt"), "w") do io
        return foreach(x -> println(io, join(x, " ")), xs)
    end
    ρ = rep(r.minimizer)
    @printf(
        "%s: %d iterations, %.0f s, compliance %.3f, volume %.4f\n",
        name,
        length(xs) - 1,
        t,
        comp(ρ),
        vol(ρ)
    )
    return xs
end

# 1. Components (MMC2d benchmark).
rep = MorphableComponentDensityMap(
    problem; ncomponents=16, p=6, lambda=100, interface_width=0.2
)
x0 = initial_components(rep; grid=(4, 2), half_length=0.4, half_width=0.05, angle=asin(0.7))
xs = run(
    rep, x0; maxiter=300, s_init=parse(Float64, get(ENV, "S_INIT", "0.05")), name="mmc"
)
open(joinpath(out, "mmc_rho.txt"), "w") do io
    for k in unique([1, 11, 31, length(xs)])
        k <= length(xs) && println(io, k - 1, " ", img(rep(xs[k]).x))
    end
end

# 2. Voids: 4 × 2 elliptic holes, each a pair of crossing components.
repv = MorphableComponentDensityMap(
    problem; ncomponents=16, void=true, p=6, lambda=100, interface_width=0.2
)
xv0 = initial_components(repv; grid=(4, 2), half_length=0.2, half_width=0.08, angle=π / 4)
xsv = run(
    repv, xv0; maxiter=300, s_init=parse(Float64, get(ENV, "S_INIT", "0.05")), name="mmv"
)
open(joinpath(out, "mmv_rho.txt"), "w") do io
    for k in unique([1, 11, 31, length(xsv)])
        k <= length(xsv) && println(io, k - 1, " ", img(repv(xsv[k]).x))
    end
end
