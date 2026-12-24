# Computes the data for the 3D moving-morphable-components figure with
# TopOpt.jl's MorphableComponentDensityMap, using the MBB beam of the MMC3d code
# (Du et al. 2022, Sect. 4.2): one quarter of the beam, a 3 × 0.5 × 1 domain
# with 60 × 10 × 20 eight-node bricks, E = 1, ν = 0.3, symmetry planes x = 0
# and y = 0.5, the corner node (3, 0, 0) pinned, a downward load of 1/4 at the
# node (0, 0.5, 1), volume fraction 0.25, 24 initial components in groups of
# four at the centres of a 3 × 1 × 2 grid with L1 = 0.7, L2 = L3 = 0.08 and
# angles ±atan(1/2), p = 6, λ = 100, ε = 0.2, linear (ersatz) material law.
#
# Usage: julia --project=docs/tutorials mmc3d_run.jl OUTDIR
using TopOpt, Zygote, LinearAlgebra, Printf

out = ARGS[1]
mkpath(out)
const NX, NY, NZ, H = 60, 10, 20, 0.05
const V = 0.25
near(a, b) = abs(a - b) <= 1e-9

problem = ElasticityProblem(
    RectilinearGrid((NX, NY, NZ), (H, H, H)),
    1.0,
    0.3;
    supports=[
        (x -> near(x[1], 0.0), 1:1),                                      # symmetry x = 0
        (x -> near(x[2], NY * H), 2:2),                                   # symmetry y = 0.5
        (x -> near(x[1], NX * H) && near(x[2], 0.0) && near(x[3], 0.0), 1:3),  # pin
    ],
    loads=[((0.0, NY * H, NZ * H), (0.0, 0.0, -0.25))],
)
let c = getcentroids(problem)  # the element order assumed by the figure script
    @assert c[2][1] > c[1][1] && c[NX + 1][2] > c[1][2] && c[NX * NY + 1][3] > c[1][3]
end
solver = FEASolver(DirectSolver, problem; xmin=1e-6, penalty=LinearPenaltyFun{Float64}())
comp = ComplianceFun(solver)
vol = VolumeFun(solver)

rep = MorphableComponentDensityMap(
    problem; ncomponents=24, p=6, lambda=100, interface_width=0.2
)
x0 = initial_components(
    rep; grid=(3, 1, 2), half_length=0.7, half_width=0.08, angle=atan(0.5)
)
x0[7:9:end] .= atan(0.5)  # α of the MMC3d start design

xs = Vector{Vector{Float64}}()
obj = x -> begin
    Zygote.ignore_derivatives(() -> push!(xs, copy(x)))
    comp(rep(x))
end
m = Model(obj)
addvar!(m, feature_variable_bounds(rep)...)
add_ineq_constraint!(m, x -> vol(rep(x)) - V)
opts = MMAOptions(;
    maxiter=300, s_init=0.05, tol=Tolerance(; kkt=1e-5, f=1e-6), verbose=false
)
t = @elapsed r = optimize(m, MMA87(), x0; options=opts)
xs = [xs[k] for k in eachindex(xs) if k == 1 || xs[k] != xs[k - 1]]
xs[end] == r.minimizer || push!(xs, copy(r.minimizer))

open(joinpath(out, "mmc3d_hist.txt"), "w") do io
    println(io, "# k compliance volume")
    for (k, x) in enumerate(xs)
        ρ = rep(x)
        @printf(io, "%d %.6f %.6f\n", k - 1, comp(ρ), vol(ρ))
    end
end
open(joinpath(out, "mmc3d_x.txt"), "w") do io
    return foreach(x -> println(io, join(x, " ")), (xs[1], xs[end]))
end
# Element densities of the start and final designs, element e = i + (j-1) NX +
# (k-1) NX NY with i along x, j along y, k along z.
open(joinpath(out, "mmc3d_rho.txt"), "w") do io
    for x in (xs[1], xs[end])
        println(io, join((@sprintf("%.3f", v) for v in rep(x).x), " "))
    end
end
ρ = rep(r.minimizer)
@printf(
    "mmc3d: %d iterations, %.0f s, compliance %.3f, volume %.4f\n",
    length(xs) - 1,
    t,
    comp(ρ),
    vol(ρ)
)
