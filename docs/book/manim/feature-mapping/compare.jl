# The same cantilever optimized with four design representations of TopOpt.jl:
# element densities (SIMP), the level-set boundary evolution, capsule features
# and moving morphable components. 80 × 40 unit plane-stress elements, E = 1,
# ν = 0.3, clamped left edge, unit downward load at the middle of the right
# edge, volume fraction 0.4. Every design is scored by the compliance of its
# black-and-white version (cells with density > 0.5 are solid, the rest get
# 1e-6), so that the gray band of each representation does not count.
#
# Usage: julia --project=docs/tutorials compare.jl OUTDIR
using TopOpt, Zygote, LinearAlgebra, Printf
const LS = TopOpt.LevelSet
const OL = TopOpt.OpenLSTO

out = ARGS[1]
mkpath(out)
const NX, NY, V = 80, 40, 0.4
const N = NX * NY

problem = ElasticityProblem(
    RectilinearGrid((NX, NY), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads=[((Float64(NX), NY / 2), (0.0, -1.0))],
    planestress=true,
)
linsolver = FEASolver(DirectSolver, problem; xmin=1e-6, penalty=LinearPenaltyFun{Float64}())
comp_lin = ComplianceFun(linsolver)
vol = VolumeFun(linsolver)
bw(ρ) = PseudoDensities(Float64.(ρ .> 0.5))
gray(ρ) = count(r -> 0.1 < r < 0.9, ρ) / length(ρ)
img(ρ) = join((@sprintf("%.4f", ρ[i + (j - 1) * NX]) for j in NY:-1:1 for i in 1:NX), " ")

results = []
function report!(name, nvars, iters, t, ρ)
    c = comp_lin(bw(ρ))
    push!(results, (; name, nvars, iters, t, c, v=vol(bw(ρ)), g=gray(ρ), ρ))
    @printf(
        "%-10s vars %5d  iters %4d  time %6.1f s  black-and-white compliance %.2f  volume %.3f  gray %.1f%%\n",
        name,
        nvars,
        iters,
        t,
        c,
        vol(bw(ρ)),
        100 * gray(ρ)
    )
end

function mma(obj, con, lo, hi, x0; maxiter, s_init=0.5)
    m = Model(obj)
    addvar!(m, lo, hi)
    add_ineq_constraint!(m, con)
    opts = MMAOptions(; maxiter, s_init, tol=Tolerance(; kkt=1e-5, f=1e-6), verbose=false)
    t = @elapsed r = optimize(m, MMA87(), x0; options=opts)
    return r, t
end

# 1. Element densities: SIMP p = 3 with a density filter of radius 2.
simp = FEASolver(DirectSolver, problem; xmin=1e-6, penalty=PowerPenaltyFun(3.0))
comp_simp = ComplianceFun(simp)
filt = DensityFilterFun(simp; rmin=2.0)
r, t = mma(
    x -> comp_simp(filt(PseudoDensities(x))),
    x -> vol(filt(PseudoDensities(x))) - V,
    zeros(N),
    ones(N),
    fill(V, N);
    maxiter=300,
)
report!("density", N, r.iter, t, filt(PseudoDensities(r.minimizer)).x)

# 2. Level set: boundary evolution from 14 seed holes.
holes = [
    OL.LevelSetHole(x, y, 3) for (x, y) in
    [[(x, 8) for x in 8:16:72]; [(x, 20) for x in 16:16:64]; [(x, 32) for x in 8:16:72]]
]
t = @elapsed lsr = LS.compliance_minimization(
    problem; holes, max_area=V, max_iterations=300, verbose=false
)
report!(
    "level set",
    (NX + 1) * (NY + 1),
    length(lsr.objectives),
    t,
    LS.to_ferrite_cells(problem, LS.area_fractions(lsr)),
)

# 3. Capsules: three capsules from the start design of the feature-mapping tutorial.
pill = CapsuleDensityMap(problem; nfeatures=3, interface_width=1.0, combine=:pnorm, p=4)
plo, phi = feature_variable_bounds(pill; radius_bounds=(1.0, 8.0))
xp0 = [4.0, 6, 76, 6, 4, 4, 34, 76, 34, 4, 4, 6, 76, 34, 3]
r, t = mma(
    x -> comp_lin(pill(x)), x -> vol(pill(x)) - V, plo, phi, xp0; maxiter=200, s_init=0.05
)
report!("capsules", length(xp0), r.iter, t, pill(r.minimizer).x)
open(
    io -> println(io, join(r.minimizer, " ")), joinpath(out, "compare_capsules_x.txt"), "w"
)

# 4. Moving morphable components: 16 components in crossing pairs.
mmc = MorphableComponentDensityMap(problem; ncomponents=16)
mlo, mhi = feature_variable_bounds(mmc)
xm0 = initial_components(
    mmc; grid=(4, 2), half_length=16.0, half_width=2.0, angle=asin(0.7)
)
r, t = mma(
    x -> comp_lin(mmc(x)), x -> vol(mmc(x)) - V, mlo, mhi, xm0; maxiter=300, s_init=0.05
)
report!("MMC", length(xm0), r.iter, t, mmc(r.minimizer).x)
open(io -> println(io, join(r.minimizer, " ")), joinpath(out, "compare_mmc_x.txt"), "w")

open(joinpath(out, "compare.txt"), "w") do io
    println(io, "# name|variables|iterations|seconds|bw_compliance|bw_volume|gray_fraction")
    for s in results
        @printf(
            io,
            "%s|%d|%d|%.1f|%.4f|%.4f|%.4f\n",
            s.name,
            s.nvars,
            s.iters,
            s.t,
            s.c,
            s.v,
            s.g
        )
    end
end
open(joinpath(out, "compare_rho.txt"), "w") do io
    return foreach(s -> println(io, img(s.ρ)), results)
end
