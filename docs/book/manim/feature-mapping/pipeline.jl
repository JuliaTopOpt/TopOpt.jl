# Computes the data for the "from design variables to densities" figure and
# animation of the feature-mapping part: for each design representation of
# TopOpt.jl, its design variables, the intermediate field it builds and the
# element densities it returns, on a 40 × 20 mesh of unit plane-stress cells.
#
#   density:   element variables x (a noisy copy of the MMC layout below) →
#              density filter (rmin = 2) → sigmoid projection (β = 12)
#   level set: nodal signed distances φ (from three seed holes) → area fractions
#              (SignedDistanceDensityMap)
#   capsules:  end points and radius of three capsules → signed distance to the
#              union of the capsules at the centroids → CapsuleDensityMap
#   MMC:       [x0, y0, L, t1, t2, θ] of four components → K-S union of the
#              TDFs at the nodes → MorphableComponentDensityMap
#
# and, for the animation, the MMC densities while the four components move
# from one design to another.
#
# Usage: julia --project=docs/tutorials pipeline.jl OUTDIR
using TopOpt, Printf
using TopOpt.LevelSet: SignedDistanceDensityMap, initial_signed_distance

out = ARGS[1]
mkpath(out)
const NX, NY = 40, 20

problem = ElasticityProblem(
    RectilinearGrid((NX, NY), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads=[((Float64(NX), NY / 2), (0.0, -1.0))],
    planestress=true,
)
let c = getcentroids(problem)  # element order assumed below: x fastest
    @assert c[2][1] > c[1][1] && c[NX + 1][2] > c[1][2]
end

# [x0, y0, L, t1, t2, θ] of the four components used in items 1, 4 and 5.
#! format: off
const XM = [
    20.0, 15.5, 19.0, 1.6, 1.2, 0.08,
    20.0, 4.5, 19.0, 1.6, 1.2, -0.08,
    13.0, 10.0, 7.5, 1.2, 1.2, 1.05,
    28.0, 10.0, 7.5, 1.2, 1.2, -1.05,
]
#! format: on
fmt(v) = join((@sprintf("%.4f", a) for a in v), " ")
# Element values (x fastest) as image rows from the top; nodal values likewise.
cells(v) = [v[i + (j - 1) * NX] for j in NY:-1:1 for i in 1:NX]
nodes(v) = [v[i + (j - 1) * (NX + 1)] for j in (NY + 1):-1:1 for i in 1:(NX + 1)]

open(joinpath(out, "pipeline.txt"), "w") do io
    # 1. Element densities: the MMC layout of item 4 plus deterministic noise.
    solver = FEASolver(DirectSolver, problem; xmin=1e-6)
    filt = DensityFilterFun(solver; rmin=2.0)
    proj = SigmoidProjectionFun(12.0)
    base = MorphableComponentDensityMap(problem; ncomponents=4)(XM).x
    seed = UInt64(12345)
    x = map(base) do b
        seed = seed * 6364136223846793005 + 1442695040888963407
        u = (seed >> 40) / 2.0^24
        return clamp(0.15 + 0.7 * b + 0.7 * (u - 0.5), 0.0, 1.0)
    end
    ρf = filt(PseudoDensities(x)).x
    ρp = proj(ρf)
    println(io, "density_x ", fmt(cells(x)))
    println(io, "density_filtered ", fmt(cells(ρf)))
    println(io, "density_rho ", fmt(cells(ρp)))

    # 2. Level set: nodal signed distances from three seed holes.
    ls = SignedDistanceDensityMap(problem)
    φ = initial_signed_distance(
        ls, [(10.0, 10.0, 4.0), (22.0, 7.0, 3.5), (30.0, 13.0, 4.5)]
    )
    println(io, "levelset_phi ", fmt(nodes(φ)))
    println(io, "levelset_rho ", fmt(cells(ls(φ).x)))

    # 3. Capsules: [x1, y1, x2, y2, r] per capsule.
    xc = [3.0, 4, 37, 10, 2.5, 3, 16, 37, 10, 2.5, 12, 4, 24, 16, 1.8]
    caps = CapsuleDensityMap(problem; nfeatures=3, interface_width=1.0)
    dist = map(getcentroids(problem)) do c
        minimum(1:3) do f
            p1, p2, r = xc[(5f - 4):(5f - 3)], xc[(5f - 2):(5f - 1)], xc[5f]
            v = p2 - p1
            t = clamp((c - p1)'v / (v'v), 0, 1)
            return hypot((c - p1 - t * v)...) - r
        end
    end
    println(io, "capsule_x ", fmt(xc))
    println(io, "capsule_dist ", fmt(cells(dist)))
    println(io, "capsule_rho ", fmt(cells(caps(xc).x)))

    # 4. Moving morphable components: [x0, y0, L, t1, t2, θ] per component.
    mmc = MorphableComponentDensityMap(problem; ncomponents=4)
    xm = XM
    println(io, "mmc_x ", fmt(xm))
    println(io, "mmc_tdf ", fmt(nodes(nodal_tdf(mmc, xm))))
    return println(io, "mmc_rho ", fmt(cells(mmc(xm).x)))
end

# 5. Animation: the four components move from a crossing pattern to the design
#    above; one line per frame: the parameters, then the densities.
mmc = MorphableComponentDensityMap(problem; ncomponents=4)
#! format: off
xa = [
    10.0, 10.0, 8.0, 1.5, 1.5, 0.6,
    10.0, 10.0, 8.0, 1.5, 1.5, -0.6,
    30.0, 10.0, 8.0, 1.5, 1.5, 0.6,
    30.0, 10.0, 8.0, 1.5, 1.5, -0.6,
]
#! format: on
xb = XM
open(joinpath(out, "pipeline_motion.txt"), "w") do io
    for s in range(0, 1; length=61)
        w = 3s^2 - 2s^3  # ease in and out
        x = (1 - w) * xa + w * xb
        println(io, fmt(x), " | ", fmt(cells(mmc(x).x)))
    end
end
println("pipeline: done")
