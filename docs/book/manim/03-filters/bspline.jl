# Data for the "B-spline spaces as built-in filters" figures of the filters
# chapter, computed with TopOpt.jl:
#
#   bspline_basis.txt  the uniform B-spline basis functions of degree 0-3 on
#                      four knot spans (BSplineDensityMap, bspline_field)
#   bspline_runs.txt   the half-MBB beam of Qian (2013), 96 × 32 Q4 elements,
#                      volume fraction 0.5, optimized in B-spline spaces of
#                      different knot spans and degrees with MMA and SIMP
#                      penalty continuation (1 → 3 by 0.04 per iteration); one
#                      line per run: label, compliance, iterations, densities
#                      (rows from the top)
#
# Usage: julia --project=docs/tutorials bspline.jl OUTDIR
using TopOpt, Printf

out = ARGS[1]
mkpath(out)
fmt(v) = join((@sprintf("%.5g", a) for a in v), " ")

# 1. Basis functions on [0, 8] with 4 knot spans (δ = 2), degree p in x.
strip = ElasticityProblem(
    RectilinearGrid((8, 1), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads=[((8.0, 1.0), (0.0, -1.0))],
)
xs = range(0, 8; length=401)
open(joinpath(out, "bspline_basis.txt"), "w") do io
    println(io, "x ", fmt(xs))
    for p in 0:3
        rep = BSplineDensityMap(strip; degree=(p, 0), spans=(4, 1))
        n = design_dimension(rep)
        for j in 1:n
            e = zeros(n)
            e[j] = 1
            println(io, "p$p ", fmt([bspline_field(rep, e, (x, 0.5)) for x in xs]))
        end
    end
end

# 2. Qian (2013), Figs. 10 and 11: half MBB beam, plane stress, E = 1, ν = 0.3.
function qian_run(nels, degree, spans)
    problem = HalfMBB(nels, (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
    rep = BSplineDensityMap(problem; degree, spans)
    solver = FEASolver(DirectSolver, problem; xmin=1e-9, penalty=PowerPenaltyFun(1.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    n = design_dimension(rep)
    model = Model(c -> comp(rep(c)))
    addvar!(model, zeros(n), ones(n))
    add_ineq_constraint!(model, c -> vol(rep(c)) - 0.5)
    k = Ref(0)
    ramp = (args...; kwargs...) -> (k[] += 1; setpenalty!(solver, min(1 + 0.04 * k[], 3.0)))
    none = Tolerance(; x=0.0, f=0.0, kkt=0.0)
    r1 = optimize(
        model,
        MMA87(),
        fill(0.5, n);
        options=MMAOptions(; maxiter=50, tol=none, verbose=false),
        callback=ramp,
    )
    setpenalty!(solver, 3.0)
    opts = MMAOptions(;
        maxiter=450,
        tol=Tolerance(; x=0.01, f=0.0, kkt=0.0, infeas=1e-3),
        convcriteria=GenericCriteria(),
        verbose=false,
    )
    r = optimize(model, MMA87(), r1.minimizer; options=opts)
    ρ = rep(r.minimizer).x
    nx, ny = nels
    rows = [ρ[i + (j - 1) * nx] for j in ny:-1:1 for i in 1:nx]
    return comp(rep(r.minimizer)), r1.iter + r.iter, rows
end

let c = getcentroids(HalfMBB((4, 2), (1.0, 1.0), 1.0, 0.3, 1.0))  # x fastest
    @assert c[2][1] > c[1][1] && c[5][2] > c[1][2]
end
runs = [
    ("p2_D192x64", 2, (192, 64)),
    ("p2_D123x41", 2, (123, 41)),
    ("p2_D96x32", 2, (96, 32)),
    ("p2_D48x16", 2, (48, 16)),
    ("p4_D192x64", 4, (192, 64)),
    ("p6_D192x64", 6, (192, 64)),
]
open(joinpath(out, "bspline_runs.txt"), "w") do io
    for (label, p, spans) in runs
        c, it, rows = qian_run((96, 32), p, spans)
        @printf("%s: compliance %.2f, %d iterations\n", label, c, it)
        println(io, label, " ", @sprintf("%.2f", c), " ", it, " ", fmt(rows))
    end
end
println("bspline: done")
