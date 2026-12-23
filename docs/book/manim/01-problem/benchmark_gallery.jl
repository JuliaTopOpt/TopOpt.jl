# Reference results for the four 2D benchmark constructors (Chapter "The Standard Problem").
#
# Run from the repository root with the TopOpt.jl project active:
#   julia --project=. docs/book/manim/01-problem/benchmark_gallery.jl
# Writes docs/book/manim/01-problem/data/benchmark_gallery.json, which the Manim
# scene `BenchmarkGallery` turns into figures/01-problem/benchmark_gallery.png.
#
# Settings (the same for every problem unless noted): E = 1, nu = 0.3, unit load,
# plane strain (the TopOpt.jl default), xmin = 1e-3, power penalty with
# continuation p = 1, 2, 3, density filter rmin = 3 (none for the tie-beam,
# whose mesh is only 3 elements thick), volume fraction 0.5, MMA87.
using TopOpt, LinearAlgebra, JSON
using TopOpt.TopOptProblems: getdh

const OUT = joinpath(@__DIR__, "data", "benchmark_gallery.json")

function cell_centers(problem)
    grid = getdh(problem).grid
    return [sum(grid.nodes[n].x for n in c.nodes) / length(c.nodes) for c in grid.cells]
end

function run(name, problem; rmin=3.0, V=0.5)
    n = getncells(problem)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(1.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    filt = rmin > 0 ? DensityFilterFun(solver; rmin=rmin) : identity
    phys(x) = filt(PseudoDensities(x))
    model = Model(x -> comp(phys(x)))
    addvar!(model, zeros(n), ones(n))
    add_ineq_constraint!(model, x -> vol(phys(x)) - V)
    x = fill(V, n)
    iters = 0
    for (p, tol) in zip((1.0, 2.0, 3.0), (1e-2, 3e-3, 1e-3))
        setpenalty!(solver, p)
        opts = MMAOptions(; maxiter=400, tol=Tolerance(; kkt=tol))
        res = optimize(model, MMA87(), x; options=opts)
        x = res.minimizer
        iters += res.fcalls
    end
    xp = rmin > 0 ? collect(filt(PseudoDensities(x))) : x
    c = comp(phys(x))
    v = vol(phys(x))
    gray = count(t -> 0.1 < t < 0.9, xp) / n
    ctr = cell_centers(problem)
    println(
        rpad(name, 12),
        " cells=",
        n,
        " c=",
        round(c; sigdigits=5),
        " vol=",
        round(v; digits=4),
        " gray=",
        round(gray; digits=3),
        " fcalls=",
        iters,
    )
    return Dict(
        "name" => name,
        "ncells" => n,
        "compliance" => c,
        "volume" => v,
        "grayness" => gray,
        "fcalls" => iters,
        "rmin" => rmin,
        "x" => [round(t[1]; digits=3) for t in ctr],
        "y" => [round(t[2]; digits=3) for t in ctr],
        "rho" => round.(xp; digits=4),
    )
end

results = [
    run("cantilever", PointLoadCantilever((160, 40), (1.0, 1.0), 1.0, 0.3, 1.0)),
    run("halfmbb", HalfMBB((120, 40), (1.0, 1.0), 1.0, 0.3, 1.0)),
    run("lbeam", LBeam(Float64; force=1.0)),
    run("tiebeam", TieBeam(Float64); rmin=0.0),
]
mkpath(dirname(OUT))
open(OUT, "w") do io
    return JSON.print(io, results)
end
println("wrote ", OUT)
