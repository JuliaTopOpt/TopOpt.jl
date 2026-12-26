# Computes the finite-element data for two figures of the truss chapter with
# TopOpt.jl and writes JSON files to the directory given as the first argument:
#
#   convexity.json  two bars meeting at a loaded node: the compliance contours
#                   in the (ρ1, ρ2) plane and the compliance along the
#                   equal-volume line ρ1 + ρ2 = 1, for p = 1 and p = 3;
#   threshold.json  a minimum-compliance ground structure with linear
#                   stiffness (p = 1) solved with the optimality-criteria
#                   update, then the compliance after removing every bar with
#                   A < t A_max.
#
# The minimum-volume layouts of the chapter are linear programs, which
# TopOpt.jl does not solve; they stay in truss_data.py.
using TopOpt, JSON, StaticArrays, LinearAlgebra, Zygote

out = ARGS[1]
mkpath(out)

function truss(nodes, bars, loads, fixed; A0=1.0)
    nd = Dict(i => SVector{2,Float64}(nodes[i]...) for i in eachindex(nodes))
    el = Dict(k => (bars[k][1], bars[k][2]) for k in eachindex(bars))
    ld = Dict(i => SVector{2,Float64}(f...) for (i, f) in loads)
    sp = Dict(i => SVector(true, true) for i in fixed)
    return TrussProblem(nd, el, ld, sp, TrussFEAMaterial(1.0, 0.3), TrussFEACrossSec(A0))
end

# ------------------------------------------------------------------ two bars
# the free node at (0, 0) is held by bars to (-1, 1) and (-1, -1)
let load = [0.6, -1.0] / hypot(0.6, 1.0)
    problem = truss(
        [(0.0, 0.0), (-1.0, 1.0), (-1.0, -1.0)], [(1, 2), (1, 3)], [1 => load], [2, 3]
    )
    d = Dict{String,Any}()
    for p in (1.0, 3.0)
        solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(p))
        comp = ComplianceFun(solver)
        c(r1, r2) = comp(PseudoDensities([r1, r2]))
        cmin = c(1.0, 1.0)
        lo, hi = 0.05, 1.0
        contours = []
        # points on the level set c = level; c decreases in ρ2, so bisect on ρ2
        for lv in cmin .* (1.25, 1.6, 2.2, 3.2, 5.0, 8.0)
            pts = []
            for r1 in range(lo, hi; length=120)
                c(r1, lo) > lv > c(r1, hi) || continue
                a, b = lo, hi
                for _ in 1:60
                    m = (a + b) / 2
                    c(r1, m) > lv ? (a = m) : (b = m)
                end
                push!(pts, [r1, (a + b) / 2])
            end
            push!(contours, Dict("level" => lv, "points" => pts))
        end
        t = collect(range(0.02, 0.98; length=97))
        d[string(Int(p))] = Dict(
            "cmin" => cmin,
            "contours" => contours,
            "t" => t,
            "c_line" => [c(a, 1 - a) for a in t],
        )
        println("two bars, p = $p: c(1, 1) = $cmin, c(0.5, 0.5) = $(c(0.5, 0.5))")
    end
    open(io -> JSON.print(io, d), joinpath(out, "convexity.json"), "w")
end

# ------------------------------------------------------------- thresholding
# 13 × 9 nodes of unit spacing, bars with |dx|, |dy| ≤ 2 and gcd 1, left column
# pinned, unit downward load at the middle node of the right column
let nx = 13, ny = 9, level = 2, V = 40.0
    id(i, j) = 1 + i + j * nx
    nodes = [(Float64(i), Float64(j)) for j in 0:(ny - 1) for i in 0:(nx - 1)]
    bars = Tuple{Int,Int}[]
    for j in 0:(ny - 1), i in 0:(nx - 1), dx in 0:level, dy in (-level):level
        (dx == 0 && dy <= 0) && continue
        gcd(dx, abs(dy)) == 1 || continue
        (0 <= i + dx < nx && 0 <= j + dy < ny) || continue
        push!(bars, (id(i, j), id(i + dx, j + dy)))
    end
    L = [hypot((nodes[b] .- nodes[a])...) for (a, b) in bars]
    # areas A = A0 x with 0 ≤ x ≤ 1; A0 is far above any optimal area, so the
    # upper bound never binds and the problem is the unbounded one
    A0 = 10.0
    problem = truss(
        nodes, bars, [id(nx - 1, ny ÷ 2) => [0.0, -1.0]], [id(0, j) for j in 0:(ny - 1)]; A0
    )
    amin = 1e-9
    solver = FEASolver(DirectSolver, problem; xmin=1e-13, penalty=PowerPenaltyFun(1.0))
    comp = ComplianceFun(solver)
    c(A) = comp(PseudoDensities(A ./ A0))
    # optimality criteria for p = 1: A ← A √(−∂c/∂A / (Λ L)), with Λ chosen so
    # that Σ A L = V; the gradient comes from TopOpt.jl's adjoint through Zygote
    A = fill(V / sum(L), length(bars))
    for _ in 1:300
        dc = Zygote.gradient(c, max.(A, amin))[1]
        B = A .* sqrt.(max.(-dc, 0) ./ L)
        A = max.(B .* (V / dot(B, L)), amin)
    end
    c0 = c(A)
    rel = [1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1]
    c_thr, n_thr = Any[], Int[]
    for t in rel
        keep = A .>= t * maximum(A)
        ct = c(ifelse.(keep, A, 0.0))
        # a removed bar keeps a stiffness of 1e-13 A0; a compliance that large
        # means the load is carried by a mechanism
        push!(c_thr, ct > 1e6 * c0 ? nothing : ct)
        push!(n_thr, count(keep))
    end
    println("threshold: bars = $(length(bars)), c = $c0, V = $(dot(A, L))")
    for (t, ct, n) in zip(rel, c_thr, n_thr)
        println("  t = $t: keep $n, c = $ct")
    end
    open(joinpath(out, "threshold.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "nodes" => [collect(p) for p in nodes],
                "bars" => [[a - 1, b - 1] for (a, b) in bars],  # 0-based, as in the figures
                "A" => A,
                "c" => c0,
                "L" => L,
                "rel" => rel,
                "c_thr" => c_thr,
                "n_thr" => n_thr,
            ),
        )
    end
end
