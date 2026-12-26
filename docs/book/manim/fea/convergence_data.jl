# Data for the convergence-rate figure of the FEA chapter, computed with
# TopOpt.jl on linear (Q4) and quadratic (Q9) quadrilateral meshes.
#
# 1. A smooth problem with a known exact solution: the plane-stress
#    cantilever x ∈ [0, L], y ∈ [−a, a] with the stress field
#    σxx = −P x y / I, σyy = 0, τxy = −P (a² − y²) / (2I),
#    an exact elasticity solution (Timoshenko and Goodier). Its tractions
#    are applied on both ends as consistent nodal loads; they are
#    self-equilibrated, so three pinned DOFs only remove rigid motion. The
#    exact compliance is c = 2U = ∫ (σxx²/E + τxy²/G) dA
#    = P²L³/(3EI) + 6P²L/(5GD) with D = 2a.
# 2. An L-shaped bracket [0,2]² ∖ (1,2]² clamped on its top edge and loaded
#    by a uniform downward traction on its right edge. The re-entrant corner
#    makes the solution singular. The missing quadrant is a domain mask with
#    stiffness 1e-12. The reference compliance is extrapolated from the three
#    finest quadratic meshes.
#
# Usage: julia --project=<repo root> convergence_data.jl <output directory>
using TopOpt, JSON, LinearAlgebra
const Ferrite = TopOpt.Ferrite

out = ARGS[1]
mkpath(out)

# Consistent nodal loads of a traction t(s) on a straight edge whose nodes have
# coordinates s (sorted), for elements with `p + 1` nodes per edge.
function edge_loads(s, t, p)
    f = zeros(length(s))
    g = [-0.906179845938664, -0.538469310105683, 0.0, 0.538469310105683, 0.906179845938664]
    w = [
        0.236926885056189,
        0.478628670499366,
        0.568888888888889,
        0.478628670499366,
        0.236926885056189,
    ]
    for e in 1:p:(length(s) - p)
        idx = e:(e + p)
        s0, s1 = s[e], s[e + p]
        for (ξ, wq) in zip(g, w)
            x = (s0 + s1) / 2 + ξ * (s1 - s0) / 2
            nodesξ = range(-1, 1; length=p + 1)
            for (a, i) in enumerate(idx)
                N = prod(
                    (ξ - nodesξ[b]) / (nodesξ[a] - nodesξ[b]) for b in 1:(p + 1) if b != a;
                    init=1.0,
                )
                f[i] += wq * (s1 - s0) / 2 * t(x) * N
            end
        end
    end
    return f
end

function solve(problem; void=nothing)
    solver = FEASolver(DirectSolver, problem; xmin=1e-12, penalty=PowerPenaltyFun(1.0))
    x = ones(getncells(problem))
    void === nothing || (x[void] .= 0)
    solver.vars .= x
    solver()
    return ComplianceFun(solver)(PseudoDensities(x)), length(solver.u)
end

# ------------------------------------------------------------------ cantilever
L, a, P, E, ν = 4.0, 0.5, 1.0, 1.0, 0.3
D = 2a
I = D^3 / 12
G = E / (2(1 + ν))
c_beam = P^2 * L^3 / (3E * I) + 6P^2 * L / (5G * D)
beam = Dict{String,Any}("c_exact" => c_beam, "L" => L, "D" => D)
for (ct, p, ns) in ((:Linear, 1, (1, 2, 4, 8, 16, 32)), (:Quadratic, 2, (1, 2, 4, 8, 16)))
    runs = Dict{String,Any}[]
    for n in ns
        nx, ny = 4n, n
        grid = RectilinearGrid((nx, ny), (L / nx, D / ny); celltype=ct)
        ys = collect(range(0, D; length=p * ny + 1))   # y measured from the bottom
        τ(y) = -P * (a^2 - (y - a)^2) / (2I)
        σ(y) = -P * L * (y - a) / I
        fy0 = edge_loads(ys, y -> -τ(y), p)              # x = 0, outward normal −x
        fxL = edge_loads(ys, σ, p)                       # x = L, outward normal +x
        fyL = edge_loads(ys, τ, p)
        loads = Tuple{Vector{Float64},Vector{Float64}}[]
        for (j, y) in enumerate(ys)
            push!(loads, ([0.0, y], [0.0, fy0[j]]))
            push!(loads, ([L, y], [fxL[j], fyL[j]]))
        end
        problem = ElasticityProblem(
            grid,
            E,
            ν;
            supports=[
                (x -> abs(x[1]) <= 1e-9 && abs(x[2]) <= 1e-9, 1:2),
                (x -> abs(x[1] - L) <= 1e-9 && abs(x[2]) <= 1e-9, 2:2),
            ],
            loads=loads,
            planestress=true,
        )
        c, ndof = solve(problem)
        push!(
            runs,
            Dict(
                "n" => n,
                "h" => D / ny,
                "ndofs" => ndof,
                "c" => c,
                "err" => (c_beam - c) / c_beam,
            ),
        )
        println("beam $ct n=$n: c_h/c = $(c / c_beam), rel. err = $((c_beam - c) / c_beam)")
    end
    beam[string(ct)] = runs
end

# --------------------------------------------------------------------- L-shape
lshape = Dict{String,Any}()
for (ct, p, ns) in ((:Linear, 1, (2, 4, 8, 16, 32, 64)), (:Quadratic, 2, (2, 4, 8, 16, 32)))
    runs = Dict{String,Any}[]
    for n in ns
        grid = RectilinearGrid((2n, 2n), (1 / n, 1 / n); celltype=ct)
        fg = grid.grid
        function centroid(c)
            return sum(Ferrite.get_node_coordinate(fg, k) for k in c.nodes) /
                   length(c.nodes)
        end
        void = [centroid(c)[1] > 1 && centroid(c)[2] > 1 for c in Ferrite.getcells(fg)]
        ys = collect(range(0, 1; length=p * n + 1))
        fy = edge_loads(ys, y -> -1.0, p)
        loads = [([2.0, y], [0.0, fy[j]]) for (j, y) in enumerate(ys)]
        problem = ElasticityProblem(
            grid,
            E,
            ν;
            supports=[(x -> abs(x[2] - 2) <= 1e-9 && x[1] <= 1 + 1e-9, 1:2)],
            loads=loads,
            planestress=true,
        )
        c, ndof = solve(problem; void=findall(void))
        push!(runs, Dict("n" => n, "h" => 1 / n, "ndofs" => ndof, "c" => c))
        println("L-shape $ct n=$n: c = $c, ndofs = $ndof")
    end
    lshape[string(ct)] = runs
end
# reference by Aitken extrapolation of the three finest quadratic results
c1, c2, c3 = (r["c"] for r in lshape["Quadratic"][(end - 2):end])
c_ref = c3 - (c3 - c2)^2 / ((c3 - c2) - (c2 - c1))
rate = log2((c2 - c1) / (c3 - c2))
println("L-shape: c_ref = $c_ref, observed compliance rate (Q9, finest) = $rate")
lshape["c_ref"] = c_ref
for k in ("Linear", "Quadratic"), r in lshape[k]
    r["err"] = (c_ref - r["c"]) / c_ref
end
open(
    io -> JSON.print(io, Dict("beam" => beam, "lshape" => lshape), 1),
    joinpath(out, "convergence.json"),
    "w",
)
