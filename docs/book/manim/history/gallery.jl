# Computes the two classic results of the history chapter's gallery with
# TopOpt.jl and writes JSON files to the directory given as the first argument:
#
#   michell.json  a Michell-type cantilever: minimum compliance of a truss
#                 ground structure with linear stiffness (p = 1), solved with
#                 the optimality-criteria update; its layout approaches
#                 Michell's (1904) frame;
#   mbb.json      the half-MBB beam of the 99- and 88-line codes (60 × 20,
#                 V = 0.5, p = 3, density filter rmin = 1.5), solved with MMA.
using TopOpt, JSON, StaticArrays, LinearAlgebra, Zygote

out = ARGS[1]
mkpath(out)

# ------------------------------------------------------------ Michell truss
let nx = 17, ny = 11, level = 3
    # nodes on a 16 × 10 grid of unit spacing, y centred on the load line
    nodes = Dict{Int,SVector{2,Float64}}()
    id(i, j) = 1 + i + j * nx
    for j in 0:(ny - 1), i in 0:(nx - 1)
        nodes[id(i, j)] = SVector(Float64(i), Float64(j - (ny - 1) ÷ 2))
    end
    # bars between nodes at offsets |dx|, |dy| ≤ level with gcd 1, so that no
    # bar passes through a node or overlaps another bar
    elements = Dict{Int,Tuple{Int,Int}}()
    k = 0
    for j in 0:(ny - 1), i in 0:(nx - 1), dx in 0:level, dy in (-level):level
        (dx == 0 && dy <= 0) && continue
        gcd(dx, abs(dy)) == 1 || continue
        i2, j2 = i + dx, j + dy
        (0 <= i2 < nx && 0 <= j2 < ny) || continue
        k += 1
        elements[k] = (id(i, j), id(i2, j2))
    end
    # pinned on the middle part of the left edge, unit load at the right middle
    supports = Dict{Int,SVector{2,Bool}}()
    for j in 0:(ny - 1)
        abs(j - (ny - 1) ÷ 2) <= 2 && (supports[id(0, j)] = SVector(true, true))
    end
    loads = Dict(id(nx - 1, (ny - 1) ÷ 2) => SVector(0.0, -1.0))
    problem = TrussProblem(nodes, elements, loads, supports)
    solver = FEASolver(DirectSolver, problem; xmin=1e-6, penalty=PowerPenaltyFun(1.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    n = length(elements)
    V = 0.008
    # With p = 1 the problem is convex. The optimality-criteria update
    # x ← x √(−∂c/∂x / (Λ ∂V/∂x)), with Λ found by bisection so that the
    # volume constraint is active, is the classic fixed-point iteration for
    # it; gradients come from TopOpt.jl's adjoint rules through Zygote.
    c(x) = comp(PseudoDensities(x))
    v(x) = vol(PseudoDensities(x))
    dv = Zygote.gradient(v, fill(V, n))[1]  # constant: the volume is linear
    x = fill(V, n)
    xlo = 1e-6
    iters = 0
    change = Inf
    while iters < 2000 && change > 1e-6
        iters += 1
        dc = Zygote.gradient(c, x)[1]
        B = max.(-dc, 0) ./ dv
        lo, hi = 0.0, maximum(B) * 1e3
        xn = x
        for _ in 1:200
            Λ = (lo + hi) / 2
            xn = clamp.(x .* sqrt.(B ./ Λ), xlo, 1.0)
            v(xn) > V ? (lo = Λ) : (hi = Λ)
            hi - lo < 1e-14 * hi && break
        end
        change = maximum(abs, xn .- x)
        x = xn
    end
    println(
        "Michell: bars = $n, c = $(c(x)), V = $(v(x)), OC iterations = $iters, ",
        "max change = $change, bars with x > 2% of max = $(count(>(0.02 * maximum(x)), x))",
    )
    open(joinpath(out, "michell.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "nodes" => [collect(nodes[i]) for i in 1:length(nodes)],
                "bars" => [collect(elements[i]) for i in 1:n],
                "x" => x,
                "supports" => sort(collect(keys(supports))),
                "load_node" => first(keys(loads)),
                "c" => c(x),
                "iters" => iters,
                "V" => V,
            ),
        )
    end
end

# ------------------------------------------------------------------ MBB beam
let nels = (60, 20)
    problem = HalfMBB(nels, (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    filt = DensityFilterFun(solver; rmin=1.5)
    N = getncells(problem)
    V = 0.5
    phys(x) = filt(PseudoDensities(x))
    model = Model(x -> comp(phys(x)))
    addvar!(model, zeros(N), ones(N))
    add_ineq_constraint!(model, x -> vol(phys(x)) - V)
    options = MMAOptions(; maxiter=300, tol=Tolerance(; kkt=1e-4, f=1e-5), verbose=false)
    r = optimize(model, MMA87(), fill(V, N); options)
    ρ = phys(r.minimizer)
    println(
        "MBB: c = $(comp(ρ)), V = $(vol(ρ)), iters = $(r.iter), converged = $(r.convstate.converged)",
    )
    open(joinpath(out, "mbb.json"), "w") do io
        return JSON.print(
            io,
            Dict("nx" => nels[1], "ny" => nels[2], "rho" => ρ.x, "c" => comp(ρ), "V" => V),
        )
    end
end
