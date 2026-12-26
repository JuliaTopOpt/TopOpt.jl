# Heat-conduction SIMP runs for the heat chapter figures, computed with
# TopOpt.jl: HeatConductionProblem, FEASolver(DirectSolver), DensityFilterFun,
# ThermalComplianceFun and VolumeFun, with gradients from Zygote. TopOpt.jl
# has no optimality-criteria optimizer, so the OC update of the 88-line code
# (Andreassen et al. 2011; bisection on the volume multiplier, move limit 0.1,
# damping exponent 1/2) is written out below.
#
# Usage: julia --project=<repo root> heat_runs.jl <output directory>
#
# Writes heat_runs.json with, for each run, the filtered design and the nodal
# temperature as images (rows from the top edge down, columns left to right),
# the compliance history and grayness:
#
#   tree    80 × 40, unit flux on the top edge, T = 0 on the bottom edge,
#           insulated sides, volume 0.3, rmin = 2, p = 1 → 2 → 3;
#   sink    60 × 30, flux 100 on the top edge, T = 100 on the left edge,
#           T = 0 on the right edge, volume 0.5, rmin = 2, p = 1 → 2 → 3;
#   tree_p1 the tree problem with p = 1 only (200 iterations);
#   plate   the solid 40 × 20 plate under the tree conditions: temperature and
#           element-centre flux q = −∇T;
#   vtp     60 × 60 volume-to-point: unit heat generation per unit area,
#           T = 0 on 6 elements at the middle of the left edge, volume 0.3,
#           rmin = 1.5, p = 1 → 2 → 3, with the design every 5 iterations.
using TopOpt, Zygote, JSON, LinearAlgebra
using TopOpt.TopOptProblems: getdh
using Ferrite: celldofs

out = ARGS[1]
mkpath(out)

const KMIN = 1e-3

# cell (i, j), 1-based from the bottom-left, x fastest
# stored to 4 decimals (densities) or 5 significant digits (temperatures) to keep the JSON small
cellimage(v, nx, ny) = [[round(v[i + (ny - r) * nx]; digits=4) for i in 1:nx] for r in 1:ny]

# node index → dof index (one temperature per node)
function node_dofs(problem)
    dh = getdh(problem)
    grid = dh.grid
    map = zeros(Int, length(grid.nodes))
    for c in 1:length(grid.cells)
        for (n, d) in zip(grid.cells[c].nodes, celldofs(dh, c))
            map[n] = d
        end
    end
    return map
end

# nodal temperature as an image: node (i, j) at (i - 1, j - 1)
function nodeimage(problem, T, nx, ny)
    grid = getdh(problem).grid
    nd = node_dofs(problem)
    img = [zeros(nx + 1) for _ in 1:(ny + 1)]
    for (n, node) in enumerate(grid.nodes)
        i = round(Int, node.x[1]) + 1
        j = round(Int, node.x[2]) + 1
        img[ny + 2 - j][i] = round(T[nd[n]]; sigdigits=5)
    end
    return img
end

gray(ρ) = count(r -> 0.1 < r < 0.9, ρ) / length(ρ)

function oc_run(
    problem, V; rmin=2.0, ps=(1.0, 2.0, 3.0), iters=(40, 40, 120), move=0.1, snap_every=0
)
    solver = FEASolver(DirectSolver, problem; xmin=KMIN, penalty=PowerPenaltyFun(first(ps)))
    comp = ThermalComplianceFun(solver)
    filt = DensityFilterFun(solver; rmin=rmin)
    vol = VolumeFun(solver)
    n = getncells(problem)
    obj(x) = comp(filt(PseudoDensities(x)))
    v(x) = vol(filt(PseudoDensities(x)))
    dv = Zygote.gradient(v, fill(V, n))[1]  # constant: the filter and volume are linear
    x = fill(V, n)
    hist = Tuple{Float64,Float64}[]
    snaps = Vector{Vector{Float64}}()
    for (p, nit) in zip(ps, iters)
        setpenalty!(solver, p)
        for _ in 1:nit
            c, back = Zygote.pullback(obj, x)
            dc = back(1.0)[1]
            push!(hist, (p, c))
            l1, l2 = 1e-12, 1e12
            xn = x
            while (l2 - l1) / (l1 + l2) > 1e-6
                lm = sqrt(l1 * l2)
                xn = clamp.(
                    x .* sqrt.(max.(-dc, 1e-12) ./ dv ./ lm),
                    max.(0.0, x .- move),
                    min.(1.0, x .+ move),
                )
                v(xn) > V ? (l1 = lm) : (l2 = lm)
            end
            x = xn
            if snap_every > 0 && (length(hist) - 1) % snap_every == 0
                push!(snaps, filt(PseudoDensities(x)).x)
            end
        end
    end
    ρ = filt(PseudoDensities(x))
    c = comp(ρ)  # the final design's compliance at the last penalty
    solver.vars .= ρ.x
    solver()
    return (; ρ=ρ.x, T=copy(solver.u), c, hist, snaps, vol=v(x), gray=gray(ρ.x))
end

function pack(problem, r, nx, ny)
    return Dict(
        "x" => cellimage(r.ρ, nx, ny),
        "T" => nodeimage(problem, r.T, nx, ny),
        "c" => r.c,
        "vol" => r.vol,
        "gray" => r.gray,
        "hist" => [[p, c] for (p, c) in r.hist],
    )
end

function tree_problem(nx, ny)
    return HeatConductionProblem(
        (nx, ny),
        (1.0, 1.0),
        1.0;
        Tleft=nothing,
        Tright=nothing,
        Tbottom=0.0,
        heatflux=Dict("top" => 1.0),
    )
end

results = Dict{String,Any}()

let (nx, ny) = (80, 40)
    problem = tree_problem(nx, ny)
    r = oc_run(problem, 0.3)
    println("tree: c = $(r.c), vol = $(r.vol), gray = $(r.gray)")
    results["tree"] = pack(problem, r, nx, ny)
    r1 = oc_run(problem, 0.3; ps=(1.0,), iters=(200,))
    println("tree p = 1: c = $(r1.c), gray = $(r1.gray)")
    results["tree_p1"] = pack(problem, r1, nx, ny)
end

let (nx, ny) = (60, 30)
    problem = HeatConductionProblem(
        (nx, ny), (1.0, 1.0), 1.0; Tleft=100.0, Tright=0.0, heatflux=Dict("top" => 100.0)
    )
    r = oc_run(problem, 0.5)
    println("sink: c = $(r.c), vol = $(r.vol), gray = $(r.gray)")
    results["sink"] = pack(problem, r, nx, ny)
end

let (nx, ny) = (40, 20)
    problem = tree_problem(nx, ny)
    solver = FEASolver(DirectSolver, problem; xmin=KMIN)
    solver.vars .= 1.0
    solver()
    comp = ThermalComplianceFun(solver)
    c = comp(PseudoDensities(ones(getncells(problem))))
    Timg = nodeimage(problem, solver.u, nx, ny)
    # element-centre flux q = −∇T on unit squares; Timg rows run from the top
    qx = [
        [
            -0.5 * ((Timg[r][i + 1] + Timg[r + 1][i + 1]) - (Timg[r][i] + Timg[r + 1][i]))
            for i in 1:nx
        ] for r in 1:ny
    ]
    qy = [
        [
            -0.5 * ((Timg[r][i] + Timg[r][i + 1]) - (Timg[r + 1][i] + Timg[r + 1][i + 1]))
            for i in 1:nx
        ] for r in 1:ny
    ]
    println("plate: c = $c, T max = $(maximum(maximum, Timg))")
    results["plate"] = Dict("T" => Timg, "qx" => qx, "qy" => qy, "c" => c)
end

let (nx, ny) = (60, 60), sink = 6
    grid = getdh(HeatConductionProblem((nx, ny), (1.0, 1.0), 1.0)).grid
    # unit heat generation per unit area: each element passes 1/4 to each node
    load = zeros(length(grid.nodes))
    for cell in grid.cells, n in cell.nodes
        load[n] += 0.25
    end
    mid = ny ÷ 2
    fixed = Dict(
        n => 0.0 for (n, node) in enumerate(grid.nodes) if
        node.x[1] <= 1e-9 && mid - sink ÷ 2 - 1e-9 <= node.x[2] <= mid + sink ÷ 2 + 1e-9
    )
    problem = HeatConductionProblem(
        (nx, ny),
        (1.0, 1.0),
        1.0;
        Tleft=nothing,
        Tright=nothing,
        Ttop=nothing,
        Tbottom=nothing,
        cload=Dict(n => load[n] for n in eachindex(load)),
        Tfix=fixed,
    )
    r = oc_run(problem, 0.3; rmin=1.5, snap_every=5)
    println(
        "vtp: c = $(r.c), vol = $(r.vol), gray = $(r.gray), snapshots = $(length(r.snaps))"
    )
    d = pack(problem, r, nx, ny)
    d["snaps"] = [cellimage(s, nx, ny) for s in r.snaps]
    results["vtp"] = d
end

open(io -> JSON.print(io, results), joinpath(out, "heat_runs.json"), "w")
