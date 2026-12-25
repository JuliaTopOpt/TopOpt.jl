# SIMP runs for the book figures, computed with TopOpt.jl.
#
# Usage: julia --project=<repo root> topopt_simp.jl job.json result.json
#
# The problem, finite-element solve, filters and compliance gradient are
# TopOpt.jl's (PointLoadCantilever / HalfMBB with planestress=true,
# FEASolver(DirectSolver), DensityFilterFun / SensFilterFun, ComplianceFun).
# TopOpt.jl has no optimality-criteria optimizer, so the OC update of the
# 88-line code (Andreassen et al. 2011) is written out below: a bisection on
# the volume multiplier with a move limit.
#
# Element arrays in the job and result use the column-major order of the
# 88-line code (element e = ely + elx * nely, ely counted from the top), so the
# Python side (topopt_simp.py) can keep its array conventions.

using TopOpt, Zygote, JSON, LinearAlgebra, SparseArrays

const ALL_KEYS = (
    "nelx",
    "nely",
    "volfrac",
    "penal",
    "rmin",
    "bc",
    "maxit",
    "record_every",
    "emin",
    "filt",
    "tol",
    "move",
    "x0",
)

function make_problem(bc, nelx, nely)
    if bc == "cantilever"
        return PointLoadCantilever(
            (nelx, nely), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true
        )
    elseif bc == "halfmbb"
        return HalfMBB((nelx, nely), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
    else
        error("unknown bc $bc")
    end
end

# perm[c] = index (1-based, 88-line order) of TopOpt.jl cell c
function cell_permutation(problem, nelx, nely)
    grid = problem.ch.dh.grid
    perm = zeros(Int, getncells(grid))
    for (c, cell) in enumerate(grid.cells)
        xs = [grid.nodes[n].x for n in cell.nodes]
        cx = sum(p[1] for p in xs) / length(xs)
        cy = sum(p[2] for p in xs) / length(xs)
        elx = floor(Int, cx)
        ely = nely - 1 - floor(Int, cy)
        perm[c] = ely + elx * nely + 1
    end
    @assert sort(perm) == 1:(nelx * nely)
    return perm
end

function run_job(job)
    nelx, nely = Int(job["nelx"]), Int(job["nely"])
    volfrac = Float64(job["volfrac"])
    penal = Float64(job["penal"])
    rmin = Float64(job["rmin"])
    maxit, record_every = Int(job["maxit"]), Int(job["record_every"])
    emin, tol, move = Float64(job["emin"]), Float64(job["tol"]), Float64(job["move"])
    filt = rmin > 0 ? String(job["filt"]) : "none"
    problem = make_problem(job["bc"], nelx, nely)
    solver = FEASolver(DirectSolver, problem; xmin=emin, penalty=PowerPenaltyFun(penal))
    comp = ComplianceFun(solver)
    n = nelx * nely
    perm = cell_permutation(problem, nelx, nely)
    function to88(v)
        w = similar(v)
        w[perm] = v
        return w
    end
    from88(v) = v[perm]

    # Filters: both are fixed linear operators in TopOpt.jl.
    H = if filt == "density"
        DensityFilterFun(solver; rmin=rmin).jacobian
    elseif filt == "sensitivity"
        SensFilterFun(solver; rmin=rmin).operator
    else
        sparse(1.0I, n, n)
    end
    phys(x) = filt == "density" ? H * x : copy(x)

    x = job["x0"] === nothing ? fill(volfrac, n) : from88(Float64.(job["x0"]))
    xPhys = phys(x)
    snaps = Any[]
    comps = Float64[]
    lmid = 0.0
    ce = zeros(n)
    dc = zeros(n)
    it = 0
    for k in 1:maxit
        it = k
        # compliance and its gradient with respect to the physical densities
        c, pb = Zygote.pullback(y -> comp(PseudoDensities(y)), xPhys)
        dcP = pb(1.0)[1]
        # solid element energies u_eᵀ K_e⁰ u_e, recovered from the SIMP derivative
        ce = -dcP ./ max.(penal * (1 - emin) .* xPhys .^ (penal - 1), 1e-300)
        dv = ones(n)
        if filt == "density"
            dc = H' * dcP
            dv = H' * dv
        elseif filt == "sensitivity"
            dc = H * dcP
        else
            dc = dcP
        end
        # OC update (88-line code): bisection on the volume multiplier
        l1, l2 = 0.0, 1e9
        xnew = x
        while (l2 - l1) > 1e-3 * (l1 + l2) && l2 > 1e-300
            lmid = 0.5 * (l1 + l2)
            xnew = clamp.(
                x .* sqrt.(max.(-dc, 0) ./ dv ./ lmid),
                max.(0, x .- move),
                min.(1, x .+ move),
            )
            xnew = clamp.(xnew, 0, 1)
            if sum(phys(xnew)) / n > volfrac
                l1 = lmid
            else
                l2 = lmid
            end
        end
        change = maximum(abs.(xnew .- x))
        x = xnew
        xPhys = phys(x)
        push!(comps, c)
        if k % record_every == 0 || k == 1
            push!(snaps, (k, to88(xPhys)))
        end
        change < tol && k > 5 && break
    end
    snaps[end][1] != it && push!(snaps, (it, to88(xPhys)))
    return Dict(
        "snaps" => [Dict("it" => s[1], "xPhys" => s[2]) for s in snaps],
        "comps" => comps,
        "x" => to88(x),
        "xPhys" => to88(xPhys),
        "lam" => lmid,
        "ce" => to88(ce),
        "dc" => to88(dc),
        "topopt_version" => string(pkgversion(TopOpt)),
    )
end

job = JSON.parsefile(ARGS[1]; null=nothing)
for k in ALL_KEYS
    haskey(job, k) || error("job is missing $k")
end
res = run_job(job)
open(ARGS[2], "w") do io
    return JSON.print(io, res)
end
