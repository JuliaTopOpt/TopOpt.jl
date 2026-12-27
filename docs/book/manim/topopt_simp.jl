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
#
# Optional job keys (absent = the 88-line defaults):
#   "penalty"  {"kind": "power" | "rational" | "projected_heaviside", "p", "beta"}:
#              PowerPenaltyFun(p), RationalPenaltyFun(p) (RAMP) or
#              ProjectedPenaltyFun(PowerPenaltyFun(p), HeavisideProjectionFun(beta));
#              default PowerPenaltyFun(penal)
#   "oc_exponent"  OC damping exponent η in x·(−∂c/∂x / λ ∂V/∂x)^η (default 0.5)
#   "min_it"   iterations before the change test may stop the run (default 5)
#   "kernel"   filter kernel, "two_stage" (default), "cone", "gaussian",
#              "constant" or "helmholtz" (DensityFilterFun / SensFilterFun)
#   "scheme"   sensitivity-filter scheme, "plain" (default), "sigmund",
#              "sigmund_volume" or "borrvall"

using TopOpt, Zygote, ForwardDiff, JSON, LinearAlgebra, SparseArrays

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
    elseif bc == "halfmbb_q9"
        # same half-MBB on 9-node (biquadratic Lagrange) elements
        return HalfMBB(
            (nelx, nely), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true, celltype=:Quadratic
        )
    elseif bc == "cantilever_grid"
        # left edge clamped, unit downward load at the right-edge node nely ÷ 2
        # below the top (the middle for even nely); any nely, unlike
        # PointLoadCantilever, which needs an even number of elements in y
        return ElasticityProblem(
            RectilinearGrid((nelx, nely), (1.0, 1.0)),
            1.0,
            0.3;
            supports=[(x -> x[1] <= 1e-9, 1:2)],
            loads=[((Float64(nelx), Float64(nely - nely ÷ 2)), (0.0, -1.0))],
            planestress=true,
        )
    else
        error("unknown bc $bc")
    end
end

# perm[c] = index (1-based, 88-line order) of TopOpt.jl cell c
function make_penalty(job)
    spec = get(job, "penalty", nothing)
    spec === nothing && return PowerPenaltyFun(Float64(job["penal"]))
    kind, p = spec["kind"], Float64(spec["p"])
    kind == "power" && return PowerPenaltyFun(p)
    kind == "rational" && return RationalPenaltyFun(p)
    if kind == "projected_heaviside"
        return ProjectedPenaltyFun(
            PowerPenaltyFun(p), HeavisideProjectionFun(Float64(spec["beta"]))
        )
    end
    return error("unknown penalty $kind")
end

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
    oc_exp = Float64(get(job, "oc_exponent", 0.5))
    min_it = Int(get(job, "min_it", 5))
    damp(r) = oc_exp == 0.5 ? sqrt(r) : r^oc_exp  # sqrt: bit-identical to the 88-line update
    pen = make_penalty(job)
    problem = make_problem(job["bc"], nelx, nely)
    solver = FEASolver(DirectSolver, problem; xmin=emin, penalty=pen)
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
    kernel = Symbol(get(job, "kernel", "two_stage"))
    scheme = Symbol(get(job, "scheme", "plain"))
    sens_filter =
        filt == "sensitivity" ? SensFilterFun(solver; rmin, kernel, scheme) : nothing
    H = if filt == "density"
        DensityFilterFun(solver; rmin, kernel).jacobian
    elseif filt == "sensitivity"
        sens_filter.operator
    else
        sparse(1.0I, n, n)
    end
    phys(x) = filt == "density" ? H * x : copy(x)

    x = job["x0"] === nothing ? fill(volfrac, n) : from88(Float64.(job["x0"]))
    xPhys = phys(x)
    snaps = Any[]
    comps = Float64[]
    changes = Float64[]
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
        dpen = [ForwardDiff.derivative(pen, xi) for xi in xPhys]
        ce = -dcP ./ max.((1 - emin) .* dpen, 1e-300)
        dv = ones(n)
        if filt == "density"
            dc = H' * dcP
            dv = H' * dv
        elseif filt == "sensitivity"
            # the filter's own scheme; for "plain" this is H * dcP
            dc = TopOpt.CheqFilters.gradient!(similar(dcP), sens_filter, dcP, x)
        else
            dc = dcP
        end
        # OC update (88-line code): bisection on the volume multiplier
        l1, l2 = 0.0, 1e9
        xnew = x
        while (l2 - l1) > 1e-3 * (l1 + l2) && l2 > 1e-300
            lmid = 0.5 * (l1 + l2)
            xnew = clamp.(
                x .* damp.(max.(-dc, 0) ./ dv ./ lmid),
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
        push!(changes, change)
        if k % record_every == 0 || k == 1
            push!(snaps, (k, to88(xPhys)))
        end
        change < tol && k > min_it && break
    end
    snaps[end][1] != it && push!(snaps, (it, to88(xPhys)))
    return Dict(
        "snaps" => [Dict("it" => s[1], "xPhys" => s[2]) for s in snaps],
        "comps" => comps,
        "changes" => changes,
        "x" => to88(x),
        "xPhys" => to88(xPhys),
        "lam" => lmid,
        "ce" => to88(ce),
        "dc" => to88(dc),
        "topopt_version" => string(pkgversion(TopOpt)),
    )
end

# Projected SIMP: physical densities ρ̂ = T_{β,η}(P x), with P TopOpt.jl's
# density filter and T its ThresholdProjectionFun, and a β-continuation
# schedule. Each β in `betas` is held for `iters_per_beta` iterations or until
# the maximum design change falls below `tol`; the last β runs until
# convergence or `maxit`. Used by the projection-continuation figures.
function run_projected(job)
    nelx, nely = Int(job["nelx"]), Int(job["nely"])
    volfrac = Float64(job["volfrac"])
    penal = Float64(job["penal"])
    rmin = Float64(job["rmin"])
    maxit, record_every = Int(job["maxit"]), Int(job["record_every"])
    emin, tol, move = Float64(job["emin"]), Float64(job["tol"]), Float64(job["move"])
    betas = Float64.(job["betas"])
    eta = Float64(job["eta"])
    iters_per_beta = Int(job["iters_per_beta"])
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
    H = DensityFilterFun(solver; rmin=rmin).jacobian
    proj = ThresholdProjectionFun(betas[1], eta)
    phys(x) = proj(H * x)

    x = fill(volfrac, n)
    hist = Any[]
    comps = Float64[]
    bi, it_in_stage, it = 1, 0, 0
    for k in 1:maxit
        it = k
        xt = H * x
        xp, pb_proj = Zygote.pullback(z -> proj(z), xt)
        c, pb = Zygote.pullback(y -> comp(PseudoDensities(y)), xp)
        push!(comps, c)
        if k % record_every == 0 || k == 1
            push!(hist, (k, proj.β, c, to88(copy(x)), to88(xt), to88(xp)))
        end
        dcP = pb(1.0)[1]
        dc = H' * pb_proj(dcP)[1]
        dv = H' * pb_proj(ones(n))[1]
        l1, l2 = 0.0, 1e9
        xnew = x
        while (l2 - l1) / (l1 + l2) > 1e-4
            lmid = 0.5 * (l1 + l2)
            xnew = clamp.(
                x .* sqrt.(max.(-dc, 0) ./ max.(dv, 1e-12) ./ lmid),
                max.(0, x .- move),
                min.(1, x .+ move),
            )
            if sum(phys(xnew)) / n > volfrac
                l1 = lmid
            else
                l2 = lmid
            end
        end
        change = maximum(abs.(xnew .- x))
        x = xnew
        it_in_stage += 1
        last_stage = bi == length(betas)
        if !last_stage && (it_in_stage >= iters_per_beta || change < tol)
            bi += 1
            proj = ThresholdProjectionFun(betas[bi], eta)
            it_in_stage = 0
        elseif last_stage && change < tol && k > 10
            break
        end
    end
    xt = H * x
    xp = proj(xt)
    push!(hist, (it, proj.β, comps[end], to88(copy(x)), to88(xt), to88(xp)))
    return Dict(
        "hist" => [
            Dict(
                "it" => h[1],
                "beta" => h[2],
                "c" => h[3],
                "x" => h[4],
                "xt" => h[5],
                "xp" => h[6],
            ) for h in hist
        ],
        "comps" => comps,
        "x" => to88(x),
        "xt" => to88(xt),
        "xp" => to88(xp),
        "beta" => proj.β,
        "topopt_version" => string(pkgversion(TopOpt)),
    )
end

function main(args)
    job = JSON.parsefile(args[1]; null=nothing)
    for k in ALL_KEYS
        haskey(job, k) || error("job is missing $k")
    end
    res = haskey(job, "betas") ? run_projected(job) : run_job(job)
    open(args[2], "w") do io
        return JSON.print(io, res)
    end
end

# run as a script; topopt_eval.jl includes this file for its helpers
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
