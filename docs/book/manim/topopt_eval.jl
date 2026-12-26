# Compliance evaluations and gradient checks for the book figures, with TopOpt.jl.
#
# Usage: julia --project=<repo root> topopt_eval.jl job.json result.json
#
# Job "mode":
#   "compliance"  Compliance of given physical density fields (no filter).
#                 Keys: nelx, nely, bc, emin, fields (list of element
#                 vectors), penalties (list of penalty specs, see
#                 topopt_simp.jl). Returns comps[i][j] and the solid element
#                 energies ce[i][j] = u_eᵀ K_e⁰ u_e for penalty i, field j.
#   "filter_columns"  Filtered field of single solid elements (columns of P)
#                 for each kernel. Keys: nelx, nely, bc, emin, rmin, kernels,
#                 elements (0-based, 88-line order).
#   "filter_matrix"  TopOpt.jl's density-filter matrix P as COO triplets
#                 (0-based, 88-line order). Keys: nelx, nely, bc, emin, rmin,
#                 optional kernel.
#   "gradcheck"   Gradient of c(x) = compliance(P x) (P: DensityFilterFun) by
#                 Zygote through TopOpt.jl's adjoint, against finite
#                 differences along a direction d. Keys: nelx, nely, bc, emin,
#                 penal, rmin, x, d, hs. Returns c0, gd = ∇c·d, and c(x ± h d).
#
# Element vectors use the 88-line order (e = ely + elx * nely, ely from the
# top), as in topopt_simp.jl.

include(joinpath(@__DIR__, "topopt_simp.jl"))

function setup_eval(job, pen)
    nelx, nely = Int(job["nelx"]), Int(job["nely"])
    problem = make_problem(job["bc"], nelx, nely)
    emin = Float64(job["emin"])
    solver = FEASolver(DirectSolver, problem; xmin=emin, penalty=pen)
    perm = cell_permutation(problem, nelx, nely)
    function to88(v)
        w = similar(v)
        w[perm] = v
        return w
    end
    from88(v) = Float64.(v)[perm]
    return solver, emin, to88, from88
end

function eval_compliance(job)
    comps, ces = Any[], Any[]
    for spec in job["penalties"]
        pen = make_penalty(Dict("penalty" => spec))
        solver, emin, to88, from88 = setup_eval(job, pen)
        comp = ComplianceFun(solver)
        cs, es = Float64[], Any[]
        for f in job["fields"]
            y = from88(f)
            c, pb = Zygote.pullback(z -> comp(PseudoDensities(z)), y)
            dcP = pb(1.0)[1]
            dpen = [ForwardDiff.derivative(pen, yi) for yi in y]
            push!(cs, c)
            push!(es, to88(-dcP ./ max.((1 - emin) .* dpen, 1e-300)))
        end
        push!(comps, cs)
        push!(ces, es)
    end
    return Dict{String,Any}("comps" => comps, "ce" => ces)
end

function eval_gradcheck(job)
    pen = PowerPenaltyFun(Float64(job["penal"]))
    solver, _, to88, from88 = setup_eval(job, pen)
    comp = ComplianceFun(solver)
    filter = DensityFilterFun(solver; rmin=Float64(job["rmin"]))
    c(x) = comp(filter(PseudoDensities(x)))
    x, d = from88(job["x"]), from88(job["d"])
    c0, pb = Zygote.pullback(c, x)
    g = pb(1.0)[1]
    hs = Float64.(job["hs"])
    return Dict{String,Any}(
        "c0" => c0,
        "gd" => dot(g, d),
        "grad" => to88(g),
        "hs" => hs,
        "cplus" => [c(x .+ h .* d) for h in hs],
        "cminus" => [c(x .- h .* d) for h in hs],
    )
end

# Columns of the density-filter matrix P for several kernels: the filtered
# field of a single solid element.
function eval_filter_columns(job)
    pen = PowerPenaltyFun(3.0)
    solver, _, to88, from88 = setup_eval(job, pen)
    n = length(solver.vars)
    cols = Dict{String,Any}()
    for k in job["kernels"]
        P = DensityFilterFun(solver; rmin=Float64(job["rmin"]), kernel=Symbol(k)).jacobian
        spikes = Any[]
        for e88 in job["elements"]
            s88 = zeros(n)
            s88[Int(e88) + 1] = 1.0
            push!(spikes, to88(P * from88(s88)))
        end
        cols[k] = spikes
    end
    return Dict{String,Any}("columns" => cols)
end

# The whole density-filter matrix P of TopOpt.jl, as COO triplets in the
# 88-line element order (0-based).
function eval_filter_matrix(job)
    pen = PowerPenaltyFun(3.0)
    solver, _, _, from88 = setup_eval(job, pen)
    n = length(solver.vars)
    kernel = Symbol(get(job, "kernel", "two_stage"))
    P = DensityFilterFun(solver; rmin=Float64(job["rmin"]), kernel).jacobian
    # perm[c] (1-based, 88 order) of TopOpt.jl cell c, recovered from from88
    perm = from88(collect(1.0:n))
    I, J, V = findnz(sparse(P))
    return Dict{String,Any}(
        "n" => n, "rows" => Int.(perm[I]) .- 1, "cols" => Int.(perm[J]) .- 1, "vals" => V
    )
end

job = JSON.parsefile(ARGS[1]; null=nothing)
res = if job["mode"] == "filter_columns"
    eval_filter_columns(job)
elseif job["mode"] == "compliance"
    eval_compliance(job)
elseif job["mode"] == "gradcheck"
    eval_gradcheck(job)
elseif job["mode"] == "filter_matrix"
    eval_filter_matrix(job)
else
    error("unknown mode $(job["mode"])")
end
res["topopt_version"] = string(pkgversion(TopOpt))
open(ARGS[2], "w") do io
    return JSON.print(io, res)
end
