# Computes the data for the TOBS chapter figures (06-tobs) with TopOpt.jl and
# NonconvexTOBS, using the setup of docs/tutorials/tobs.qmd: 80 x 50 cantilever,
# SIMP exponent 3, x_min = 1e-3, sensitivity filter with rmin = 3 (the analysis
# sees the binary design itself), volume bound 0.5, eps1 = eps2 = 0.01,
# betaAdd = betaRemove = 0.1, start from the full design.
#
# Usage: julia --project=docs/tutorials tobs_run.jl OUTDIR
# Writes plain-text files; designs are written as images, one line per design,
# rows from the top, '1' = solid.
using TopOpt, NonconvexTOBS, Zygote, LinearAlgebra, Printf
using NonconvexTOBS: JuMP, HiGHS

out = ARGS[1]
mkpath(out)
const NX, NY = 80, 50
const N = NX * NY
V, rmin, xmin, p = 0.5, 3.0, 1e-3, 3.0
eps1, eps2, beta = 0.01, 0.01, 0.1
problem = PointLoadCantilever((NX, NY), (1.0, 1.0), 1.0, 0.3, 1.0)
solver = FEASolver(DirectSolver, problem; xmin=xmin, penalty=PowerPenaltyFun(p))
sfilt = SensFilterFun(solver; rmin=rmin)
comp = ComplianceFun(solver)
obj(x) = comp(sfilt(PseudoDensities(x)))
vol(x) = sum(x) / N

# Element e of the TopOpt mesh is cell (i, j) with e = i + (j - 1) * NX, j = 1 at the bottom.
img(x) = join((x[i + (j - 1) * NX] > 0.5 ? '1' : '0' for j in NY:-1:1 for i in 1:NX))
fimg(v) = join((@sprintf("%.6e", v[i + (j - 1) * NX]) for j in NY:-1:1 for i in 1:NX), ' ')

# TOBS evaluates the objective at the start design more than once and once at the
# end for the report. Every accepted step changes the design, so dropping
# consecutive repeats leaves exactly one entry per iterate.
dedup(xs) = [xs[k] for k in eachindex(xs) if k == 1 || xs[k] != xs[k - 1]]

function run_tobs(x0; maxiter, b=beta, record=true, f=obj, v=vol)
    xs = Vector{Vector{Float64}}()
    rec = x -> begin
        record && Zygote.ignore_derivatives(() -> push!(xs, copy(x)))
        f(x)
    end
    m = Model(rec)
    addvar!(m, zeros(N), ones(N))
    setinteger!(m, 1:N, trues(N))
    add_ineq_constraint!(m, v, V)
    opts = TOBSOptions(; maxiter=maxiter, eps1=eps1, eps2=eps2, betaAdd=b, betaRemove=b)
    r = optimize(m, TOBSAlg(), x0; options=opts)
    return r, xs
end

# 1. The run. TOBS evaluates the objective once per iteration at the current
# design, plus once at the end for the report.
r, xs = run_tobs(ones(N); maxiter=150)
xs = dedup([xs; [r.minimizer]])
open(joinpath(out, "run_x.txt"), "w") do io
    return foreach(x -> println(io, img(x)), xs)
end
open(joinpath(out, "run_hist.txt"), "w") do io
    println(io, "# k compliance volume added removed")
    for (k, x) in enumerate(xs)
        a = k == 1 ? 0 : count((xs[k - 1] .== 0) .& (x .== 1))
        d = k == 1 ? 0 : count((xs[k - 1] .== 1) .& (x .== 0))
        @printf(io, "%d %.6f %.6f %d %d\n", k - 1, comp(PseudoDensities(x)), vol(x), a, d)
    end
end

# 2. Iteration 30: the sensitivities TOBS uses (filtered) and the true gradient.
k30 = 31
x30 = xs[k30]
g_filt = Zygote.gradient(obj, x30)[1]
g_true = Zygote.gradient(x -> comp(PseudoDensities(x)), x30)[1]
g0 = vol(x30)
dg = if V < (1 - eps1) * g0
    -eps1 * g0
elseif V > (1 + eps2) * g0
    eps2 * g0
else
    V - g0
end
open(joinpath(out, "iter30.txt"), "w") do io
    @printf(
        io,
        "# compliance %.6f volume %.6f target_change %.6f\n",
        comp(PseudoDensities(x30)),
        g0,
        dg
    )
    println(io, img(x30))
    println(io, fimg(g_filt))
    return println(io, fimg(g_true))
end

# 3. The same problem with the design filtered instead of the sensitivities
# (density filter rmin = 6), the setup of earlier versions of the
# tutorial. Compliance is reported for the filtered field the analysis uses.
dfilt = DensityFilterFun(solver; rmin=6.0)
obj_d(x) = comp(dfilt(PseudoDensities(x)))
vol_d(x) = sum(dfilt(PseudoDensities(x)).x) / N
rd, xsd = run_tobs(ones(N); maxiter=150, b=0.1, f=obj_d, v=vol_d)
xsd = dedup([xsd; [rd.minimizer]])
open(joinpath(out, "density_filter_run.txt"), "w") do io
    println(io, "# k compliance_of_filtered_field volume_of_filtered_field")
    for (k, x) in enumerate(xsd)
        @printf(io, "%d %.6f %.6f\n", k - 1, obj_d(x), vol_d(x))
    end
    return println(io, img(rd.minimizer))
end

# 4. Accuracy of the linear model on the final binary design: remove the k least
# useful solid elements (by the filtered sensitivity) and compare the predicted
# change (true gradient . dx) with the actual change.
xf = r.minimizer
cf = comp(PseudoDensities(xf))
gt = Zygote.gradient(x -> comp(PseudoDensities(x)), xf)[1]
gf = Zygote.gradient(obj, xf)[1]
solid = findall(xf .== 1)
order = solid[sortperm(-gf[solid])]   # gradients are negative; least negative = least useful
open(joinpath(out, "linearization.txt"), "w") do io
    println(io, "# k predicted_true_gradient predicted_filtered actual")
    for k in (1, 10, 40, 80, 200, 400)
        dx = zeros(N)
        dx[order[1:k]] .= -1
        @printf(
            io,
            "%d %.6f %.6f %.6f\n",
            k,
            dot(gt, dx),
            dot(gf, dx),
            comp(PseudoDensities(xf .+ dx)) - cf
        )
    end
end

# 5. The binary subproblem of iteration 30 (beta = 0.1), built by NonconvexTOBS
# itself and solved by HiGHS with logging on, for the branch-and-bound figure.
let
    jac = reshape(fill(1 / N, N), 1, N)
    m = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_attribute(m, "log_file", joinpath(out, "bnb_highs.log"))
    JuMP.set_attribute(m, "log_to_console", false)
    JuMP.set_time_limit_sec(m, 10.0)
    nt = (targetRelax=(eps1, eps2), constrBounds=[V], betaAdd=beta, betaRemove=beta)
    d = NonconvexTOBS._build_subproblem!(
        m,
        x30,
        [vol(x30) - V],
        jac;
        movelimit=0.0,
        constrRelax=0.0,
        restore=false,
        nt,
        strict=true,
    )
    JuMP.@objective(m, Min, g_filt' * d)
    JuMP.optimize!(m)
end
println(
    "iterations ",
    length(xs) - 1,
    ", final compliance ",
    round(cf; digits=3),
    ", volume ",
    vol(xf),
)
