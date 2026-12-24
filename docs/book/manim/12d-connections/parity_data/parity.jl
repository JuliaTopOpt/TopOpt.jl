# Run from the TopOpt.jl repository root with: julia --project=. docs/book/manim/12d-connections/parity_data/parity.jl
# Same-problem comparison: sharp boundary-evolution drivers vs differentiable
# nodal map (two interface widths) vs SIMP, on the 40x20 plane-stress cantilever
# used in the level-set tutorial.  Extends the original parity.jl (which only
# compared the three boundary variants).
using TopOpt, DelimitedFiles, LinearAlgebra, Zygote, Printf
const LS = TopOpt.LevelSet
const OL = TopOpt.OpenLSTO
out = @__DIR__  # CSVs are written next to this script
mkpath(out)
nelx, nely = 40, 20
problem = ElasticityProblem(
    RectilinearGrid((nelx, nely), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads=[((40.0, 10.0), (0.0, -0.5))],
    planestress=true,
)
holecoords = [
    (8, 4), (16, 4), (24, 4), (12, 8), (20, 8), (28, 8), (8, 12), (16, 12), (24, 12)
]
holes = [OL.LevelSetHole(x, y, 2) for (x, y) in holecoords]
N = 60
Vmax = 0.5

# common yardstick: linear area-fraction stiffness, xmin = 1e-3
evsolver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=LinearPenaltyFun{Float64}())
evcomp = ComplianceFun(evsolver)
evvol = VolumeFun(evsolver)
ferrite(αls) = LS.to_ferrite_cells(problem, αls)
lsorder(αf) = LS.to_level_set_cells(problem, αf)
cmodel(αf) = evcomp(PseudoDensities(αf))
cthresh(αf) = evcomp(PseudoDensities(Float64.(αf .> 0.5)))
grayness(αf) = 4 * sum(αf .* (1 .- αf)) / length(αf)

summary = IOBuffer()
function row(name, αf, iters, secs, own)
    s = @sprintf(
        "%-14s iters=%3d  time=%6.2fs  own_obj=%9.4f  C_lin=%9.4f  C_thr=%9.4f  vol=%.4f  gray=%.4f",
        name,
        iters,
        secs,
        own,
        cmodel(αf),
        cthresh(αf),
        evvol(PseudoDensities(αf)),
        grayness(αf)
    )
    println(s)
    return println(summary, s)
end

# ---------------- boundary drivers ----------------
# warm-up (compilation) so the timings below are run times
OL.compliance_minimization(; nelx, nely, holes, max_iterations=2, verbose=false)
LS.compliance_minimization(problem; holes, max_iterations=2, verbose=false)
LS.compliance_minimization(
    problem; holes, max_iterations=2, verbose=false, sensitivity_mapping=:local_perturbation
)

t = time();
old = OL.compliance_minimization(; nelx, nely, holes, max_iterations=N, verbose=false);
t_old = time() - t
t = time();
new = LS.compliance_minimization(problem; holes, max_iterations=N, verbose=false);
t_new = time() - t
t = time();
lp = LS.compliance_minimization(
    problem; holes, max_iterations=N, verbose=false, sensitivity_mapping=:local_perturbation
);
t_lp = time() - t
for (name, r) in (("openlsto", old), ("shared_gauss", new), ("shared_lp", lp))
    writedlm(joinpath(out, "$(name)_hist.csv"), hcat(r.objectives, r.areas), ',')
end
n = min(length(old.objectives), length(new.objectives))
d = maximum(abs.(old.objectives[1:n] .- new.objectives[1:n]) ./ abs.(old.objectives[1:n]))
println(summary, "openlsto vs shared max rel objective difference over $n iters: ", d)
println("openlsto vs shared max rel objective difference: ", d)
println(
    summary,
    "boundary final objectives: ",
    old.objectives[end],
    " ",
    new.objectives[end],
    " ",
    lp.objectives[end],
)
println(
    summary,
    "boundary final areas: ",
    old.areas[end],
    " ",
    new.areas[end],
    " ",
    lp.areas[end],
)

α_new = ferrite(LS.area_fractions(new))
α_lp = ferrite(LS.area_fractions(lp))
writedlm(joinpath(out, "shared_gauss_alpha.csv"), LS.area_fractions(new), ',')
writedlm(joinpath(out, "shared_lp_alpha.csv"), LS.area_fractions(lp), ',')
row("boundary_gauss", α_new, length(new.objectives), t_new, new.objectives[end])
row("boundary_lp", α_lp, length(lp.objectives), t_lp, lp.objectives[end])

# filmstrip and one-step snapshots of the boundary driver
for k in (0, 1, 5, 15, 30)
    r = LS.compliance_minimization(problem; holes, max_iterations=k, verbose=false)
    writedlm(joinpath(out, "boundary_alpha_it$(k).csv"), LS.area_fractions(r), ',')
end

# ---------------- nodal map, MMA ----------------
function run_mma(obj, con, x0, lo, hi; maxiter)
    model = Model(obj)
    addvar!(model, lo, hi)
    add_ineq_constraint!(model, con)
    options = MMAOptions(;
        maxiter, tol=Nonconvex.Tolerance(; x=1e-4, f=1e-4, kkt=1e-3), verbose=false
    )
    hist = Vector{Vector{Float64}}()
    r = optimize(
        model, MMA87(), x0; options, callback=(s; kwargs...) -> push!(hist, copy(s.x))
    )
    return r, hist
end

sd0 = LS.initial_signed_distance(problem, [(x, y, 2.0) for (x, y) in holecoords])
writedlm(joinpath(out, "sd0.csv"), sd0, ',')
for (tag, b) in (("nodal_b05", 0.5), ("nodal_b2", 2.0))
    rep = LS.SignedDistanceDensityMap(problem; interface_width=b)
    pb = rep.phi_bound
    obj = x -> evcomp(rep(x))
    con = x -> evvol(rep(x)) - Vmax
    x0 = clamp.(sd0, -pb, pb)
    lo, hi = fill(-pb, length(x0)), fill(pb, length(x0))
    run_mma(obj, con, x0, lo, hi; maxiter=2)  # warm-up
    t = time()
    r, hist = run_mma(obj, con, x0, lo, hi; maxiter=150)
    tt = time() - t
    ch = [obj(x) for x in hist]
    vh = [evvol(rep(x)) for x in hist]
    writedlm(joinpath(out, "$(tag)_hist.csv"), hcat(ch, vh), ',')
    xf = r.minimizer
    αf = rep(xf).x
    writedlm(joinpath(out, "$(tag)_phi.csv"), xf, ',')
    writedlm(joinpath(out, "$(tag)_alpha.csv"), lsorder(αf), ',')
    writedlm(joinpath(out, "$(tag)_alpha_it0.csv"), lsorder(rep(x0).x), ',')
    for k in (1, 5, 15, 30)
        k <= length(hist) &&
            writedlm(joinpath(out, "$(tag)_alpha_it$(k).csv"), lsorder(rep(hist[k]).x), ',')
        k <= length(hist) && writedlm(joinpath(out, "$(tag)_phi_it$(k).csv"), hist[k], ',')
    end
    g = Zygote.gradient(obj, xf)[1]
    writedlm(joinpath(out, "$(tag)_grad_final.csv"), g, ',')
    g0 = Zygote.gradient(obj, x0)[1]
    writedlm(joinpath(out, "$(tag)_grad_it0.csv"), g0, ',')
    atb = count(abs.(xf) .>= pb * (1 - 1e-6))
    println(
        summary,
        "$tag: phi_bound=$pb  nodes at bound=$atb of $(length(xf))  max|g|=$(maximum(abs, g))  frac(|g|<1e-3 max)=$(count(abs.(g) .< 1e-3 * maximum(abs, g)) / length(g))",
    )
    row(tag, αf, length(hist), tt, obj(xf))
end

# ---------------- SIMP (p = 3, density filter rmin = 2), MMA ----------------
simpsolver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
simpcomp = ComplianceFun(simpsolver)
simpvol = VolumeFun(simpsolver)
filt = DensityFilterFun(simpsolver; rmin=2.0)
sobj = x -> simpcomp(filt(PseudoDensities(x)))
scon = x -> simpvol(filt(PseudoDensities(x))) - Vmax
nd = length(simpsolver.vars)
run_mma(sobj, scon, fill(Vmax, nd), zeros(nd), ones(nd); maxiter=2)
t = time();
r, hist = run_mma(sobj, scon, fill(Vmax, nd), zeros(nd), ones(nd); maxiter=150);
ts = time() - t
writedlm(
    joinpath(out, "simp_hist.csv"),
    hcat([sobj(x) for x in hist], [scon(x) + Vmax for x in hist]),
    ',',
)
αs = filt(PseudoDensities(r.minimizer)).x
writedlm(joinpath(out, "simp_alpha.csv"), lsorder(αs), ',')
row("simp_p3", αs, length(hist), ts, sobj(r.minimizer))

write(joinpath(out, "summary.txt"), String(take!(summary)))
println("done")
