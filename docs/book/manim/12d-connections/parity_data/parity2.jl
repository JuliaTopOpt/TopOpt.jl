# Run from the TopOpt.jl repository root with: julia --project=. docs/book/manim/12d-connections/parity_data/parity2.jl
# Follow-up runs: (1) the nodal map with a penalized (p = 3) stiffness, to test
# whether the gray designs of the linear nodal map come from the missing
# penalty; (2) the OpenLSTO-mapping boundary driver started from a full block
# with and without hole nucleation; (3) the level-set/Ferrite cell permutation
# on a 3 x 2 grid.
using TopOpt, DelimitedFiles, LinearAlgebra, Printf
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
Vmax = 0.5
evsolver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=LinearPenaltyFun{Float64}())
evcomp = ComplianceFun(evsolver)
evvol = VolumeFun(evsolver)
lsorder(αf) = LS.to_level_set_cells(problem, αf)
ferrite(αls) = LS.to_ferrite_cells(problem, αls)
cthresh(αf) = evcomp(PseudoDensities(Float64.(αf .> 0.5)))
grayness(αf) = 4 * sum(αf .* (1 .- αf)) / length(αf)
summary = IOBuffer()
say(s) = (println(s); println(summary, s))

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

# (0) first iterates of the linear nodal map, b = 0.5 (hist[1] is the start x0)
let rep = LS.SignedDistanceDensityMap(problem; interface_width=0.5), pb = rep.phi_bound
    obj = x -> evcomp(rep(x))
    con = x -> evvol(rep(x)) - Vmax
    x0 = clamp.(sd0, -pb, pb)
    r, hist = run_mma(obj, con, x0, fill(-pb, length(x0)), fill(pb, length(x0)); maxiter=4)
    for k in 1:min(4, length(hist))
        writedlm(
            joinpath(out, "nodal_b05_iterate$(k - 1)_alpha.csv"),
            lsorder(rep(hist[k]).x),
            ',',
        )
        say(
            @sprintf(
                "nodal_b05 iterate %d: C_lin=%9.4f vol=%.4f",
                k - 1,
                obj(hist[k]),
                evvol(rep(hist[k]))
            ),
        )
    end
end

# (1) nodal map, b = 0.5, stiffness alpha^3
psolver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
pcomp = ComplianceFun(psolver)
pvol = VolumeFun(psolver)
rep = LS.SignedDistanceDensityMap(problem; interface_width=0.5)
pb = rep.phi_bound
obj = x -> pcomp(rep(x))
con = x -> pvol(rep(x)) - Vmax
x0 = clamp.(sd0, -pb, pb)
run_mma(obj, con, x0, fill(-pb, length(x0)), fill(pb, length(x0)); maxiter=2)
t0 = time()
r, hist = run_mma(obj, con, x0, fill(-pb, length(x0)), fill(pb, length(x0)); maxiter=150)
tt = time() - t0
αf = rep(r.minimizer).x
writedlm(joinpath(out, "nodal_b05_p3_alpha.csv"), lsorder(αf), ',')
writedlm(joinpath(out, "nodal_b05_p3_phi.csv"), r.minimizer, ',')
writedlm(
    joinpath(out, "nodal_b05_p3_hist.csv"),
    hcat([obj(x) for x in hist], [pvol(rep(x)) for x in hist]),
    ',',
)
say(
    @sprintf(
        "nodal_b05_p3   iters=%3d time=%6.2fs own_obj(p=3)=%9.4f C_lin=%9.4f C_thr=%9.4f vol=%.4f gray=%.4f",
        length(hist),
        tt,
        obj(r.minimizer),
        evcomp(PseudoDensities(αf)),
        cthresh(αf),
        evvol(PseudoDensities(αf)),
        grayness(αf)
    ),
)

# (2) boundary driver from a full block, without / with hole nucleation
for (tag, hn) in (("nohn", false), ("hn", true))
    for k in (10, 30, 60, 100)
        res = LS.compliance_minimization(
            problem;
            holes=OL.LevelSetHole[],
            max_iterations=k,
            verbose=false,
            hole_nucleation=hn,
        )
        writedlm(
            joinpath(out, "block_$(tag)_alpha_it$(k).csv"), LS.area_fractions(res), ','
        )
        if k == 100
            writedlm(
                joinpath(out, "block_$(tag)_hist.csv"), hcat(res.objectives, res.areas), ','
            )
            αb = ferrite(LS.area_fractions(res))
            say(
                @sprintf(
                    "block_%s it=%d own_obj=%9.4f area=%.4f C_lin=%9.4f C_thr=%9.4f gray=%.4f",
                    tag,
                    length(res.objectives),
                    res.objectives[end],
                    res.areas[end],
                    evcomp(PseudoDensities(αb)),
                    cthresh(αb),
                    grayness(αb)
                ),
            )
        end
    end
end

# (3) permutation on a 3 x 2 grid
p32 = ElasticityProblem(
    RectilinearGrid((3, 2), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads=[((3.0, 1.0), (0.0, -1.0))],
    planestress=true,
)
perm = LS.level_set_cell_permutation(p32)
say("perm 3x2 (Ferrite cell c -> level-set cell perm[c]): " * string(perm))
grid = p32.ch.dh.grid
for c in 1:length(grid.cells)
    cx = sum(grid.nodes[n].x[1] for n in grid.cells[c].nodes) / 4
    cy = sum(grid.nodes[n].x[2] for n in grid.cells[c].nodes) / 4
    say("  ferrite cell $c centroid ($cx, $cy)")
end
perm40 = LS.level_set_cell_permutation(problem)
say("perm 40x20 is identity: $(perm40 == collect(1:800)); first 8: $(perm40[1:8])")
write(joinpath(out, "summary2.txt"), String(take!(summary)))
println("done")
