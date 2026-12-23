# Run with: julia --project=<TopOpt.jl 0.17.4 env> extra.jl. Set OUT below to this directory.
# ladder.jl: steps 1-4 with timings; ladder2.jl: step 5 and the 160x80 complete loop; extra.jl: FD sweeps and the infeasible run.
using TopOpt, Zygote, ChainRulesCore, DelimitedFiles, LinearAlgebra, Random
const OUT = "/home/mmm/.claude/jobs/1e918169/tmp/agent-practice/out"
mkpath(OUT)
log(s...) = (println(s...); flush(stdout))

problem = PointLoadCantilever((60, 20), (1.0, 1.0), 1.0, 0.3, 1.0)
n = 1200

# --- finite-difference step sweep: coordinate 37 and a random unit direction
function sweep(tag, f, x)
    g = Zygote.gradient(f, x)[1]
    Random.seed!(7)
    d = randn(n)
    d ./= norm(d)
    e = zeros(n)
    e[37] = 1.0
    rows = []
    for k in 1:0.5:10
        h = 10.0^(-k)
        cd_e = (f(x .+ h .* e) - f(x .- h .* e)) / (2h)
        cd_d = (f(x .+ h .* d) - f(x .- h .* d)) / (2h)
        fw_d = (f(x .+ h .* d) - f(x)) / h
        gd = dot(g, d)
        push!(
            rows,
            [
                h,
                abs(cd_e - g[37]) / abs(g[37]),
                abs(cd_d - gd) / abs(gd),
                abs(fw_d - gd) / abs(gd),
            ],
        )
    end
    M = reduce(hcat, rows)'
    writedlm(joinpath(OUT, "fdsweep_$(tag).txt"), M)
    i = argmin(M[:, 3])
    log(
        "SWEEP ",
        tag,
        " f=",
        f(x),
        " best central(dir) relerr=",
        M[i, 3],
        " at h=",
        M[i, 1],
        "; coord37 at h=1e-6: ",
        M[findfirst(r -> isapprox(r, 1e-6), M[:, 1]), 2],
        "; best coord37 ",
        minimum(M[:, 2]),
        " at h=",
        M[argmin(M[:, 2]), 1],
    )
    for r in eachrow(M)
        log("   h=", r[1], "  coord37=", r[2], "  dir=", r[3], "  fwd=", r[4])
    end
end

s1 = FEASolver(DirectSolver, problem; xmin=1e-3)
c1 = ComplianceFun(s1)
sweep("p1", y -> c1(PseudoDensities(y)), fill(0.5, n))

s3 = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
c3 = ComplianceFun(s3);
flt = DensityFilterFun(s3; rmin=2.0)
sweep("p3filt", y -> c3(flt(PseudoDensities(y))), fill(0.5, n))
Random.seed!(3)
sweep("p3filt_rand", y -> c3(flt(PseudoDensities(y))), clamp.(0.2 .+ 0.8 .* rand(n), 0, 1))

# --- pathological: infeasible compliance bound (volume minimization, c <= 0.8 c_solid)
s = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
comp = ComplianceFun(s);
vol = VolumeFun(s);
filter = DensityFilterFun(s; rmin=2.0)
s.vars .= 1.0;
s();
csolid = dot(s.u, s.globalinfo.f)
for (tag, cmax) in (("infeas", 0.8 * csolid), ("feas", 2.0 * csolid))
    hv = Float64[]
    hc = Float64[]
    function vobj(x)
        xf = filter(PseudoDensities(x))
        v = vol(xf)
        ChainRulesCore.ignore_derivatives() do
            push!(hv, v)
            return push!(hc, comp(xf))
        end
        return v
    end
    ccon(x) = comp(filter(PseudoDensities(x))) - cmax
    model = Model(vobj)
    addvar!(model, zeros(n), ones(n))
    add_ineq_constraint!(model, ccon)
    t = @elapsed r = optimize(
        model,
        MMA87(),
        fill(1.0, n);
        options=MMAOptions(; maxiter=150, tol=Tolerance(; kkt=1e-4, f=1e-4)),
    )
    writedlm(joinpath(OUT, "path_$(tag).txt"), hcat(1:length(hv), hv, hc))
    writedlm(
        joinpath(OUT, "path_$(tag)_final.txt"),
        reshape(Vector{Float64}(filter(PseudoDensities(r.minimizer)).x), 60, 20),
    )
    log(
        "PATH ",
        tag,
        " csolid=",
        csolid,
        " cmax=",
        cmax,
        " evals=",
        length(hv),
        " final vol=",
        hv[end],
        " final c=",
        hc[end],
        " min c seen=",
        minimum(hc),
        " t=",
        round(t; digits=1),
    )
end
log("DONE")
