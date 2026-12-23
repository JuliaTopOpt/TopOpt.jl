# Run with: julia --project=<TopOpt.jl 0.17.4 env> ladder.jl. Set OUT below to this directory.
# ladder.jl: steps 1-4 with timings; ladder2.jl: step 5 and the 160x80 complete loop; extra.jl: FD sweeps and the infeasible run.
using TopOpt, Zygote, ChainRulesCore, DelimitedFiles, LinearAlgebra
const OUT = "/home/mmm/.claude/jobs/1e918169/tmp/agent-practice/out"
mkpath(OUT)
log(s...) = (println(s...); flush(stdout))
log(
    "julia ",
    VERSION,
    " threads=",
    Threads.nthreads(),
    " BLAS threads=",
    BLAS.get_num_threads(),
)
log("cpu ", Sys.cpu_info()[1].model, " ncpu=", Sys.CPU_THREADS)
gray(x) = count(t -> 0.1 < t < 0.9, x) / length(x)
mnd(x) = 4 * sum(x .* (1 .- x)) / length(x)

function step1()
    problem = PointLoadCantilever((60, 20), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3)
    solver.vars .= 1.0
    solver()
    return problem, solver, maximum(abs, solver.u), dot(solver.u, solver.globalinfo.f)
end
t = @elapsed (problem, solver, umax, c1) = step1()
log("STEP1 first-call t=", round(t; digits=2), " max|u|=", umax, " c(solid)=", c1)
t = @elapsed (problem, solver, umax, c1) = step1()
log("STEP1 warm t=", round(t; digits=3))

function step2(solver)
    comp = ComplianceFun(solver)
    n = length(solver.vars)
    x = fill(0.5, n)
    c = comp(PseudoDensities(x))
    g = Zygote.gradient(y -> comp(PseudoDensities(y)), x)[1]
    e = zeros(n)
    e[37] = 1.0
    h = 1e-6
    fd = (comp(PseudoDensities(x .+ h .* e)) - comp(PseudoDensities(x .- h .* e))) / (2h)
    return c, g[37], fd
end
t = @elapsed (c, g37, fd) = step2(solver)
log(
    "STEP2 first-call t=",
    round(t; digits=2),
    " c(x=0.5,p=1)=",
    c,
    " g37=",
    g37,
    " fd=",
    fd,
    " relerr=",
    abs(g37 - fd) / abs(fd),
)
t = @elapsed step2(solver)
log("STEP2 warm t=", round(t; digits=3))

function step3(problem)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
    comp = ComplianceFun(solver)
    filter = DensityFilterFun(solver; rmin=2.0)
    n = length(solver.vars)
    f(y) = comp(filter(PseudoDensities(y)))
    x = fill(0.5, n)
    g = Zygote.gradient(f, x)[1]
    e = zeros(n)
    e[37] = 1.0
    h = 1e-6
    fd = (f(x .+ h .* e) - f(x .- h .* e)) / (2h)
    return f(x), g[37], fd
end
t = @elapsed (c3, g3, fd3) = step3(problem)
log(
    "STEP3 first-call t=",
    round(t; digits=2),
    " c(x=0.5,p=3,filtered)=",
    c3,
    " g37=",
    g3,
    " fd=",
    fd3,
    " relerr=",
    abs(g3 - fd3) / abs(fd3),
)

# MMA loop with per-evaluation history recording
function mma_run(
    problem, nelx, nely; p=3.0, maxiter=200, x0=nothing, solver=nothing, tag="run"
)
    solver === nothing &&
        (solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(p)))
    setpenalty!(solver, p)
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    filter = DensityFilterFun(solver; rmin=2.0)
    n = nelx * nely
    hist = Float64[]
    vhist = Float64[]
    ghist = Float64[]
    snaps = Dict{Int,Vector{Float64}}()
    function obj(x)
        xf = filter(PseudoDensities(x))
        c = comp(xf)
        ChainRulesCore.ignore_derivatives() do
            push!(hist, c)
            xp = Vector{Float64}(xf.x)
            push!(vhist, sum(xp) / n)
            push!(ghist, gray(xp))
            k = length(hist)
            if k in (1, 2, 3, 5, 10, 20, 40, 60, 80, 100, 150)
                snaps[k] = xp
            end
        end
        return c
    end
    con(x) = vol(filter(PseudoDensities(x))) - 0.5
    model = Model(obj)
    addvar!(model, zeros(n), ones(n))
    add_ineq_constraint!(model, con)
    x0 === nothing && (x0 = fill(0.5, n))
    r = optimize(
        model,
        MMA87(),
        x0;
        options=MMAOptions(; maxiter=maxiter, tol=Tolerance(; kkt=1e-4, f=1e-4)),
    )
    xp = Vector{Float64}(filter(PseudoDensities(r.minimizer)).x)
    return r, xp, hist, vhist, ghist, snaps, solver
end

function save_run(tag, nelx, nely, r, xp, hist, vhist, ghist, snaps)
    writedlm(joinpath(OUT, "$(tag)_final.txt"), reshape(xp, nelx, nely))
    writedlm(joinpath(OUT, "$(tag)_hist.txt"), hcat(1:length(hist), hist, vhist, ghist))
    for (k, v) in snaps
        writedlm(joinpath(OUT, "$(tag)_snap$(k).txt"), reshape(v, nelx, nely))
    end
    log(uppercase(tag), " fields=", fieldnames(typeof(r)))
    return log(
        uppercase(tag),
        " minimum=",
        r.minimum,
        " vol=",
        sum(xp) / length(xp),
        " gray=",
        gray(xp),
        " Mnd=",
        mnd(xp),
        " obj-evals=",
        length(hist),
        " fcalls=",
        hasproperty(r, :fcalls) ? r.fcalls : -1,
        " converged=",
        hasproperty(r, :convstate) ? r.convstate.converged : "?",
    )
end

t = @elapsed (r, xp, h, vh, gh, sn, _) = mma_run(problem, 60, 20; maxiter=200)
log("STEP4 first-call t=", round(t; digits=2))
t = @elapsed (r, xp, h, vh, gh, sn, _) = mma_run(problem, 60, 20; maxiter=200)
log("STEP4 warm t=", round(t; digits=2))
save_run("step4", 60, 20, r, xp, h, vh, gh, sn)

# Step 5: continuation p = 1, 1.5, 2, 2.5, 3 with warm starts
t5 = @elapsed begin
    x = fill(0.5, 60 * 20)
    solver5 = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(1.0))
    allh = Float64[]
    marks = Int[]
    local rr, xpp
    for p in (1.0, 1.5, 2.0, 2.5, 3.0)
        rr, xpp, hh, vv, gg, ss, _ = mma_run(
            problem, 60, 20; p=p, maxiter=200, x0=x, solver=solver5
        )
        append!(allh, hh)
        push!(marks, length(allh))
        log(
            "STEP5 p=",
            p,
            " c=",
            rr.minimum,
            " evals=",
            length(hh),
            " gray=",
            gray(xpp),
            " Mnd=",
            mnd(xpp),
        )
        writedlm(joinpath(OUT, "step5_p$(p)_final.txt"), reshape(xpp, 60, 20))
        x = rr.minimizer
    end
    writedlm(joinpath(OUT, "step5_hist.txt"), allh)
    writedlm(joinpath(OUT, "step5_marks.txt"), marks)
end
log("STEP5 total t=", round(t5; digits=2))

# Full 160x80 complete loop, exactly as printed in the chapter (maxiter=100)
problem = PointLoadCantilever((160, 80), (1.0, 1.0), 1.0, 0.3, 1.0)
GC.gc()
t = @elapsed (r, xp, h, vh, gh, sn, _) = mma_run(problem, 160, 80; maxiter=100)
log("FULL t=", round(t; digits=2), " maxrss_MB=", round(Sys.maxrss() / 2^20; digits=0))
save_run("full", 160, 80, r, xp, h, vh, gh, sn)
log("DONE")
