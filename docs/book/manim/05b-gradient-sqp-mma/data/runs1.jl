using TopOpt, LinearAlgebra, Random, Zygote, Printf, Statistics
const OUT = @__DIR__
function section(f, name)
    t = time()
    try
        f()
        println("OK ", name, " ", round(time() - t; digits=1), " s")
    catch err
        println("FAILED ", name)
        showerror(stdout, err, catch_backtrace())
        println()
    end
    return flush(stdout)
end

# ---------------- 1. gradient check on a filtered compliance ----------------
section("gradcheck") do
    problem = PointLoadCantilever((40, 20), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
    comp = ComplianceFun(solver)
    filt = DensityFilterFun(solver; rmin=2.0)
    obj = x -> comp(filt(PseudoDensities(x)))
    Random.seed!(1)
    n = length(solver.vars)
    x = 0.3 .+ 0.4 .* rand(n)
    d = randn(n)
    d ./= norm(d)
    g = Zygote.gradient(obj, x)[1]
    gd = dot(g, d)
    open(joinpath(OUT, "gradcheck.csv"), "w") do io
        println(io, "h,central,forward,adjoint,relerr_c,relerr_f")
        f0 = obj(x)
        for k in 1:0.5:11
            h = 10.0^(-k)
            fc = (obj(x .+ h .* d) - obj(x .- h .* d)) / (2h)
            ff = (obj(x .+ h .* d) - f0) / h
            @printf(
                io,
                "%.3e,%.12e,%.12e,%.12e,%.3e,%.3e\n",
                h,
                fc,
                ff,
                gd,
                abs(fc - gd) / abs(gd),
                abs(ff - gd) / abs(gd)
            )
        end
    end
    return println("n=$n obj=$(obj(x)) gd=$gd")
end

# ---------------- 2. MMA experiments on a cantilever ----------------
const NELS = (60, 20)
const V = 0.4
function setup(E=1.0)
    problem = PointLoadCantilever(NELS, (1.0, 1.0), E, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    filt = DensityFilterFun(solver; rmin=2.0)
    obj = x -> comp(filt(PseudoDensities(x)))
    constr = x -> vol(filt(PseudoDensities(x))) - V
    return solver, obj, constr, filt
end

function writerun(name, recs)
    open(joinpath(OUT, "run_$name.csv"), "w") do io
        println(io, "k,f,g,kkt,infeas")
        for (k, r) in enumerate(recs)
            @printf(io, "%d,%.10e,%.10e,%.6e,%.6e\n", k - 1, r[1], r[2], r[3], r[4])
        end
    end
end

function mma_run(
    name,
    alg;
    scale=1.0,
    E=1.0,
    s_incr=1.2,
    s_decr=0.7,
    maxiter=300,
    kkt=1e-4,
    snaps=Int[],
    f=1e-4,
)
    solver, obj, constr, filt = setup(E)
    n = length(solver.vars)
    model = Model(x -> scale * obj(x))
    addvar!(model, zeros(n), ones(n))
    add_ineq_constraint!(model, constr)
    x0 = fill(V, n)
    recs = Any[]
    xs = Any[]
    cb =
        (s; kwargs...) -> begin
            push!(recs, (s.f, s.g[1], s.convstate.kkt_residual, s.convstate.infeas))
            push!(xs, copy(s.x))
        end
    options = MMAOptions(;
        maxiter=maxiter,
        tol=Tolerance(; kkt=kkt, f=f, infeas=1e-4),
        s_incr=s_incr,
        s_decr=s_decr,
    )
    r = optimize(model, alg, x0; options=options, callback=cb)
    writerun(name, recs)
    # true objective of each iterate, sigma reconstruction and snapshots
    open(joinpath(OUT, "run_$(name)_x.csv"), "w") do io
        println(io, "k,c,vol,meansig,change")
        sig = fill(0.5, n)
        prev = Any[]
        for (k, x) in enumerate(xs)
            if length(prev) >= 2 && k >= 4
                x1, x2 = prev[end], prev[end - 1]
                for j in 1:n
                    if x[j] == x1[j] || x1[j] == x2[j]
                    elseif xor(x[j] > x1[j], x1[j] > x2[j])
                        sig[j] *= s_decr
                    else
                        sig[j] *= s_incr
                    end
                    sig[j] = clamp(sig[j], 0.01, 10.0)
                end
            end
            ch = k > 1 ? maximum(abs.(x .- xs[k - 1])) : 0.0
            @printf(
                io,
                "%d,%.10e,%.10e,%.6e,%.6e\n",
                k - 1,
                obj(x),
                constr(x) + V,
                mean(sig),
                ch
            )
            push!(prev, x)
        end
    end
    for s in snaps
        s + 1 <= length(xs) || continue
        open(joinpath(OUT, "snap_$(name)_$s.txt"), "w") do io
            return println(io, join(filt(PseudoDensities(xs[s + 1])).x, " "))
        end
    end
    open(joinpath(OUT, "snap_$(name)_final.txt"), "w") do io
        return println(io, join(filt(PseudoDensities(r.minimizer)).x, " "))
    end
    return println(
        name,
        ": calls=",
        length(recs),
        " final obj=",
        obj(r.minimizer),
        " fcalls=",
        r.fcalls,
    )
end

section("mma87") do ;
    return mma_run("mma87", MMA87(); snaps=[1, 5, 10, 20, 40])
end
section("mma02") do ;
    return mma_run("mma02", MMA02())
end
for (si, sd) in ((1.05, 0.7), (1.5, 0.7), (1.2, 0.5), (1.2, 0.9))
    section("sweep $si $sd") do ;
        return mma_run("sweep_$(si)_$(sd)", MMA87(); s_incr=si, s_decr=sd)
    end
end
section("scaled") do
    mma_run("si", MMA87(); E=210e9)            # raw SI-like modulus: compliance ~ 1e-10
    solver, obj, constr, filt = setup(1.0)
    c0 = obj(fill(V, length(solver.vars)))
    mma_run("norm", MMA87(); scale=1 / c0)
    return mma_run("x1000", MMA87(); scale=1000.0)
end

# ---------------- 3. OC and projected gradient with the same model ----------------
function vol_bisect(xnew_of_lam, constr)
    l1, l2 = 0.0, 1e9
    xn = xnew_of_lam(0.5 * (l1 + l2))
    while (l2 - l1) / (l1 + l2 + 1e-30) > 1e-6
        lm = 0.5 * (l1 + l2)
        xn = xnew_of_lam(lm)
        constr(xn) > 0 ? (l1 = lm) : (l2 = lm)
    end
    return xn
end
section("oc") do
    solver, obj, constr, filt = setup()
    n = length(solver.vars)
    x = fill(V, n)
    recs = Any[]
    for it in 1:300
        c, gc = Zygote.withgradient(obj, x)
        gc = gc[1]
        gv = Zygote.gradient(constr, x)[1]
        push!(recs, (c, constr(x), 0.0, max(constr(x), 0)))
        B = max.(-gc, 0) ./ gv
        xn = vol_bisect(
            l -> clamp.(x .* sqrt.(B ./ l), max.(0, x .- 0.2), min.(1, x .+ 0.2)), constr
        )
        ch = maximum(abs.(xn .- x))
        x = xn
        ch < 0.01 && it > 5 && break
    end
    writerun("oc", recs)
    return println("oc final ", obj(x), " iters ", length(recs))
end
section("pgrad") do
    solver, obj, constr, filt = setup()
    n = length(solver.vars)
    x = fill(V, n)
    recs = Any[]
    for it in 1:300
        c, gc = Zygote.withgradient(obj, x)
        gc = gc[1]
        push!(recs, (c, constr(x), 0.0, max(constr(x), 0)))
        step = 0.2 / maximum(abs.(gc))           # largest move 0.2
        xn = vol_bisect(l -> clamp.(x .- step .* gc .- l, 0.0, 1.0), constr)
        ch = maximum(abs.(xn .- x))
        x = xn
        ch < 0.01 && it > 5 && break
    end
    writerun("pgrad", recs)
    return println("pgrad final ", obj(x), " iters ", length(recs))
end

# ---------------- 4. BESO / GESO / SIMP on the half MBB ----------------
section("binary") do
    problem = HalfMBB((120, 40), (1.0, 1.0), 1.0, 0.3, 1.0)
    solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
    comp = ComplianceFun(solver)
    volfrac = VolumeFun(solver)
    sensfilter = SensFilterFun(solver; rmin=3.0)
    n = length(solver.vars)
    ev_solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
    evc = ComplianceFun(ev_solver)
    evaluate(t) = evc(PseudoDensities(Float64.(t)))
    beso = BESO(comp, volfrac, 0.5, sensfilter)
    t = time()
    rb = beso(ones(n))
    tb = time() - t
    open(joinpath(OUT, "bin_beso.txt"), "w") do io
        return println(io, join(Float64.(rb.topology), " "))
    end
    println("BESO c=", evaluate(rb.topology), " fevals=", rb.fevals, " t=", tb)
    for seed in (1, 2)
        Random.seed!(seed)
        geso = GESO(comp, volfrac, 0.5, sensfilter)
        t = time()
        rg = geso(ones(n))
        tg = time() - t
        open(joinpath(OUT, "bin_geso$seed.txt"), "w") do io
            return println(io, join(Float64.(rg.topology), " "))
        end
        println("GESO$seed c=", evaluate(rg.topology), " fevals=", rg.fevals, " t=", tg)
    end
    # SIMP + MMA87 with a density filter of the same radius
    filt = DensityFilterFun(ev_solver; rmin=3.0)
    vol2 = VolumeFun(ev_solver)
    obj = x -> evc(filt(PseudoDensities(x)))
    constr = x -> vol2(filt(PseudoDensities(x))) - 0.5
    model = Model(obj)
    addvar!(model, zeros(n), ones(n))
    add_ineq_constraint!(model, constr)
    cnt = Ref(0)
    t = time()
    r = optimize(
        model,
        MMA87(),
        fill(0.5, n);
        options=MMAOptions(; maxiter=300, tol=Tolerance(; kkt=1e-4, f=1e-4)),
        callback=(s; kw...) -> (cnt[] += 1),
    )
    ts = time() - t
    xp = filt(PseudoDensities(r.minimizer)).x
    open(joinpath(OUT, "bin_simp.txt"), "w") do io
        return println(io, join(xp, " "))
    end
    xt = Float64.(xp .> 0.5)
    return println(
        "SIMP c=",
        obj(r.minimizer),
        " thresholded c=",
        evaluate(xt),
        " volthr=",
        mean(xt),
        " iters=",
        cnt[],
        " t=",
        ts,
    )
end
