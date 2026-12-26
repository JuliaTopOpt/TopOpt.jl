# Data for the time-dependent-problems chapter. TopOpt.jl supplies every
# matrix: stiffness and conductivity from its element matrices, consistent
# mass from `element_mass_matrices`, and the nonlinear internal force and
# tangent from `NonlinearFEASolver`. TopOpt.jl has no time integrator, so the
# time-stepping loops (central difference, Newmark, θ-method) are written out
# here, the same way the book writes out its optimality-criteria updates.
#
# Output files (JSON) in the directory given as the first argument:
#   schemes.json    spectral radius and period error of Newmark variants on
#                   ü + ω²u = 0 as functions of Ω = ωΔt;
#   beam.json       step-loaded cantilever: spectrum, critical time step,
#                   tip histories (modal reference, central difference just
#                   below and above Δt_cr, average acceleration at a large Δt);
#   heat.json       cooling square plate: θ-method histories and profiles;
#   nonlinear.json  nonlinear Newmark with Newton iterations: a cantilever
#                   with large deflection, and dynamic snap-through of the
#                   two-bar truss.
using TopOpt, LinearAlgebra, JSON, SparseArrays
using StaticArrays: SVector
const Ferrite = TopOpt.Ferrite

out = ARGS[1]
mkpath(out)
write_json(name, d) = open(io -> JSON.print(io, d, 1), joinpath(out, name), "w")
resid(s, u, λ) = TopOpt.FEA._nonlinear_residual_and_tangent!(s, u, λ)

# ----------------------------------------------------- one Newmark step, SDOF
# Amplification matrix of Newmark(β, γ) on ü + ω²u = 0 in the variables
# (u, Δt·v), built by applying one step to the two unit states.
function newmark_amplification(Ω, β, γ)
    A = zeros(2, 2)
    for k in 1:2
        u, w = k == 1 ? (1.0, 0.0) : (0.0, 1.0)      # w = Δt v
        a = -Ω^2 * u                                   # Δt² ü
        # u⁺ = u + w + (½ − β) a + β a⁺,  a⁺ = −Ω² u⁺
        up = (u + w + (0.5 - β) * a) / (1 + β * Ω^2)
        ap = -Ω^2 * up
        wp = w + (1 - γ) * a + γ * ap
        A[:, k] = [up, wp]
    end
    return A
end
Ωs = 10 .^ range(-1, 2; length=301)
schemes = Dict{String,Any}("Omega" => Ωs)
for (key, β, γ) in (
    ("central", 0.0, 0.5),
    ("average", 0.25, 0.5),
    ("linear", 1 / 6, 0.5),
    ("damped", 0.3025, 0.6),
)
    ρs, Ts = Float64[], Union{Float64,Nothing}[]
    for Ω in Ωs
        λ = eigvals(newmark_amplification(Ω, β, γ))
        push!(ρs, maximum(abs, λ))
        θ = maximum(abs ∘ angle, λ)
        push!(Ts, ρs[end] <= 1 + 1e-12 && θ > 0 ? Ω / θ : nothing)   # T̄/T
    end
    schemes[key] = Dict("beta" => β, "gamma" => γ, "rho" => ρs, "period_ratio" => Ts)
end
write_json("schemes.json", schemes)

# ----------------------------------------------------------- linear cantilever
E, ν, ρm = 1.0, 0.3, 1.0
function beam_mats(nelx, nely, hx; F=1e-3)
    problem = PointLoadCantilever((nelx, nely), (hx, hx), E, ν, F; planestress=true)
    s = NonlinearFEASolver(
        problem;
        model=StVenantKirchhoff(E, ν; planestress=true),
        penalty=PowerPenaltyFun(1.0),
        xmin=1e-3,
        load_steps=1,
    )
    s.vars .= 1.0
    n = length(s.u)
    r1, K = resid(s, zeros(n), 1.0)
    K = Symmetric(Matrix(K))
    f = -r1                                  # internal force is zero at u = 0
    M = zeros(n, n)
    cd = problem.metadata.cell_dofs
    for (e, Me) in enumerate(element_mass_matrices(problem; density=ρm))
        M[cd[:, e], cd[:, e]] .+= Me
    end
    fr = s.free_dofs
    tip = argmax(abs.(f))
    return (;
        problem,
        s,
        K=K[fr, fr],
        M=Symmetric(M[fr, fr]),
        f=f[fr],
        fr,
        tip=findfirst(==(tip), fr),
    )
end

# critical time step against element size (lumped mass)
crit = Dict{String,Any}[]
for (nx, ny, hx) in ((10, 2, 1.0), (20, 4, 0.5), (40, 8, 0.25), (80, 16, 0.125))
    m = beam_mats(nx, ny, hx)
    Ml = Diagonal(vec(sum(m.M; dims=2)))
    ωmax = sqrt(maximum(eigvals(Matrix(m.K), Matrix(Ml))))
    c = sqrt(E / (ρm * (1 - ν^2)))
    push!(
        crit,
        Dict("h" => hx, "omega_max" => ωmax, "dt_cr" => 2 / ωmax, "h_over_c" => hx / c),
    )
    println("h = $hx: ω_max = $ωmax, Δt_cr = $(2 / ωmax), h/c = $(hx / c)")
end

m = beam_mats(40, 8, 0.25)
Ml = Diagonal(vec(sum(m.M; dims=2)))
ev = eigen(Matrix(m.K), Matrix(Ml))
ω = sqrt.(max.(ev.values, 0))
Φ = ev.vectors                            # Φ' Ml Φ = I
ωmax = maximum(ω)
dtcr = 2 / ωmax
T1 = 2π / ω[1]
tend = 2.5 * T1
u_static = m.K \ m.f
modal(t) = Φ * ((Φ' * m.f) ./ ω .^ 2 .* (1 .- cos.(ω .* t)))
println(
    "beam: ω1 = $(ω[1]), ω_max = $ωmax, Δt_cr = $dtcr, T1 = $T1, static tip = $(u_static[m.tip])",
)

function central(dt; blowup=1e3)
    Minv = 1 ./ diag(Ml)
    t, y = [0.0], [0.0]
    uprev = zeros(length(m.f))
    u = 0.5dt^2 .* Minv .* m.f
    push!(t, dt)
    push!(y, u[m.tip])
    while t[end] < tend
        un = 2u .- uprev .+ dt^2 .* Minv .* (m.f .- m.K * u)
        uprev, u = u, un
        push!(t, t[end] + dt)
        push!(y, u[m.tip])
        abs(y[end]) > blowup * abs(u_static[m.tip]) && break
    end
    return t, y
end
function newmark_linear(dt, Mm; β=0.25, γ=0.5)
    Keff = cholesky(Symmetric(Matrix(m.K) + Matrix(Mm) / (β * dt^2)))
    u, v = zeros(length(m.f)), zeros(length(m.f))
    a = Mm \ m.f
    t, y = [0.0], [0.0]
    while t[end] < tend
        rhs = m.f + Mm * (u / (β * dt^2) + v / (β * dt) + (1 / (2β) - 1) * a)
        un = Keff \ rhs
        an = (un - u) / (β * dt^2) - v / (β * dt) - (1 / (2β) - 1) * a
        v = v + dt * ((1 - γ) * a + γ * an)
        u, a = un, an
        push!(t, t[end] + dt)
        push!(y, u[m.tip])
    end
    return t, y
end
tm = collect(range(0, tend; length=1500))
beam = Dict{String,Any}(
    "omega" => ω,
    "omega_max" => ωmax,
    "dt_cr" => dtcr,
    "T1" => T1,
    "static_tip" => u_static[m.tip],
    "crit" => crit,
    "modal" => Dict("t" => tm, "y" => [modal(t)[m.tip] for t in tm]),
)
for (key, fac) in (("cd_below", 0.98), ("cd_above", 1.02))
    t, y = central(fac * dtcr)
    beam[key] = Dict("dt" => fac * dtcr, "t" => t, "y" => y)
    println("$key: steps = $(length(t)), final tip = $(y[end])")
end
for (key, nsteps) in (("nm_coarse", 20), ("nm_fine", 80))
    dt = T1 / nsteps
    t, y = newmark_linear(dt, Ml)
    beam[key] = Dict("dt" => dt, "dt_over_cr" => dt / dtcr, "t" => t, "y" => y)
    println("$key: Δt/Δt_cr = $(dt / dtcr)")
end
write_json("beam.json", beam)

# ------------------------------------------------------------- transient heat
nx = 30
hp = HeatConductionProblem(
    (nx, nx), (1 / nx, 1 / nx), 1.0; Tleft=0.0, Tright=0.0, Ttop=0.0, Tbottom=0.0
)
hs = FEASolver(DirectSolver, hp; xmin=1e-3, penalty=PowerPenaltyFun(1.0))
nd = Ferrite.ndofs(hp.ch.dh)
Kh = zeros(nd, nd)
Ch = zeros(nd)                     # lumped heat capacity (ρc = 1)
cdh = hp.metadata.cell_dofs
for e in axes(cdh, 2)
    Ke = TopOpt.TopOptProblems.rawmatrix(hs.elementinfo.Kes[e])
    Kh[cdh[:, e], cdh[:, e]] .+= Ke
    Ch[cdh[:, e]] .+= (1 / nx)^2 / 4
end
frh = setdiff(1:nd, hp.ch.prescribed_dofs)
Kf, Cf = Kh[frh, frh], Diagonal(Ch[frh])
evh = eigen(Symmetric(Matrix(Kf)), Matrix(Cf))
λh, Ψ = evh.values, evh.vectors
dth = 2 / maximum(λh)
T0 = ones(length(frh))
coords = Ferrite.get_node_coordinate.(Ref(hp.ch.dh.grid), 1:length(hp.ch.dh.grid.nodes))
# DOF → node coordinate (one DOF per node for the scalar field)
dofcoord = Vector{Vector{Float64}}(undef, nd)
for (ci, cell) in enumerate(Ferrite.getcells(hp.ch.dh.grid))
    for (a, d) in enumerate(Ferrite.celldofs(hp.ch.dh, ci))
        dofcoord[d] = collect(coords[cell.nodes[a]])
    end
end
fc = [dofcoord[d] for d in frh]
centre = argmin([norm(c .- 0.5) for c in fc])
near = argmin([norm(c .- [1 / nx, 0.5]) for c in fc])
mid = sortperm([c[1] for c in fc])[[abs(c[2] - 0.5) < 1e-9 for c in fc][sortperm([c[1] for c in fc])]]
exact(t) = Ψ * ((Ψ' * (Cf * T0)) .* exp.(-λh .* t))
tendh = 0.12
function theta(dt, θ)
    A = Matrix(Cf) + θ * dt * Kf
    B = Matrix(Cf) - (1 - θ) * dt * Kf
    F = lu(A)
    T = copy(T0)
    ts, yc, yn = [0.0], [T[centre]], [T[near]]
    while ts[end] < tendh - 1e-12
        T = F \ (B * T)
        push!(ts, ts[end] + dt)
        push!(yc, T[centre])
        push!(yn, T[near])
        maximum(abs, T) > 1e6 && break
    end
    return ts, yc, yn, T
end
th = collect(range(0, tendh; length=600))
heat = Dict{String,Any}(
    "nx" => nx,
    "lambda_max" => maximum(λh),
    "lambda_1" => λh[1],
    "dt_cr" => dth,
    "exact" => Dict(
        "t" => th,
        "centre" => [exact(t)[centre] for t in th],
        "near" => [exact(t)[near] for t in th],
    ),
    "profile_x" => [fc[i][1] for i in mid],
)
for (key, θ, dt) in (
    ("fe_below", 0.0, 0.95dth),
    ("fe_above", 0.0, 1.05dth),
    ("be_large", 1.0, 0.01),
    ("cn_large", 0.5, 0.01),
)
    ts, yc, yn, T = theta(dt, θ)
    heat[key] = Dict(
        "theta" => θ,
        "dt" => dt,
        "dt_over_cr" => dt / dth,
        "t" => ts,
        "centre" => yc,
        "near" => yn,
    )
    println(
        "heat $key: Δt/Δt_cr = $(dt / dth), steps = $(length(ts)), final centre = $(yc[end])",
    )
end
# temperature profiles along y = 1/2 after one step of Δt = 0.01
prof = Dict{String,Any}("t" => 0.01, "exact" => exact(0.01)[mid])
for (key, θ) in (("be", 1.0), ("cn", 0.5))
    T = lu(Matrix(Cf) + θ * 0.01 * Kf) \ ((Matrix(Cf) - (1 - θ) * 0.01 * Kf) * T0)
    prof[key] = T[mid]
end
heat["profile"] = prof
write_json("heat.json", heat)

# ---------------------------------------------------------- nonlinear Newmark
# M a(u⁺) + r(u⁺, λ) = 0 with a(u⁺) = (u⁺ − u − Δt v)/(βΔt²) − (1/(2β) − 1) a,
# solved by Newton with the tangent M/(βΔt²) + K_T(u⁺); β = 1/4, γ = 1/2.
function nl_newmark(s, M, λ, dt, tend; β=0.25, γ=0.5, watch, tol=1e-10)
    fr = s.free_dofs
    n = length(s.u)
    u, v, a = zeros(n), zeros(length(fr)), zeros(length(fr))
    r0 = copy(resid(s, u, λ)[1])
    a = -(M \ r0[fr])
    rscale = max(1, norm(r0[fr]))
    t, y, iters, energy = [0.0], [0.0], Int[], Float64[]
    while t[end] < tend - 1e-12
        un = copy(u)
        an = similar(a)
        k = 0
        for outer k in 1:30
            an = (un[fr] - u[fr] - dt * v) / (β * dt^2) - (1 / (2β) - 1) * a
            r, K = resid(s, un, λ)
            R = M * an + r[fr]
            norm(R) <= tol * rscale && break
            un[fr] .-= (Matrix(M) / (β * dt^2) + Matrix(K[fr, fr])) \ R
        end
        v = v + dt * ((1 - γ) * a + γ * an)
        u, a = un, an
        push!(t, t[end] + dt)
        push!(y, watch(u))
        push!(iters, k)
    end
    return t, y, iters
end

nlres = Dict{String,Any}()
# cantilever 10 × 2 with a large step load at the tip
let nelx = 40, nely = 8, hx = 0.25, F = 0.006
    problem = PointLoadCantilever((nelx, nely), (hx, hx), E, ν, F; planestress=true)
    s = NonlinearFEASolver(
        problem;
        model=StVenantKirchhoff(E, ν; planestress=true),
        penalty=PowerPenaltyFun(1.0),
        xmin=1e-3,
        load_steps=1,
    )
    s.vars .= 1.0
    n = length(s.u)
    cd = problem.metadata.cell_dofs
    Mfull = zeros(n, n)
    for (e, Me) in enumerate(element_mass_matrices(problem; density=ρm))
        Mfull[cd[:, e], cd[:, e]] .+= Me
    end
    fr = s.free_dofs
    M = Symmetric(Mfull[fr, fr])
    r1, K0 = resid(s, zeros(n), 1.0)
    K0, r1 = copy(K0), copy(r1)        # the solver reuses its storage
    tip = argmax(abs.(r1))
    ω1 = sqrt(minimum(eigvals(Matrix(K0[fr, fr]), Matrix(M))))
    T1 = 2π / ω1
    dt = T1 / 60
    t, y, it = nl_newmark(s, M, 1.0, dt, 2T1; watch=u -> u[tip])
    # the same Newmark loop on the linear model: constant K = K_T(0)
    Kl = Matrix(K0[fr, fr])
    fl = -r1[fr]
    ul, vl, al = zeros(length(fr)), zeros(length(fr)), M \ fl
    yl = [0.0]
    Keff = lu(Kl + Matrix(M) / (0.25dt^2))
    for _ in 2:length(t)
        un = Keff \ (fl + M * (ul / (0.25dt^2) + vl / (0.25dt) + al))
        an = (un - ul) / (0.25dt^2) - vl / (0.25dt) - al
        vl = vl + dt * (al + an) / 2
        ul, al = un, an
        push!(yl, ul[findfirst(==(tip), fr)])
    end
    # static nonlinear deflection for reference
    s()
    nlres["beam"] = Dict(
        "T1" => T1,
        "dt" => dt,
        "t" => t,
        "y_nl" => y,
        "y_lin" => yl,
        "newton_iters" => it,
        "static_nl" => s.u[tip],
        "static_lin" => (Kl \ fl)[findfirst(==(tip), fr)],
        "L" => nelx * hx,
    )
    println(
        "NL beam: T1 = $T1, max |y| nl = $(maximum(abs, y)), lin = $(maximum(abs, yl)), ",
        "static nl = $(s.u[tip]), mean Newton iters = $(sum(it) / length(it))",
    )
end

# two-bar truss: apex point mass m = 1 under a suddenly applied load
let a = 1.0, h = 0.3, Eb = 1.0, A = 1.0, P0 = 0.01
    nodes = Dict(1 => SVector(-a, 0.0), 2 => SVector(a, 0.0), 3 => SVector(0.0, h))
    elems = Dict(1 => (1, 3), 2 => (2, 3))
    sup = Dict(1 => SVector(true, true), 2 => SVector(true, true))
    truss = TrussProblem(
        nodes,
        elems,
        Dict(3 => SVector(0.0, -P0)),
        sup,
        TrussFEAMaterial(Eb, 0.3),
        TrussFEACrossSec(A),
    )
    ts = NonlinearFEASolver(
        truss; load_steps=1, newton_tol=1e-12, penalty=PowerPenaltyFun(1.0), xmin=0.0
    )
    ts.vars .= 1.0
    n = length(ts.u)
    r0, K0 = resid(ts, zeros(n), 1.0)
    K0 = copy(K0)
    iy = argmax(abs.(r0))
    fy = -r0[iy]
    # static path and limit load
    vs = collect(range(0, 2.4h; length=481))
    λpath = [resid(ts, (u=zeros(n); u[iy]=-v; u), 0.0)[1][iy] / fy for v in vs]
    ilim = findfirst(i -> λpath[i + 1] < λpath[i], 1:(length(vs) - 1))
    λlim = λpath[ilim]
    fr = ts.free_dofs
    M = Symmetric(Matrix(1.0I, length(fr), length(fr)))
    ω0 = sqrt(maximum(eigvals(Matrix(K0[fr, fr]))))
    T0 = 2π / sqrt(minimum(eigvals(Matrix(K0[fr, fr]))))
    dt = T0 / 200
    run(λ) = nl_newmark(ts, M, λ, dt, 3T0; watch=u -> -u[iy])
    # dynamic snap-through threshold: smallest step load whose motion crosses
    # the apex height (v = h), by bisection
    snaps(λ) = maximum(run(λ)[2]) > h
    lo, hi = 0.3λlim, λlim
    for _ in 1:30
        mid = (lo + hi) / 2
        snaps(mid) ? (hi = mid) : (lo = mid)
    end
    λdyn = hi
    runs = Dict{String,Any}()
    for (key, frac) in (("below", 0.95), ("above", 1.05))
        t, y, it = run(frac * λdyn)
        runs[key] = Dict("lambda" => frac * λdyn, "t" => t, "v" => y)
    end
    nlres["truss"] = Dict(
        "h" => h,
        "v_path" => vs,
        "lambda_path" => λpath,
        "lambda_lim" => λlim,
        "lambda_dyn" => λdyn,
        "T0" => T0,
        "dt" => dt,
        "runs" => runs,
    )
    println("truss: λ_lim = $λlim, dynamic snap threshold = $λdyn (ratio $(λdyn / λlim))")
end
write_json("nonlinear.json", nlres)
