# Computes the data for the "From linear to nonlinear FEA" figures of the
# Nonlinear Mechanics chapter with TopOpt.jl, and writes JSON files to the
# directory given as the first argument:
#
#   rotation.json   strain and stress of a block that is stretched by 10% and
#                   then rotated rigidly by θ: the linear strain and stress
#                   change with θ, the Green–Lagrange strain and the
#                   St. Venant–Kirchhoff stress do not.
#   uniaxial.json   nominal stress P₁₁ in uniaxial strain F = diag(λ, 1, 1)
#                   for the hyperelastic models of TopOpt.jl and linear
#                   elasticity, all with the same small-strain moduli.
#   cantilever.json tip deflection against load for a slender plane-stress
#                   cantilever, linear vs St. Venant–Kirchhoff, plus the
#                   deformed meshes at the largest load.
#   truss.json      the shallow two-bar (von Mises) truss: the equilibrium
#                   path, the tangent stiffness, Newton iterates at one load,
#                   and what load-controlled stepping does at the limit point.
using TopOpt, LinearAlgebra, JSON
using StaticArrays: SVector
using Ferrite: Ferrite

out = ARGS[1]
mkpath(out)
write_json(name, d) = open(io -> JSON.print(io, d, 1), joinpath(out, name), "w")

E, ν = 1.0, 0.3
μ = E / (2 * (1 + ν))
λL = E * ν / ((1 + ν) * (1 - 2ν))
κ = λL + 2μ / 3

# ---------------------------------------------------------------- rotation
svk3 = StVenantKirchhoff(E, ν)
Rot(θ) = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]
θs = collect(range(0, π / 2; length=91))
rot = Dict{String,Any}("theta" => θs, "stretch" => 1.1)
for key in ("eps_lin", "E_green", "sig_lin", "P_svk")
    rot[key] = Float64[]
end
for θ in θs
    F = Rot(θ) * Diagonal([1.1, 1.0, 1.0])
    H = F - I
    ε = (H + H') / 2
    Eg = (F' * F - I) / 2
    σlin = λL * tr(ε) * I + 2μ * ε
    P = first_piola_stress(svk3, F)
    S = F \ P                       # second Piola–Kirchhoff, rotation invariant
    push!(rot["eps_lin"], ε[1, 1])
    push!(rot["E_green"], Eg[1, 1])
    push!(rot["sig_lin"], σlin[1, 1])
    push!(rot["P_svk"], S[1, 1])
end
write_json("rotation.json", rot)

# ---------------------------------------------------------------- uniaxial strain
models = [
    "St. Venant–Kirchhoff" => svk3,
    "neo-Hookean" => NeoHookean(μ, κ),
    "Mooney–Rivlin" => MooneyRivlin(0.35μ, 0.15μ, κ),
]
λs = collect(range(0.3, 2.0; length=171))
uni = Dict{String,Any}("stretch" => λs, "linear" => [(λL + 2μ) * (l - 1) for l in λs])
for (name, m) in models
    uni[name] = [
        first_piola_stress(m, Diagonal([l, 1.0, 1.0]) * Matrix(1.0I, 3, 3))[1, 1] for
        l in λs
    ]
end
write_json("uniaxial.json", uni)

# ---------------------------------------------------------------- cantilever
nelx, nely, hx = 40, 8, 0.25            # 10 × 2 beam
Fmax = 0.012                             # linear tip deflection ≈ 6 = 0.6 L
problem = PointLoadCantilever((nelx, nely), (hx, hx), E, ν, Fmax; planestress=true)
x = ones(getncells(problem))
lin = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(1.0))
lin.vars .= x
lin()
nl = NonlinearFEASolver(
    problem;
    model=StVenantKirchhoff(E, ν; planestress=true),
    penalty=PowerPenaltyFun(1.0),
    xmin=1e-3,
    load_steps=4,
    newton_tol=1e-10,
)
nl.vars .= x
dh = problem.ch.dh
grid = dh.grid
nn = length(grid.nodes)
coords = [n.x for n in grid.nodes]
# tip: the node at the middle of the free end
tip = argmin([norm(c - [nelx * hx, nely * hx / 2]) for c in coords])
function nodal(u)
    U = zeros(nn, 2)
    for c in 1:getncells(problem)
        dofs = Ferrite.celldofs(dh, c)
        for (a, n) in enumerate(grid.cells[c].nodes), d in 1:2
            U[n, d] = u[dofs[2 * (a - 1) + d]]
        end
    end
    return U
end
loads = collect(range(0.05, 1.0; length=20))
tipnl, tiplin, newton = Float64[], Float64[], Int[]
u_prev = nothing
for λ in loads
    TopOpt.FEA.solve_nonlinear!(nl, λ; initial_u=u_prev)
    global u_prev = copy(nl.u)
    push!(tipnl, -nodal(nl.u)[tip, 2])
    push!(tiplin, -λ * nodal(lin.u)[tip, 2])
    push!(newton, nl.newton_iters)
end
Unl, Ulin = nodal(nl.u), nodal(lin.u)
write_json(
    "cantilever.json",
    Dict(
        "L" => nelx * hx,
        "h" => nely * hx,
        "Fmax" => Fmax,
        "load" => loads,
        "tip_nl" => tipnl,
        "tip_lin" => tiplin,
        "tip_x_nl" => Unl[tip, 1],
        "tip_x_lin" => Ulin[tip, 1],
        "nodes" => [[c[1], c[2]] for c in coords],
        "cells" => [collect(c.nodes) for c in grid.cells],
        "u_nl" => [Unl[i, :] for i in 1:nn],
        "u_lin" => [Ulin[i, :] for i in 1:nn],
    ),
)

# ---------------------------------------------------------------- two-bar truss
a, h, Eb, A = 1.0, 0.3, 1.0, 1.0
P0 = 0.01
nodes = Dict(1 => SVector(-a, 0.0), 2 => SVector(a, 0.0), 3 => SVector(0.0, h))
elems = Dict(1 => (1, 3), 2 => (2, 3))
supports = Dict(1 => SVector(true, true), 2 => SVector(true, true))
truss = TrussProblem(
    nodes,
    elems,
    Dict(3 => SVector(0.0, -P0)),
    supports,
    TrussFEAMaterial(Eb, 0.3),
    TrussFEACrossSec(A),
)
ts = NonlinearFEASolver(
    truss; load_steps=1, newton_tol=1e-12, penalty=PowerPenaltyFun(1.0), xmin=0.0
)
ts.vars .= 1.0
R(u, λ) = TopOpt.FEA._nonlinear_residual_and_tangent!(ts, u, λ)
r0, _ = R(zeros(length(ts.u)), 1.0)
iy = argmax(abs.(r0))                    # the loaded (vertical apex) DOF
ix = setdiff(ts.free_dofs, [iy])[1]      # the horizontal apex DOF
fy = -r0[iy]                             # external load in the vertical DOF (λ = 1)
uvec(v) = (u=zeros(length(ts.u)); u[iy]=-v; u)
# equilibrium path: λ(v) with v the downward apex displacement, from R_y = 0
vs = collect(range(0, 2.4h; length=241))
λpath, kyy, kxx = Float64[], Float64[], Float64[]
for v in vs
    r, K = R(uvec(v), 0.0)               # internal force only
    push!(λpath, r[iy] / fy)
    push!(kyy, K[iy, iy])
    push!(kxx, K[ix, ix])
end
# the limit point: the first local maximum of λ(v), where K_yy = 0
ilim = findfirst(i -> λpath[i + 1] < λpath[i], 1:(length(vs) - 1))
λlim, vlim = λpath[ilim], vs[ilim]
# Newton at a load below the limit point, from the undeformed state
λN = 0.6 * λlim
newton_v = [0.0]
newton_r = Float64[]
let u = uvec(0.0)
    for k in 1:8
        r, K = R(u, λN)
        push!(newton_r, r[iy])
        abs(r[iy]) < 1e-13 && break
        u[iy] -= r[iy] / K[iy, iy]
        push!(newton_v, -u[iy])
    end
end
# residual curve at λN for drawing
resλN = [λp * fy - λN * fy for λp in λpath]
# load-controlled stepping with TopOpt.jl's solver past the limit point
stepping = Dict{String,Any}[]
u_prev = nothing
for λ in range(0.1, 1.3; length=13) .* λlim
    try
        TopOpt.FEA.solve_nonlinear!(ts, λ; initial_u=u_prev)
        global u_prev = copy(ts.u)
        push!(
            stepping,
            Dict("lambda" => λ, "v" => -ts.u[iy], "ok" => true, "iters" => ts.newton_iters),
        )
    catch err
        push!(stepping, Dict("lambda" => λ, "ok" => false, "msg" => sprint(showerror, err)))
        break
    end
end
write_json(
    "truss.json",
    Dict(
        "a" => a,
        "h" => h,
        "P0" => P0,
        "v" => vs,
        "lambda" => λpath,
        "kyy" => kyy,
        "kxx" => kxx,
        "lambda_newton" => λN,
        "lambda_limit" => λlim,
        "v_limit" => vlim,
        "newton_v" => newton_v,
        "newton_r" => newton_r,
        "res_at_lambdaN" => resλN,
        "stepping" => stepping,
    ),
)
println("done")
