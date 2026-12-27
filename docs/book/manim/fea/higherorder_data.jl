# Data for the higher-order-element figures of the FEA chapter, computed with
# Ferrite.jl (the finite-element library under TopOpt.jl).
#
# 1. The 1D quadratic (three-node) Lagrange shape functions on [−1, 1].
# 2. The bar of the chapter (length 3, EA = 1, uniform axial load q = 1, left
#    end fixed, right end free) solved with ONE quadratic element: assembled
#    with Ferrite's CellValues and a 2-point Gauss rule, then sampled along
#    the bar (displacement u_h and axial force N_h = EA u_h').
# 3. Stress jumps: the same bar under the load q(x) = x (exact force
#    N = (9 − x²)/2, a parabola) on the uneven mesh {0, 1, 3}, solved with
#    linear and with quadratic elements; N_h sampled in each element, its
#    element averages, and its values at the 2-point Gauss points.
#
# Usage: julia --project=<repo root> higherorder_data.jl <output directory>
using TopOpt, JSON, LinearAlgebra
const Ferrite = TopOpt.Ferrite
using .Ferrite:
    QuadratureRule, RefLine, Lagrange, CellValues, reinit!, getnquadpoints,
    getdetJdV, shape_value, shape_gradient, Vec, reference_coordinates

out = ARGS[1]
mkpath(out)
ip = Lagrange{RefLine,2}()
ξnodes = [p[1] for p in reference_coordinates(ip)]      # Ferrite order: −1, 1, 0
ξs = collect(range(-1, 1; length=121))
shapes = [[Ferrite.reference_shape_value(ip, Vec{1}((ξ,)), a) for ξ in ξs] for a in 1:3]

L, EA, q = 3.0, 1.0, 1.0
xnodes = (L / 2) .* (1 .+ ξnodes)                       # 0, 3, 1.5
cv = CellValues(QuadratureRule{RefLine}(2), ip, ip)    # field and geometry both quadratic (isoparametric)
reinit!(cv, [Vec{1}((x,)) for x in xnodes])
K, f = zeros(3, 3), zeros(3)
for qp in 1:getnquadpoints(cv)
    dV = getdetJdV(cv, qp)
    for a in 1:3
        f[a] += q * shape_value(cv, qp, a) * dV
        for b in 1:3
            K[a, b] += EA * shape_gradient(cv, qp, a)[1] * shape_gradient(cv, qp, b)[1] * dV
        end
    end
end
free = [2, 3]                                           # node 1 (x = 0) is fixed
u = zeros(3)
u[free] = K[free, free] \ f[free]
println("K = ", round.(K .* 9; digits=10), " / 9")
println("f = ", f, "   u = ", u, "  at x = ", xnodes)
dshapes = [[Ferrite.reference_shape_gradient(ip, Vec{1}((ξ,)), a)[1] for ξ in ξs] for a in 1:3]
xs = (L / 2) .* (1 .+ ξs)
uh = [sum(u[a] * shapes[a][i] for a in 1:3) for i in eachindex(ξs)]
Nh = [EA * (2 / L) * sum(u[a] * dshapes[a][i] for a in 1:3) for i in eachindex(ξs)]
println("max |u_h − u| = ", maximum(abs.(uh .- (3 .* xs .- xs .^ 2 ./ 2))),
    ",  max |N_h − N| = ", maximum(abs.(Nh .- (3 .- xs))))
# ---- 3. stress jumps with q(x) = x on the mesh {0, 1, 3} ----------------------
function solve_bar(order, xv; q=x -> x, EA=1.0)
    ipo = Lagrange{RefLine,order}()
    ξn = [p[1] for p in reference_coordinates(ipo)]
    nloc = length(ξn)
    ne = length(xv) - 1
    # global numbering: element e has local nodes (left, right, interior...)
    gid(e, a) = a == 1 ? e : a == 2 ? e + 1 : (ne + 1) + (e - 1) * (nloc - 2) + (a - 2)
    ndof = ne + 1 + ne * (nloc - 2)
    K, f = zeros(ndof, ndof), zeros(ndof)
    cvo = CellValues(QuadratureRule{RefLine}(4), ipo, ipo)
    for e in 1:ne
        xl, xr = xv[e], xv[e + 1]
        xs_e = [xl + (xr - xl) * (1 + ξ) / 2 for ξ in ξn]
        reinit!(cvo, [Vec{1}((x,)) for x in xs_e])
        for qp in 1:getnquadpoints(cvo)
            dV = getdetJdV(cvo, qp)
            xq = Ferrite.spatial_coordinate(cvo, qp, [Vec{1}((x,)) for x in xs_e])[1]
            for a in 1:nloc
                f[gid(e, a)] += q(xq) * shape_value(cvo, qp, a) * dV
                for b in 1:nloc
                    K[gid(e, a), gid(e, b)] += EA * shape_gradient(cvo, qp, a)[1] * shape_gradient(cvo, qp, b)[1] * dV
                end
            end
        end
    end
    free = 2:ndof                                         # node 1 (x = 0) fixed
    u = zeros(ndof); u[free] = K[free, free] \ f[free]
    elems = []
    for e in 1:ne
        xl, xr = xv[e], xv[e + 1]; h = xr - xl
        ue = [u[gid(e, a)] for a in 1:nloc]
        Nat(ξ) = EA * (2 / h) * sum(ue[a] * Ferrite.reference_shape_gradient(ipo, Vec{1}((ξ,)), a)[1] for a in 1:nloc)
        ξs_e = collect(range(-1, 1; length=41))
        g = 1 / sqrt(3)
        push!(elems, Dict(
            "x" => [xl + h * (1 + ξ) / 2 for ξ in ξs_e], "N" => Nat.(ξs_e),
            "mean" => (ue[2] - ue[1]) * EA / h,              # (1/h)∫N_h dx = EA (u_right − u_left)/h
            "gauss_x" => [xl + h * (1 + s) / 2 for s in (-g, g)], "gauss_N" => [Nat(-g), Nat(g)],
        ))
    end
    return Dict("nodes_x" => xv, "nodal_u" => u[1:ne+1], "elements" => elems)
end
Nex(x) = (9 - x^2) / 2
jumps = Dict(string(p) => solve_bar(p, [0.0, 1.0, 3.0]) for p in (1, 2))
for p in ("1", "2")
    J = jumps[p]
    println("p = $p: nodal u = ", J["nodal_u"], " (exact ", [(9x - x^3 / 3) / 2 for x in J["nodes_x"]], ")")
    for (e, E) in enumerate(J["elements"])
        xl, xr = J["nodes_x"][e], J["nodes_x"][e + 1]
        exmean = (9 * (xr - xl) - (xr^3 - xl^3) / 3) / 2 / (xr - xl)
        println("  element $e: mean N_h = ", E["mean"], " exact mean ", exmean,
            "; N_h ends ", E["N"][1], " ", E["N"][end], "; Gauss err ", E["gauss_N"] .- Nex.(E["gauss_x"]))
    end
end

open(
    io -> JSON.print(io, Dict(
        "jumps" => jumps,
        "xi" => ξs, "xi_nodes" => ξnodes, "shapes" => shapes,
        "bar" => Dict("x_nodes" => xnodes, "u_nodes" => u, "K" => K, "f" => f,
                      "x" => xs, "u" => uh, "N" => Nh, "L" => L, "EA" => EA, "q" => q),
    ), 1),
    joinpath(out, "higherorder.json"),
    "w",
)
