# Data for the higher-order-element figures of the FEA chapter, computed with
# Ferrite.jl (the finite-element library under TopOpt.jl).
#
# 1. The 1D quadratic (three-node) Lagrange shape functions on [−1, 1].
# 2. The bar of the chapter (length 3, EA = 1, uniform axial load q = 1, left
#    end fixed, right end free) solved with ONE quadratic element: assembled
#    with Ferrite's CellValues and a 2-point Gauss rule, then sampled along
#    the bar (displacement u_h and axial force N_h = EA u_h').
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
open(
    io -> JSON.print(io, Dict(
        "xi" => ξs, "xi_nodes" => ξnodes, "shapes" => shapes,
        "bar" => Dict("x_nodes" => xnodes, "u_nodes" => u, "K" => K, "f" => f,
                      "x" => xs, "u" => uh, "N" => Nh, "L" => L, "EA" => EA, "q" => q),
    ), 1),
    joinpath(out, "higherorder.json"),
    "w",
)
