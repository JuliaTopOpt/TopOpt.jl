# Data for the quadrature-exactness figure of the FEA chapter, computed with
# the Gauss rules and Q4 element values of Ferrite.jl (the finite-element
# library under TopOpt.jl).
#
# 1. Relative error of the n-point Gauss rule on [−1, 1] for the monomials
#    ξ^k + 1 (k = 0 … 9): zero up to k = 2n − 1.
# 2. The Q4 stiffness matrix of a unit square and of a trapezoid (top edge
#    shrunk to 1/4 of the bottom), with n × n Gauss points: the relative error
#    ‖K_n − K_ref‖/‖K_ref‖ against an 8 × 8 rule. The square's integrand is a
#    polynomial and 2 × 2 is exact; the trapezoid's contains 1/det J, a
#    rational function, and no Gauss rule is exact.
#
# Usage: julia --project=<repo root> quadrature_data.jl <output directory>
using TopOpt, JSON, LinearAlgebra
const Ferrite = TopOpt.Ferrite
using .Ferrite:
    QuadratureRule,
    RefLine,
    RefQuadrilateral,
    Lagrange,
    CellValues,
    reinit!,
    getnquadpoints,
    getdetJdV,
    shape_gradient,
    Vec,
    getpoints,
    getweights

out = ARGS[1]
mkpath(out)

mono = Dict{String,Any}()
for n in 1:4
    qr = QuadratureRule{RefLine}(n)
    ξ, w = getpoints(qr), getweights(qr)
    errs = Float64[]
    for k in 0:9
        exact = 2 + (iseven(k) ? 2 / (k + 1) : 0.0)            # ∫(ξ^k + 1)
        approx = sum(w[q] * (ξ[q][1]^k + 1) for q in eachindex(w))
        push!(errs, abs(approx - exact) / exact)
    end
    mono[string(n)] = Dict("points" => [p[1] for p in ξ], "weights" => w, "err" => errs)
    println("n = $n: errors ", round.(errs; sigdigits=3))
end

function q4_stiffness(xy, n; E=1.0, ν=0.3)
    C = E / (1 - ν^2) * [1 ν 0; ν 1 0; 0 0 (1 - ν) / 2]
    cv = CellValues(QuadratureRule{RefQuadrilateral}(n), Lagrange{RefQuadrilateral,1}())
    reinit!(cv, [Vec{2}((xy[a, 1], xy[a, 2])) for a in 1:4])
    K = zeros(8, 8)
    for q in 1:getnquadpoints(cv)
        B = zeros(3, 8)
        for a in 1:4
            g = shape_gradient(cv, q, a)
            B[1, 2a - 1] = g[1]
            B[2, 2a] = g[2]
            B[3, 2a - 1] = g[2]
            B[3, 2a] = g[1]
        end
        K .+= B' * C * B * getdetJdV(cv, q)
    end
    return K
end

shapes = Dict(
    "square" => [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0],
    "trapezoid" => [0.0 0.0; 1.0 0.0; 0.625 1.0; 0.375 1.0],
)
elem = Dict{String,Any}()
for (name, xy) in shapes
    Kref = q4_stiffness(xy, 8)
    errs = [norm(q4_stiffness(xy, n) - Kref) / norm(Kref) for n in 1:6]
    elem[name] = Dict("xy" => xy, "err" => errs)
    println("$name: ", round.(errs; sigdigits=3))
end
open(
    io -> JSON.print(io, Dict("monomials" => mono, "elements" => elem), 1),
    joinpath(out, "quadrature.json"),
    "w",
)
