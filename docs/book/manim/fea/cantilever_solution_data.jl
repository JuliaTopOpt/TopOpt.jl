# Data for fig-cantilever-solution: the chapter's 60×30 listing problem solved with
# TopOpt.jl (unit-square Q4 elements, E = 1, ν = 0.3, plane stress, clamped left edge,
# unit downward point load at the middle of the right edge).
# Displacements are stored in the listing's node order, node(i, j) = (nely + 1) i + j,
# and the von Mises stress per element (i outer, j inner) from TopOpt's StressTensorFun
# (element-average stress, which on a rectangular Q4 equals the centre value).
# Usage: julia --project=. cantilever_solution_data.jl <outdir>
using TopOpt, Ferrite, LinearAlgebra, JSON
const TP = TopOpt.TopOptProblems

nelx, nely = 60, 30
problem = PointLoadCantilever((nelx, nely), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
solver = FEASolver(DirectSolver, problem; xmin=1e-9)
x = PseudoDensities(ones(nelx * nely))            # full material everywhere
ures = DisplacementFun(solver)(x)
c = dot(solver.globalinfo.f, ures.u)               # compliance f·u

dh = TP.getdh(problem)
u = zeros(2 * (nelx + 1) * (nely + 1))
vm = zeros(nelx, nely)
σs = StressTensorFun(solver)(ures)
for (e, cell) in enumerate(CellIterator(dh))
    X = getcoordinates(cell)
    d = celldofs(cell)
    for (a, x) in enumerate(X)
        n = (nely + 1) * round(Int, x[1]) + round(Int, x[2])
        u[2n+1:2n+2] .= ures.u[d[2a-1:2a]]
    end
    xc = sum(X) / length(X)
    σ = σs[e]
    s3 = size(σ, 1) == 3 ? σ : [σ zeros(2); zeros(1, 3)]   # plane stress: σzz = 0
    dev = s3 - tr(s3) / 3 * I
    vm[floor(Int, xc[1]) + 1, floor(Int, xc[2]) + 1] = sqrt(1.5 * sum(abs2, dev))
end
println("compliance = ", round(c; digits=3), "  max |u| = ", maximum(hypot.(u[1:2:end], u[2:2:end])),
        "  load-point uy = ", u[2 * ((nely + 1) * nelx + nely ÷ 2) + 2], "  max vM = ", maximum(vm))
out = Dict("nelx" => nelx, "nely" => nely, "c" => c, "u" => u, "vm" => [vm[i, :] for i in 1:nelx])
open(joinpath(ARGS[1], "cantilever_solution.json"), "w") do io
    JSON.print(io, out)
end
