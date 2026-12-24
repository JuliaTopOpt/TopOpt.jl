# Computes the data for the "one component" figure of the MMC chapter: the
# topology description function of a single MorphableComponentDensityMap component at the
# nodes of a fine mesh, and the element densities of the same component on a
# coarse mesh.
#
# Usage: julia --project=docs/tutorials mmc_component.jl OUTDIR
using TopOpt, Printf

out = ARGS[1]
mkpath(out)

function domain(nx, ny, h)
    return ElasticityProblem(
        RectilinearGrid((nx, ny), (h, h)),
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[((nx * h, ny * h / 2), (0.0, -1.0))],
        planestress=true,
    )
end

# x0, y0, L, t1, t2, θ
d = [1.0, 0.5, 0.7, 0.08, 0.2, 0.35]

# 1. TDF at the nodes of a 200 × 100 mesh of the 2 × 1 domain (rows from the top).
fine = MorphableComponentDensityMap(domain(200, 100, 0.01); ncomponents=1)
φ = component_tdfs(fine, d)[:, 1]
nodes = fine.nodes
open(joinpath(out, "component_phi.txt"), "w") do io
    for j in 100:-1:0
        row = [φ[n] for n in axes(nodes, 2) if isapprox(nodes[2, n], j * 0.01; atol=1e-9)]
        xs = [
            nodes[1, n] for
            n in axes(nodes, 2) if isapprox(nodes[2, n], j * 0.01; atol=1e-9)
        ]
        println(io, join((@sprintf("%.5f", v) for v in row[sortperm(xs)]), " "))
    end
end

# 2. Element densities on a 40 × 20 mesh (rows from the top), ε = 0.2.
coarse = MorphableComponentDensityMap(
    domain(40, 20, 0.05); ncomponents=1, interface_width=0.2
)
ρ = coarse(d).x
open(joinpath(out, "component_rho.txt"), "w") do io
    for j in 20:-1:1
        println(io, join((@sprintf("%.5f", ρ[i + (j - 1) * 40]) for i in 1:40), " "))
    end
end
