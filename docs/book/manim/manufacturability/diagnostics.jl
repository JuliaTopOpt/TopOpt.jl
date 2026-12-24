# Computes the data for the manufacturability chapter figure: four density
# fields on a 24 × 12 mesh and the values that PerimeterFun, grayness and
# checkerboard_measure report for them. Writes plain-text tables to the
# directory given as the first argument.
using TopOpt

out = ARGS[1]
mkpath(out)

nx, ny = 24, 12
problem = ElasticityProblem(
    RectilinearGrid((nx, ny), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    planestress=true,
)
solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
perim = PerimeterFun(solver; eps=0.05, normalize=false)
filter = DensityFilterFun(solver; rmin=2.0)

# Ferrite cell order of a RectilinearGrid is x-fastest: cell (i, j) has index
# i + (j - 1) * nx, with centroid (i - 0.5, j - 0.5).
idx(i, j) = i + (j - 1) * nx
binary = zeros(nx * ny)
for j in 1:ny, i in 1:nx
    inside_bar = 3 <= j <= 10
    in_hole = (i - 12.5)^2 + ((j - 6.5) / 0.8)^2 < 3.2^2
    binary[idx(i, j)] = inside_bar && !in_hole ? 1.0 : 0.0
end
blurred = filter(PseudoDensities(binary)).x
checker = copy(binary)
for j in 3:10, i in 18:23
    checker[idx(i, j)] = isodd(i + j) ? 1.0 : 0.0
end
strut = copy(binary)
for i in 9:16
    strut[idx(i, 7)] = 1.0
end

open(joinpath(out, "fields.txt"), "w") do io
    for (name, x) in
        (("binary", binary), ("blurred", blurred), ("checker", checker), ("strut", strut))
        p = perim(PseudoDensities(x))
        g = grayness(x)
        cb = checkerboard_measure(problem, x)
        println(io, name, " ", p, " ", g, " ", cb, " ", join(x, " "))
    end
end
