# Computes the data for the feature-mapping chapter figure: the element
# densities that CapsuleDensityMap assigns on a coarse 16 × 8 mesh to one
# capsule with the quintic boundary profile.
# Writes plain-text tables to the directory given as the first argument.
using TopOpt

out = ARGS[1]
mkpath(out)

function writetable(name, A)
    open(joinpath(out, name), "w") do io
        for row in eachrow(A)
            println(io, join(row, " "))
        end
    end
end

function cantilever(nx, ny)
    return ElasticityProblem(
        RectilinearGrid((nx, ny), (1.0, 1.0)),
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[((Float64(nx), ny / 2), (0.0, -1.0))],
        planestress=true,
    )
end

# 1. One capsule on a coarse mesh: P = (3, 2), Q = (13, 6), r = 1.5, w = 1.
coarse = cantilever(16, 8)
c = getcentroids(coarse)
writetable("coarse_centroids.txt", reduce(vcat, [p[1] p[2]] for p in c))
x_one = [3.0, 2.0, 13.0, 6.0, 1.5]
rep = CapsuleDensityMap(coarse; nfeatures=1, interface_width=1.0, boundary=:quintic)
writetable("coarse_quintic.txt", reshape(rep(x_one).x, :, 1))
