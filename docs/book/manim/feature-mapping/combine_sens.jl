# Computes the data for two feature-mapping figures with TopOpt.jl's
# CapsuleDensityMap and writes JSON files to the directory given as the first
# argument:
#
#   combine.json  two overlapping capsules on a 60 × 36 mesh combined with
#                 the maximum, the p-norm (p = 4) and the clamped sum (p = 1);
#   sens.json     one capsule and the columns ∂ρ/∂Qx, ∂ρ/∂Qy, ∂ρ/∂r of the
#                 Jacobian of the map, from Zygote through its rrule.
using TopOpt, JSON, Zygote

out = ARGS[1]
mkpath(out)

nx, ny = 60, 36
problem = ElasticityProblem(
    RectilinearGrid((nx, ny), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    loads=[((Float64(nx), ny / 2), (0.0, -1.0))],
    planestress=true,
)
w = 1.5

# ------------------------------------------------------------- combinations
# Capsule A is horizontal; capsule B tilts towards it, so the gap between the
# two boundaries closes from left to right and the transition bands overlap.
xA = [6.0, 13.0, 54.0, 13.0, 3.0]
xB = [6.0, 23.0, 54.0, 17.0, 3.0]
fields = Dict{String,Any}()
for (key, kw) in
    (("max", (combine=:max,)), ("p4", (combine=:pnorm, p=4)), ("p1", (combine=:pnorm, p=1)))
    rep = CapsuleDensityMap(problem; nfeatures=2, interface_width=w, kw...)
    fields[key] = rep(vcat(xA, xB)).x
end
single = CapsuleDensityMap(problem; nfeatures=1, interface_width=w)
fields["A"] = single(xA).x
fields["B"] = single(xB).x
open(joinpath(out, "combine.json"), "w") do io
    return JSON.print(
        io,
        Dict("nx" => nx, "ny" => ny, "w" => w, "xA" => xA, "xB" => xB, "fields" => fields),
    )
end

# ------------------------------------------------------------- sensitivities
xc = [12.0, 10.0, 46.0, 24.0, 4.0]
rep = CapsuleDensityMap(problem; nfeatures=1, interface_width=w)
ρ = rep(xc).x
J = Zygote.jacobian(z -> rep(z).x, xc)[1]
# central finite-difference check of the radius column
h = 1e-6
fd = (rep(xc .+ h .* (1:5 .== 5)).x .- rep(xc .- h .* (1:5 .== 5)).x) ./ (2h)
println("max |∂ρ/∂r − FD| = ", maximum(abs, J[:, 5] .- fd))
open(joinpath(out, "sens.json"), "w") do io
    return JSON.print(
        io,
        Dict(
            "nx" => nx,
            "ny" => ny,
            "w" => w,
            "x" => xc,
            "rho" => ρ,
            "dQx" => J[:, 3],
            "dQy" => J[:, 4],
            "dr" => J[:, 5],
        ),
    )
end
println("max |∂ρ/∂Qx| = ", maximum(abs, J[:, 3]), ", max |∂ρ/∂r| = ", maximum(abs, J[:, 5]))
