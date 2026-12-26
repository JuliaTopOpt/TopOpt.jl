# Computes the data for the perimeter and symmetry figures of the
# manufacturability chapter with TopOpt.jl and writes JSON files to the
# directory given as the first argument:
#
#   facets.json       a small density field, the interior facet pairs of
#                     PerimeterFun, their weights and smoothed jumps;
#   orbits.json       the orbits of SymmetricDensityRepresentation on an
#                     8 × 4 mesh for axes (1,), (2,) and (1, 2);
#   perim_runs.json   a cantilever optimized with MMA under perimeter bounds
#                     P(ρ̃) ≤ P_max (P_max = Inf is the unconstrained run).
using TopOpt, JSON, LinearAlgebra

out = ARGS[1]
mkpath(out)

function clamped(nels)
    return ElasticityProblem(
        RectilinearGrid(nels, (1.0, 1.0)),
        1.0,
        0.3;
        supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
        loads=[((Float64(nels[1]), nels[2] / 2), (0.0, -1.0))],
        planestress=true,
    )
end

# ---------------------------------------------------------------- facet graph
let nels = (10, 6)
    problem = clamped(nels)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3)
    perim = PerimeterFun(solver; eps=0.05, normalize=false)
    nx, ny = nels
    # a solid blob with a one-cell hole and a gray rim, cell (i, j) at i + (j-1) nx
    x = zeros(nx * ny)
    for j in 1:ny, i in 1:nx
        r = hypot(i - 5.0, (j - 3.5) * 1.2)
        x[i + (j - 1) * nx] = r < 2.6 ? 1.0 : (r < 3.4 ? 0.5 : 0.0)
    end
    x[4 + 3 * nx] = 0.0  # hole at cell (4, 4)
    x[9 + 0 * nx] = 1.0  # an island at cell (9, 1)
    φ(δ) = sqrt(δ^2 + perim.eps^2) - perim.eps
    jumps = [φ(x[i] - x[j]) for (i, j) in zip(perim.pair_i, perim.pair_j)]
    P = perim(PseudoDensities(x))
    @assert P ≈ sum(perim.weights .* jumps)
    open(joinpath(out, "facets.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "nx" => nx,
                "ny" => ny,
                "x" => x,
                "pair_i" => perim.pair_i,
                "pair_j" => perim.pair_j,
                "weights" => perim.weights,
                "jumps" => jumps,
                "eps" => perim.eps,
                "P" => P,
                "npairs" => length(perim.pair_i),
            ),
        )
    end
    println("facets: P = ", P, ", pairs = ", length(perim.pair_i))
end

# --------------------------------------------------------------------- orbits
let nels = (8, 4)
    problem = clamped(nels)
    d = Dict{String,Any}("nx" => nels[1], "ny" => nels[2])
    for (key, axes) in (("x", (1,)), ("y", (2,)), ("xy", (1, 2)))
        rep = SymmetricDensityRepresentation(problem; axes=axes)
        d[key] = Dict("orbits" => rep.orbits, "ndesign" => design_dimension(rep))
        println("orbits $axes: ", design_dimension(rep))
    end
    open(io -> JSON.print(io, d), joinpath(out, "orbits.json"), "w")
end

# ------------------------------------------------------------ perimeter bounds
let nels = (48, 24)
    problem = clamped(nels)
    N = getncells(problem)
    solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    filt = DensityFilterFun(solver; rmin=1.5)
    perim = PerimeterFun(solver; eps=0.05)
    V = 0.5
    phys(z) = filt(PseudoDensities(z))
    runs = []
    for Pmax in (Inf, 0.07, 0.05)
        model = Model(z -> comp(phys(z)))
        addvar!(model, zeros(N), ones(N))
        add_ineq_constraint!(model, z -> vol(phys(z)) - V)
        isfinite(Pmax) && add_ineq_constraint!(model, z -> perim(phys(z)) - Pmax)
        options = MMAOptions(;
            maxiter=400, tol=Tolerance(; kkt=1e-4, f=1e-5), verbose=false
        )
        t = @elapsed result = optimize(model, MMA87(), fill(V, N); options)
        ρ = phys(result.minimizer)
        c = comp(ρ)
        P = perim(ρ)
        g = TopOpt.grayness(ρ)
        println(
            "Pmax = $Pmax: c = $c, P = $P, V = $(vol(ρ)), gray = $g, iters = $(result.iter), ",
            "t = $(round(t; digits=1)) s, converged = $(result.convstate.converged)",
        )
        push!(
            runs,
            Dict(
                "Pmax" => isfinite(Pmax) ? Pmax : nothing,
                "c" => c,
                "P" => P,
                "V" => vol(ρ),
                "gray" => g,
                "iter" => result.iter,
                "converged" => result.convstate.converged,
                "rho" => ρ.x,
            ),
        )
    end
    open(joinpath(out, "perim_runs.json"), "w") do io
        return JSON.print(io, Dict("nx" => nels[1], "ny" => nels[2], "runs" => runs))
    end
end
