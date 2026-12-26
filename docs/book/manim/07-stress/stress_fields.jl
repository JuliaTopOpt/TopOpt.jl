# Computes the finite-element stress data of the stress chapter with TopOpt.jl
# (LBeam, ElasticityProblem, FEASolver, StressTensorFun and
# von_mises_stress_function) and writes JSON files to the directory given as
# the first argument:
#
#   corner.json  the solid L-bracket (plane strain, unit size, unit load spread
#                over the middle fifth of the arm end) on n × n meshes: the
#                peak von Mises stress, the peak away from the singular points,
#                and the stress images for n ≤ 160;
#   porous.json  a square plane-stress cell with a central square hole of side
#                a, stretched by a prescribed unit strain: the homogenized
#                stress and the mean and peak von Mises stress in the solid;
#   sens.json    the explicit and adjoint parts of the gradient of the p-mean
#                relaxed stress on the TopOpt.jl stress design of
#                lbracket_stress.jl (julia_out/stress.txt), with a
#                finite-difference check.
#
# Images are n × n arrays with row 1 at the top; `nothing` marks cells outside
# the L.
using TopOpt, JSON, LinearAlgebra, Zygote, DelimitedFiles
using TopOpt.TopOptProblems: getncells

out = ARGS[1]
mkpath(out)

function centroids(problem)
    map(problem.ch.dh.grid.cells) do c
        return sum(problem.ch.dh.grid.nodes[n].x for n in c.nodes) / length(c.nodes)
    end
end

function image(cent, val, n, size)
    img = Matrix{Union{Nothing,Float64}}(nothing, n, n)
    for (c, v) in zip(cent, val)
        img[n - floor(Int, c[2] / size * n), floor(Int, c[1] / size * n) + 1] = round(
            v; sigdigits=5
        )
    end
    return [collect(r) for r in eachrow(img)]
end

# --------------------------------------------------------- re-entrant corner
# LBeam has unit elements; a bracket of side n under a unit load has stresses
# 1/n of the unit-size bracket, so the stresses are multiplied by n.
let d = Dict{String,Any}("tab" => [], "images" => Dict{String,Any}())
    for n in (20, 40, 80, 160, 320)
        problem = LBeam(;
            length=n,
            height=n,
            upperslab=n ÷ 2,
            lowerslab=n ÷ 2,
            force=1.0,
            load_width=n ÷ 10 + 1,
        )
        solver = FEASolver(DirectSolver, problem; xmin=1e-3)
        vm =
            n .*
            von_mises_stress_function(solver)(PseudoDensities(ones(getncells(problem))))
        cent = [c ./ n for c in centroids(problem)]
        r(c, p) = hypot(c[1] - p[1], c[2] - p[2])
        singular = ((0.5, 0.5), (1.0, 0.25), (0.5, 1.0), (0.0, 1.0))  # corner, load, ends of the clamp
        away = [all(r(c, p) > 0.1 for p in singular) for c in cent]
        push!(d["tab"], [n, 1 / n, maximum(vm), maximum(vm[away])])
        println("corner n = $n: peak = $(maximum(vm)), away = $(maximum(vm[away]))")
        n <= 160 && (d["images"][string(n)] = image(cent, vm, n, 1.0))
    end
    open(io -> JSON.print(io, d), joinpath(out, "corner.json"), "w")
end

# ------------------------------------------------------------- porous cell
# left edge u_x = 0, right edge u_x = 1, the corner (0, 0) u_y = 0; the hole
# has density 0 and stiffness xmin = 1e-9
function porous_cell(a; n=60)
    problem = ElasticityProblem(
        RectilinearGrid((n, n), (1 / n, 1 / n)),
        1.0,
        0.3;
        supports=[
            (x -> x[1] <= 1e-9, 1),
            (x -> x[1] >= 1 - 1e-9, 1, 1.0),
            (x -> hypot(x[1], x[2]) <= 1e-9, 2),
        ],
        loads=[],
        planestress=true,
    )
    cent = centroids(problem)
    # cell centres as (i + 1/2) h, so that cells on the hole edge are classified
    # the same way as in the figures' earlier tables
    h = 1 / n
    mid(t) = (floor(Int, t * n) + 0.5) * h
    hole = [abs(mid(c[1]) - 0.5) < a / 2 && abs(mid(c[2]) - 0.5) < a / 2 for c in cent]
    solver = FEASolver(DirectSolver, problem; xmin=1e-9, penalty=PowerPenaltyFun(1.0))
    x = PseudoDensities(Float64.(.!hole))
    u = DisplacementFun(solver)(x)
    σ = StressTensorFun(solver)(u)  # base modulus: scale the hole by its stiffness
    w = ifelse.(hole, 1e-9, 1.0)
    # Σ_x = mean σ_xx over the cell = reaction on the right edge per unit height
    Σ = sum(w[e] * σ[e][1, 1] for e in eachindex(σ)) / length(σ)
    vm = TopOpt.Functions.von_mises.(σ)
    solid = .!hole
    return Dict(
        "rho" => count(solid) / length(solid),
        "Sigma" => Σ,
        "mean_vm" => sum(vm[solid]) / count(solid),
        "max_vm" => maximum(vm[solid]),
        "field" => image(cent, ifelse.(solid, vm, NaN), n, 1.0),
    )
end

let as = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
    runs = [porous_cell(a) for a in as]
    for (a, r) in zip(as, runs)
        println(
            "porous a = $a: ρ = $(r["rho"]), Σ = $(r["Sigma"]), mean = $(r["mean_vm"]), max = $(r["max_vm"])",
        )
    end
    d = Dict{String,Any}(
        k => [r[k] for r in runs] for k in ("rho", "Sigma", "mean_vm", "max_vm")
    )
    d["a"] = collect(as)
    field = runs[findfirst(==(0.8), as)]["field"]
    d["field"] = [[v === nothing || isnan(v) ? nothing : v for v in row] for row in field]
    open(io -> JSON.print(io, d), joinpath(out, "porous.json"), "w")
end

# ------------------------------------------------ p-mean stress gradient split
# J = (mean_e (ρ_e^q σ_e)^P)^(1/P) with the relaxed stress of TopOpt.jl
# (ρ_e^q uses the interpolated density xmin + (1 - xmin) ρ_e). The explicit
# part differentiates the weight at fixed displacements; the rest flows
# through the displacements, i.e. the adjoint solve.
let P = 8, q = 0.5, xmin = 1e-3
    problem = LBeam(;
        length=50,
        height=50,
        upperslab=25,
        lowerslab=25,
        E=1.0,
        ν=0.3,
        force=1.0,
        load_width=5,
    )
    solver = FEASolver(DirectSolver, problem; xmin, penalty=PowerPenaltyFun(3.0))
    cent = centroids(problem)
    # physical (filtered) densities of the stress design, matched by centroid
    tab = readdlm(joinpath(@__DIR__, "julia_out", "stress.txt"); comments=true)
    lookup = Dict(
        (round(tab[k, 1]; digits=3), round(tab[k, 2]; digits=3)) => tab[k, 3] for
        k in axes(tab, 1)
    )
    ρ = [lookup[(round(c[1]; digits=3), round(c[2]; digits=3))] for c in cent]
    σ_rel = von_mises_stress_function(solver; stress_exponent=q)
    σ_vm = von_mises_stress_function(solver)
    N = length(ρ)
    J(x) = (sum(σ_rel(PseudoDensities(x)) .^ P) / N)^(1 / P)
    total = Zygote.gradient(J, ρ)[1]
    s = σ_vm(PseudoDensities(ρ))
    dens = @. xmin + (1 - xmin) * ρ
    sr = dens .^ q .* s
    Jv = (sum(sr .^ P) / N)^(1 / P)
    explicit = @. Jv^(1 - P) * sr^(P - 1) / N * s * q * dens^(q - 1) * (1 - xmin)
    adjoint = total .- explicit
    e = argmax(abs.(total))
    h = 1e-6
    fd = (J(ρ .+ h .* (1:N .== e)) - J(ρ .- h .* (1:N .== e))) / (2h)
    println(
        "sens: J = $Jv, element $e: adjoint total = $(total[e]), finite difference = $fd"
    )
    open(joinpath(out, "sens.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "cent" => [collect(c) for c in cent],
                "rho" => ρ,
                "ex" => explicit,
                "ad" => adjoint,
                "tot" => total,
                "sr" => sr,
                "fd_check" => [e, total[e], fd],
            ),
        )
    end
end
