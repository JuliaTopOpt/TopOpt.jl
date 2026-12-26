# Data for the "Galerkin solution is a best approximation" figure of the FEA
# chapter: compliance of a beam in pure bending on successively finer Q4
# meshes, computed with TopOpt.jl, against the exact elasticity value.
#
# Beam [0, L] × [0, h], plane stress. Left edge: u_x = 0 (a symmetry plane),
# u_y = 0 at the corner (0, 0). Right edge: the linear traction
# t_x = M (y − h/2) / I of a pure bending moment M, applied as consistent
# nodal loads. The exact solution u_x = M x (y − h/2)/(E I),
# u_y = −M (x² + ν (y − h/2)²)/(2 E I) satisfies these conditions, so the
# exact compliance is c = M² L/(E I) with I = h³/12 (no singularities); pinning
# the corner instead of the mid-height node only adds a rigid vertical
# translation, which does no work.
#
# Usage: julia --project=<repo root> galerkin_data.jl <output directory>
using TopOpt, JSON

out = ARGS[1]
mkpath(out)

L, h, E, ν, M = 4.0, 1.0, 1.0, 0.3, 1.0
I = h^3 / 12
c_exact = M^2 * L / (E * I)

results = Dict{String,Any}[]
for n in (1, 2, 4, 8, 16, 32)
    nx, ny = 4n, n
    dy = h / ny
    t(y) = M * (y - h / 2) / I
    loads = Tuple{Vector{Float64},Vector{Float64}}[]
    for j in 0:ny
        y = j * dy
        f = 0.0
        j > 0 && (f += dy * (t(y - dy) + 2t(y)) / 6)   # segment below the node
        j < ny && (f += dy * (2t(y) + t(y + dy)) / 6)  # segment above the node
        push!(loads, ([L, y], [f, 0.0]))
    end
    problem = ElasticityProblem(
        RectilinearGrid((nx, ny), (L / nx, dy)),
        E,
        ν;
        supports=[
            (x -> abs(x[1]) <= 1e-9, 1:1),
            (x -> abs(x[1]) <= 1e-9 && abs(x[2]) <= 1e-9, 2:2),
        ],
        loads=loads,
        planestress=true,
    )
    solver = FEASolver(DirectSolver, problem; xmin=1e-9, penalty=PowerPenaltyFun(1.0))
    solver.vars .= 1.0
    solver()
    c = ComplianceFun(solver)(PseudoDensities(ones(getncells(problem))))
    push!(
        results,
        Dict(
            "n_through_depth" => n,
            "h_e" => dy,
            "ndofs" => length(solver.u),
            "c" => c,
            "ratio" => c / c_exact,
        ),
    )
    println("n = $n: c_h = $c, c_h/c = $(c / c_exact)")
end
open(
    io -> JSON.print(
        io, Dict("c_exact" => c_exact, "L" => L, "h" => h, "runs" => results), 1
    ),
    joinpath(out, "galerkin.json"),
    "w",
)
