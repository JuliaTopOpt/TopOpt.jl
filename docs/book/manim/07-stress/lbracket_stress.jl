# Computes the data for the stress-chapter L-bracket figures (07-stress).
# Mirrors Approach 1 of docs/tutorials/global_stress.qmd (relaxed stress,
# normalized p-mean with adaptive c, MMA chunks) and adds a compliance-optimal
# design at the same volume. Writes plain-text tables.
using TopOpt, LinearAlgebra
using ChainRulesCore: ignore_derivatives
using Ferrite: Ferrite

out = ARGS[1]
E, ν, f = 1.0, 0.3, 1.0
problem = LBeam(;
    length=50, height=50, upperslab=25, lowerslab=25, E=E, ν=ν, force=f, load_width=5
)
xmin = 1e-3
solver = FEASolver(DirectSolver, problem; xmin=xmin, penalty=PowerPenaltyFun(3.0))
filter = DensityFilterFun(solver; rmin=2.0)
volfrac = VolumeFun(solver)
N = length(solver.vars)
σ_micro = von_mises_stress_function(solver)
σ_rel = von_mises_stress_function(solver; stress_exponent=0.5)

grid = problem.ch.dh.grid
cent = map(grid.cells) do c
    xs = [grid.nodes[n].x for n in c.nodes]
    return sum(xs) / length(xs)
end

x_solid = ones(N)
σ_solid = σ_rel(filter(PseudoDensities(x_solid)))
σlim = 1.75 * maximum(σ_solid)
println("solid peak = ", maximum(σ_solid), "  σlim = ", σlim)

obj = x -> volfrac(filter(PseudoDensities(x)))
alg = MMA87(; dualoptimizer=ConjugateGradient())

P = 8
c = Ref(maximum(σ_solid) / (norm(σ_solid, P) / N^(1 / P)))
hist = Vector{NTuple{4,Float64}}()
chunk = Ref(1)
constr_pnorm = x -> begin
    s = σ_rel(filter(PseudoDensities(x)))
    val = c[] * (norm(s, P) / N^(1 / P)) / σlim - 1
    ignore_derivatives() do
        return push!(hist, (chunk[], c[], val + 1, maximum(s) / σlim))
    end
    val
end
update_pnorm! = x -> begin
    s = σ_rel(filter(PseudoDensities(x)))
    c[] = maximum(s) / (norm(s, P) / N^(1 / P))
end

function run_chunks(
    constr, x0, chunks, maxiter; (update!)=(x, j) -> nothing, label="", keep_best=true
)
    model = Model(obj)
    addvar!(model, zeros(N), ones(N))
    add_ineq_constraint!(model, constr)
    x = copy(x0)
    global chunk_designs = Vector{Vector{Float64}}()
    for j in 1:chunks
        chunk[] = j
        update!(x, j)
        tol =
            j == chunks ? Nonconvex.Tolerance(; kkt=1e-4) : Nonconvex.Tolerance(; kkt=1e-3)
        options = MMAOptions(; maxiter, tol, keep_best)
        r = optimize(model, alg, x; options)
        x = r.minimizer
        push!(chunk_designs, copy(x))
        println(
            "$label chunk $j: V=$(round(obj(x), digits=3)), constr=$(round(constr(x), digits=4))",
        )
    end
    return x
end
run_chunks(
    constr_pnorm, x_solid, 4, 70; (update!)=(x, j) -> update_pnorm!(x), label="p-norm"
)
# pick the lightest chunk result whose true relaxed peak is within 2% of the limit
cands = [
    (obj(x), maximum(σ_rel(filter(PseudoDensities(x)))) / σlim, j) for
    (j, x) in enumerate(chunk_designs)
]
println("chunk results (V, max rel/σlim, chunk): ", cands)
ok = [c for c in cands if c[2] <= 1.02]
jbest = isempty(ok) ? argmin(c -> c[2], cands)[3] : argmin(c -> c[1], ok)[3]
println("using chunk ", jbest)
x1 = chunk_designs[jbest]
V1 = obj(x1)

# compliance-optimal design at the same volume
comp = ComplianceFun(solver)
cobj = x -> comp(filter(PseudoDensities(x)))
model = Model(cobj)
addvar!(model, zeros(N), ones(N))
add_ineq_constraint!(model, x -> volfrac(filter(PseudoDensities(x))) - V1)
r = optimize(
    model,
    alg,
    fill(V1, N);
    options=MMAOptions(; maxiter=300, tol=Nonconvex.Tolerance(; kkt=1e-4)),
)
x2 = r.minimizer
println("compliance design V=", obj(x2), " c=", cobj(x2))

function dump(name, x)
    ρ = filter(PseudoDensities(x)).x
    sm = σ_micro(filter(PseudoDensities(x)))
    sr = σ_rel(filter(PseudoDensities(x)))
    open(joinpath(out, name * ".txt"), "w") do io
        println(io, "# cx cy rho sigma_micro sigma_rel ; sigma_lim=", σlim)
        for i in 1:N
            println(io, cent[i][1], " ", cent[i][2], " ", ρ[i], " ", sm[i], " ", sr[i])
        end
    end
    return println(
        name,
        ": V=",
        obj(x),
        " compliance=",
        cobj(x),
        " max micro(solid ρ>0.5)=",
        maximum(sm[ρ .> 0.5]),
        " max rel=",
        maximum(sr),
    )
end
dump("solid", x_solid)
dump("stress", x1)
dump("compliance", x2)
open(joinpath(out, "history.txt"), "w") do io
    println(io, "# eval chunk c cPsi/slim max_rel/slim")
    for (i, h) in enumerate(hist)
        println(io, i, " ", h[1], " ", h[2], " ", h[3], " ", h[4])
    end
end
