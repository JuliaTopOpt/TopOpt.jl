# Data for the "eigenvalues coalesce" figure of the eigenfrequency chapter:
# maximize the first angular frequency of a clamped–clamped 48 × 16 beam at
# volume 0.5 (linear mass law, density filter) with TopOpt.jl, and record the
# three lowest frequencies of every MMA iterate. Writes plain-text tables to
# the directory given as the first argument.
using TopOpt, LinearAlgebra
using ChainRulesCore: ignore_derivatives
using Ferrite: Ferrite

out = ARGS[1]
mkpath(out)
nx, ny = 48, 16
L = Float64(nx)
problem = ElasticityProblem(
    RectilinearGrid((nx, ny), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> x[1] <= 1e-9 || x[1] >= L - 1e-9, 1:2)],
    planestress=true,
)
solver = FEASolver(DirectSolver, problem; xmin=1e-3, penalty=PowerPenaltyFun(3.0))
dh = problem.ch.dh
grid = dh.grid
N = Ferrite.getncells(grid)
eigs = [EigenfrequencyFun(solver; mode=m) for m in 1:3]   # linear mass law
filt = DensityFilterFun(solver; rmin=2.0)
vol = VolumeFun(solver)

iterates = Vector{Vector{Float64}}()
function obj(x)
    ignore_derivatives(() -> push!(iterates, copy(x)))
    return -eigs[1](filt(PseudoDensities(x)))
end
model = Model(obj)
addvar!(model, zeros(N), ones(N))
add_ineq_constraint!(model, x -> vol(filt(PseudoDensities(x))) - 0.5)
r = optimize(
    model,
    MMA87(),
    fill(0.5, N);
    options=MMAOptions(; maxiter=100, tol=Tolerance(; kkt=1e-6, f=1e-8)),
)

function nodal(vec)
    U = zeros(length(grid.nodes), 2)
    for c in 1:N
        dofs = Ferrite.celldofs(dh, c)
        for (a, n) in enumerate(grid.cells[c].nodes), d in 1:2
            U[n, d] = vec[dofs[2 * (a - 1) + d]]
        end
    end
    return U
end
function writetable(name, A)
    open(joinpath(out, name), "w") do io
        for row in eachrow(A)
            println(io, join(row, " "))
        end
    end
end

# unique iterates (the objective may be evaluated more than once per iteration)
uniq = [iterates[1]]
for x in iterates[2:end]
    x == uniq[end] || push!(uniq, x)
end
hist = zeros(length(uniq), 3)
for (k, x) in enumerate(uniq)
    xp = filt(PseudoDensities(x))
    hist[k, :] = [e(xp) for e in eigs]
end
writetable("crossing_history.txt", hist)
xp = filt(PseudoDensities(r.minimizer))
writetable("crossing_design.txt", reshape(xp.x, :, 1))
writetable("crossing_nodes.txt", reduce(vcat, [n.x[1] n.x[2]] for n in grid.nodes))
writetable("crossing_cells.txt", reduce(vcat, [collect(c.nodes)' for c in grid.cells]))
for m in 1:2
    eigs[m](xp)
    writetable("crossing_mode$(m).txt", nodal(eigs[m].eigenvector))
end
open(joinpath(out, "crossing_summary.txt"), "w") do io
    println(io, "iterations ", size(hist, 1))
    println(io, "omega_uniform ", join(hist[1, :], " "))
    println(io, "omega_final ", join(hist[end, :], " "))
    println(io, "volume ", vol(xp))
    return println(io, "gray_fraction ", count(v -> 0.1 < v < 0.9, xp.x) / N)
end
println(read(joinpath(out, "crossing_summary.txt"), String))
