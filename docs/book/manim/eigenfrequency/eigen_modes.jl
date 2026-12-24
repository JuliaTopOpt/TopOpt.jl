# Computes the data for the eigenfrequency chapter figures: the first three
# vibration modes of the solid 24 × 8 cantilever of the eigenfrequency
# tutorial, and the effect of the mass interpolation on an optimized design.
# Writes plain-text tables to the directory given as the first argument.
using TopOpt, LinearAlgebra
using Ferrite: Ferrite

out = ARGS[1]
mkpath(out)

problem = ElasticityProblem(
    RectilinearGrid((24, 8), (1.0, 1.0)),
    1.0,
    0.3;
    supports=[(x -> abs(x[1]) <= 1e-9, 1:2)],
    planestress=true,
)
solver = FEASolver(DirectSolver, problem; xmin=0.01, penalty=PowerPenaltyFun(3.0))
dh = problem.ch.dh
grid = dh.grid
N = Ferrite.getncells(grid)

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

writetable("nodes.txt", reduce(vcat, [n.x[1] n.x[2]] for n in grid.nodes))
writetable("cells.txt", reduce(vcat, [collect(c.nodes)' for c in grid.cells]))

# 1. Modes of the solid cantilever (x = 1 everywhere).
summary = open(joinpath(out, "summary.txt"), "w")
x1 = ones(N)
for mode in 1:3
    eig = EigenfrequencyFun(solver; mode, mass_penalty=PowerPenaltyFun(3.0))
    ω = eig(PseudoDensities(x1))
    writetable("solid_mode$(mode).txt", nodal(eig.eigenvector))
    println(summary, "solid_omega$(mode) ", ω)
end

# 2. Maximize the first angular frequency at volume 0.5 with two mass laws.
V = 0.5
vol = VolumeFun(solver)
for (tag, mp) in (("power", PowerPenaltyFun(3.0)), ("linear", LinearPenaltyFun{Float64}()))
    eig = EigenfrequencyFun(solver; mode=1, mass_penalty=mp)
    model = Model(x -> -eig(PseudoDensities(x)))
    addvar!(model, fill(0.01, N), ones(N))
    add_ineq_constraint!(model, x -> vol(PseudoDensities(x)) - V)
    result = optimize(
        model,
        MMA87(),
        fill(V, N);
        options=MMAOptions(; maxiter=60, tol=Tolerance(; kkt=1e-5, f=1e-6)),
    )
    xopt = result.minimizer
    ω1 = eig(PseudoDensities(xopt))
    writetable("design_$(tag).txt", reshape(xopt, :, 1))
    writetable("design_$(tag)_mode1.txt", nodal(eig.eigenvector))
    # the same design re-analyzed with the other mass law
    other = tag == "power" ? LinearPenaltyFun{Float64}() : PowerPenaltyFun(3.0)
    eig_other = EigenfrequencyFun(solver; mode=1, mass_penalty=other)
    ω_other = eig_other(PseudoDensities(xopt))
    writetable("design_$(tag)_mode1_other.txt", nodal(eig_other.eigenvector))
    gray = count(x -> 0.05 < x < 0.95, xopt) / N
    println(summary, "design_$(tag)_omega1 ", ω1)
    println(summary, "design_$(tag)_omega1_other_mass ", ω_other)
    println(summary, "design_$(tag)_volume ", vol(PseudoDensities(xopt)))
    println(summary, "design_$(tag)_gray_fraction ", gray)
end
close(summary)
