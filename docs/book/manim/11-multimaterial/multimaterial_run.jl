# Real three-phase (void, soft, stiff) cantilever runs for the Chapter 11 figure.
# Mirrors docs/tutorials/multimaterial.qmd on a smaller mesh (80 x 20, rmin = 2)
# for two density sets: the tutorial's (soft density 0.5) and one where the soft
# phase has the better stiffness-to-mass ratio (soft density 0.2).
# Writes julia_out/mm_<case>.txt with cx cy m_void m_soft m_stiff (filtered).
using TopOpt, Zygote, LinearAlgebra
out = ARGS[1]
Es = [1e-5, 1.0, 4.0]
nmats = 3
problem = PointLoadCantilever((80, 20), (1.0, 1.0), 1.0, 0.3, 1.0)
ncells = getncells(problem)
solver = FEASolver(DirectSolver, problem; xmin=0.0)
filter = DensityFilterFun(solver; rmin=2.0)
comp = ComplianceFun(solver)
interp1 = MaterialInterpolationFun(Es, PowerPenaltyFun(3.0))
grid = problem.ch.dh.grid
cent = map(grid.cells) do c
    xs = [grid.nodes[n].x for n in c.nodes]
    return sum(xs) / length(xs)
end
for (name, dens) in (("tutorial", [0.0, 0.5, 1.0]), ("lightsoft", [0.0, 0.2, 1.0]))
    interp2 = MaterialInterpolationFun(dens, PowerPenaltyFun(1.0))
    obj = y -> comp(interp1(filter(tounit(MultiMaterialVariablesFun(y, nmats)))))
    constr =
        y ->
            sum(interp2(filter(tounit(MultiMaterialVariablesFun(y, nmats)))).x) / ncells -
            0.4
    model = Model(obj)
    y0 = zeros(ncells * (nmats - 1))
    addvar!(model, fill(-10.0, length(y0)), fill(10.0, length(y0)))
    add_ineq_constraint!(model, constr)
    t = @elapsed res = optimize(
        model,
        MMA87(),
        y0;
        options=MMAOptions(; s_init=0.1, maxiter=400, tol=Tolerance(; kkt=1e-3)),
    )
    y = res.minimizer
    fr = filter(tounit(MultiMaterialVariablesFun(y, nmats))).x
    println(
        name,
        ": compliance=",
        obj(y),
        " mass constr=",
        constr(y),
        " time=",
        t,
        " s",
        " mean fractions=",
        vec(sum(fr; dims=1)) ./ ncells,
    )
    open(joinpath(out, "mm_" * name * ".txt"), "w") do io
        println(
            io, "# cx cy m_void m_soft m_stiff ; compliance=", obj(y), " densities=", dens
        )
        for i in 1:ncells
            println(
                io, cent[i][1], " ", cent[i][2], " ", fr[i, 1], " ", fr[i, 2], " ", fr[i, 3]
            )
        end
    end
end
