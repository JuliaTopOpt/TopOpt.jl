# Data for the test-function animation of the FEA chapter: the three-element
# bar of the chapter's exercises (EA = 1, length 3, uniform axial load q = 1,
# left end fixed, right end free), solved with TopOpt.jl as a truss of three
# collinear bars with every vertical DOF fixed. The load is applied as the
# consistent nodal loads qL_e/2 per element end.
#
# Usage: julia --project=<repo root> weakform_data.jl <output directory>
using TopOpt, JSON
using StaticArrays: SVector

out = ARGS[1]
mkpath(out)
nodes = Dict(i => SVector(Float64(i - 1), 0.0) for i in 1:4)
elements = Dict(i => (i, i + 1) for i in 1:3)
loads = Dict(2 => SVector(1.0, 0.0), 3 => SVector(1.0, 0.0), 4 => SVector(0.5, 0.0))
supports = Dict(1 => SVector(true, true), (i => SVector(false, true) for i in 2:4)...)
problem = TrussProblem(
    nodes, elements, loads, supports, TrussFEAMaterial(1.0, 0.3), TrussFEACrossSec(1.0)
)
solver = FEASolver(DirectSolver, problem; xmin=1e-9, penalty=PowerPenaltyFun(1.0))
solver.vars .= 1.0
solver()
dh = problem.ch.dh
ux = zeros(4)
for (ci, cell) in enumerate(TopOpt.Ferrite.getcells(dh.grid))
    d = TopOpt.Ferrite.celldofs(dh, ci)
    ux[cell.nodes[1]] = solver.u[d[1]]
    ux[cell.nodes[2]] = solver.u[d[3]]
end
println("nodal u_x = ", ux, " (exact 3x − x²/2: ", [3x - x^2 / 2 for x in 0:3], ")")
open(
    io -> JSON.print(
        io,
        Dict("x" => collect(0.0:3.0), "u" => ux, "EA" => 1.0, "q" => 1.0, "L" => 3.0),
    ),
    joinpath(out, "weakform_bar.json"),
    "w",
)
