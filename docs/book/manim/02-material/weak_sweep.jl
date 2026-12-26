# Computes the weak-design sweep of the material chapter with TopOpt.jl and
# writes weak.json to the directory given as the first argument: three designs
# on a 24 × 12 plate clamped on the left, each under a unit downward load on
# one node (a node inside a void hole, a floating island, an island held by a
# one-node hinge), solved with linear stiffness E = x_min + (1 - x_min) x for
# 41 values of x_min between 10⁻¹ and 10⁻⁵. For each it stores the compliance
# and the displacement field.
#
# Designs are (nely, nelx) images with row 1 at the top; nodes and DOFs use the
# 88-line numbering (node = (nely + 1) ix + iy with iy from the top, DOFs x, y
# per node), as in the figure code.
using TopOpt, JSON
using TopOpt.TopOptProblems: getncells

out = ARGS[1]
mkpath(out)

const NELX, NELY = 24, 12

function designs()
    d = Dict{String,Any}()
    x = ones(NELY, NELX)
    x[6:7, 17:18] .= 0
    d["shadow"] = (x, (17, 6))   # load node (ix, iy from the top) in the middle of the hole
    x = ones(NELY, NELX)
    x[3:10, 13:22] .= 0          # moat
    x[5:8, 16:19] .= 1           # island
    d["island"] = (x, (19, 6))
    x = copy(d["island"][1])
    x[3:4, 15] .= 1              # a two-element stub whose corner touches the island
    d["hinge"] = (x, (19, 4))
    return d
end

xmins = 10 .^ range(-1, -5; length=41)
res = Dict{String,Any}()
for (name, (img, (ix, iy))) in designs()
    problem = ElasticityProblem(
        RectilinearGrid((NELX, NELY), (1.0, 1.0)),
        1.0,
        0.3;
        supports=[(x -> x[1] <= 1e-9, 1:2)],
        loads=[((Float64(ix), Float64(NELY - iy)), (0.0, -1.0))],
        planestress=true,
    )
    grid = problem.ch.dh.grid
    cd = problem.metadata.cell_dofs
    # densities in TopOpt.jl's cell order and the 88-line DOF of every TopOpt.jl DOF
    x = zeros(getncells(problem))
    perm = zeros(Int, 2 * (NELX + 1) * (NELY + 1))
    for (c, cell) in enumerate(grid.cells)
        ctr = sum(grid.nodes[k].x for k in cell.nodes) / 4
        x[c] = img[NELY - floor(Int, ctr[2]), floor(Int, ctr[1]) + 1]
        for (a, k) in enumerate(cell.nodes)
            p = grid.nodes[k].x
            n88 = (NELY + 1) * round(Int, p[1]) + (NELY - round(Int, p[2]))
            perm[2n88 + 1] = cd[2a - 1, c]
            perm[2n88 + 2] = cd[2a, c]
        end
    end
    cs, us = Float64[], Vector{Float64}[]
    for xm in xmins
        solver = FEASolver(DirectSolver, problem; xmin=xm, penalty=PowerPenaltyFun(1.0))
        comp = ComplianceFun(solver)
        push!(cs, comp(PseudoDensities(x)))
        push!(us, round.(solver.u[perm]; sigdigits=5))
    end
    println("$name: c from $(cs[1]) (x_min = 0.1) to $(cs[end]) (x_min = 1e-5)")
    res[name] = Dict(
        "x" => [collect(r) for r in eachrow(img)],
        "node" => (NELY + 1) * ix + iy,
        "c" => cs,
        "u" => us,
    )
end
open(
    io -> JSON.print(io, Dict("xmins" => xmins, "res" => res)),
    joinpath(out, "weak.json"),
    "w",
)
