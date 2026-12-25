# BESO runs for the book figures, computed with TopOpt.jl.
#
# Usage: julia --project=<repo root> topopt_beso.jl job.json result.json
#
# The loop is the one in src/Algorithms/beso.jl (TopOpt.BESO), written out so
# that every iteration can be recorded and sensitivity averaging can be
# switched off for the comparison figure. Each step uses TopOpt.jl's own
# pieces: PointLoadCantilever (plane stress), FEASolver(DirectSolver),
# ComplianceFun, SensFilterFun and the filtered compliance sensitivity that
# BESO calls. With averaging on, the result is checked against TopOpt.BESO
# itself (same final compliance and iteration count).
#
# Element arrays in the result use the column-major order of the 88-line code
# (element e = ely + elx * nely, ely counted from the top), like topopt_simp.jl.

using TopOpt, JSON, LinearAlgebra

const Alg = TopOpt.Algorithms

# perm[c] = index (1-based, 88-line order) of TopOpt.jl cell c
function cell_permutation(problem, nelx, nely)
    grid = problem.ch.dh.grid
    perm = zeros(Int, getncells(grid))
    for (c, cell) in enumerate(grid.cells)
        xs = [grid.nodes[n].x for n in cell.nodes]
        cx = sum(p[1] for p in xs) / length(xs)
        cy = sum(p[2] for p in xs) / length(xs)
        perm[c] = (nely - 1 - floor(Int, cy)) + floor(Int, cx) * nely + 1
    end
    @assert sort(perm) == 1:(nelx * nely)
    return perm
end

function setup(job)
    nelx, nely = Int(job["nelx"]), Int(job["nely"])
    problem = PointLoadCantilever((nelx, nely), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
    solver = FEASolver(
        DirectSolver,
        problem;
        xmin=Float64(job["xmin"]),
        penalty=PowerPenaltyFun(Float64(job["p"])),
    )
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    filter = SensFilterFun(solver; rmin=Float64(job["rmin"]))
    return problem, solver, comp, vol, filter
end

# The BESO loop of src/Algorithms/beso.jl with recording and an averaging switch.
function run_recorded(job)
    nelx, nely = Int(job["nelx"]), Int(job["nely"])
    V, er, tol = Float64(job["V"]), Float64(job["er"]), Float64(job["tol"])
    k, maxiter, average = Int(job["k"]), Int(job["maxiter"]), Bool(job["average"])
    problem, solver, comp, vol, filter = setup(job)
    perm = cell_permutation(problem, nelx, nely)
    function to88(v)
        w = similar(v)
        w[perm] = v
        return w
    end
    nel = nelx * nely
    sens_tol = tol / 100
    cellvolumes, total_volume = vol.cellvolumes, vol.total_volume
    topology = ones(nel)
    vars = copy(topology)
    sens = zeros(nel)
    old_sens = zeros(nel)
    obj_trace = zeros(k)
    cur_vol = true_vol = dot(topology, cellvolumes) / total_volume
    change, iter = 1.0, 0
    frames, comps, vols, ths, raws, avgs = Any[],
    Float64[], Float64[], Float64[], Any[],
    Any[]
    while (change > tol || true_vol > V) && iter < maxiter
        iter += 1
        iter > 1 && (old_sens .= sens)
        cur_vol = max(cur_vol * (1 - er), V)
        obj_trace[1:(k - 1)] .= obj_trace[2:k]
        c = Alg._filtered_compliance_sensitivity!(sens, comp, filter, vars, nothing)
        obj_trace[k] = c
        rmul!(sens, -1)
        push!(raws, to88(copy(sens)))
        (average && iter > 1) && (@. sens = (sens + old_sens) / 2)
        push!(avgs, to88(copy(sens)))
        l1, l2 = minimum(sens), maximum(sens)
        th = l1
        while (l2 - l1) / l2 > sens_tol
            th = (l1 + l2) / 2
            @. topology = Float64(sens > th)
            if dot(topology, cellvolumes) - cur_vol * total_volume > 0
                l1 = th
            else
                l2 = th
            end
        end
        copyto!(vars, topology)
        true_vol = dot(topology, cellvolumes) / total_volume
        push!(frames, to88(copy(topology)))
        push!(comps, c)
        push!(vols, true_vol)
        push!(ths, th)
        if iter >= k
            l = sum(obj_trace[1:(k ÷ 2)])
            h = sum(obj_trace[(k ÷ 2 + 1):k])
            change = abs(l - h) / h
        end
    end
    cfinal = Alg._evaluate_representation(comp, filter, nothing, topology)
    return Dict(
        "frames" => frames,
        "comps" => comps,
        "vols" => vols,
        "ths" => ths,
        "raws" => raws,
        "avgs" => avgs,
        "cfinal" => cfinal,
        "iters" => iter,
        "change" => change,
        "topopt_version" => string(pkgversion(TopOpt)),
    )
end

# TopOpt.BESO on the same problem, for the consistency check.
function run_library(job)
    _, solver, comp, vol, filter = setup(job)
    b = BESO(
        comp,
        vol,
        Float64(job["V"]),
        filter;
        maxiter=Int(job["maxiter"]),
        tol=Float64(job["tol"]),
        p=Float64(job["p"]),
        er=Float64(job["er"]),
        k=Int(job["k"]),
    )
    r = b(ones(length(solver.vars)))
    return r.objval, r.fevals - 1
end

job = JSON.parsefile(ARGS[1])
res = run_recorded(job)
if Bool(job["average"])
    c_lib, it_lib = run_library(job)
    isapprox(c_lib, res["cfinal"]; rtol=1e-8) && it_lib == res["iters"] || error(
        "recorded loop and TopOpt.BESO disagree: c $(res["cfinal"]) vs $c_lib, iterations $(res["iters"]) vs $it_lib",
    )
    res["library_check"] = Dict("cfinal" => c_lib, "iters" => it_lib)
end
open(ARGS[2], "w") do io
    return JSON.print(io, res)
end
