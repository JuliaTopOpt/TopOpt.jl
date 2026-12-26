# Times one compliance gradient with TopOpt.jl on cantilever meshes from 50 to
# 51 200 elements and writes gradcost.json to the directory given as the first
# argument. Each row is [n, t_fwd, t_adj, t_dir, t_fd] in seconds:
#
#   t_fwd  one forward analysis (assembly, Cholesky factorization, solve,
#          compliance), best of 3;
#   t_adj  the extra time of the adjoint gradient: Zygote.gradient of
#          ComplianceFun (best of 3) minus t_fwd; for compliance λ = u, so
#          the extra work is only the element energies;
#   t_dir  the direct method: one solve per design variable with the forward
#          factorization, right-hand side -g'(x_e) K_e⁰ u_e;
#   t_fd   forward finite differences: one new analysis per design variable.
#
# For large n the direct and finite-difference times are extrapolated from a
# subset of the n solves (400 and 60). Run it with one BLAS thread to time a
# single core.
using TopOpt, JSON, LinearAlgebra, SparseArrays, Random, Zygote
using TopOpt.TopOptProblems: rawmatrix, getncells

BLAS.set_num_threads(1)
out = ARGS[1]
mkpath(out)

const P, EMIN = 3.0, 1e-9

# left edge clamped, unit downward load at the middle of the right edge
function cantilever(nelx, nely)
    return ElasticityProblem(
        RectilinearGrid((nelx, nely), (1.0, 1.0)),
        1.0,
        0.3;
        supports=[(x -> x[1] <= 1e-9, 1:2)],
        loads=[((Float64(nelx), Float64(nely - nely ÷ 2)), (0.0, -1.0))],
        planestress=true,
    )
end

function timings(nelx, nely, rng)
    problem = cantilever(nelx, nely)
    solver = FEASolver(DirectSolver, problem; xmin=EMIN, penalty=PowerPenaltyFun(P))
    comp = ComplianceFun(solver)
    n = getncells(problem)
    x = 0.3 .+ 0.4 .* rand(rng, n)
    c(z) = comp(PseudoDensities(z))
    # best of 3: the forward analysis and the full adjoint gradient
    t_fwd = minimum(@elapsed(c(x)) for _ in 1:3)
    t_grad = minimum(@elapsed(Zygote.gradient(c, x)) for _ in 1:3)
    # direct method with the factorization of the forward analysis
    K = Symmetric(sparse(solver.globalinfo.K))
    free = setdiff(1:size(K, 1), problem.ch.prescribed_dofs)
    F = cholesky(Symmetric(sparse(K)[free, free]))
    u = solver.u
    cd = problem.metadata.cell_dofs
    Kes = solver.elementinfo.Kes
    dg(t) = P * (1 - EMIN) * t^(P - 1)
    m = min(n, 400)
    rhs = zeros(size(K, 1))
    t_dir =
        @elapsed(
            for e in 1:m
                fill!(rhs, 0)
                rhs[cd[:, e]] .= -dg(x[e]) .* (rawmatrix(Kes[e]) * u[cd[:, e]])
                F \ rhs[free]
            end
        ) / m * n
    # finite differences: a new analysis per design variable
    m = min(n, 60)
    xp = copy(x)
    t_fd = @elapsed(
        for e in 1:m
            xp .= x
            xp[e] += 1e-6
            c(xp)
        end
    ) / m * n
    return [n, t_fwd, max(t_grad - t_fwd, 0.0), t_dir, t_fd]
end

rng = MersenneTwister(0)
timings(10, 6, rng)  # compile
rows = map(((10, 5), (20, 10), (40, 20), (80, 40), (160, 80), (320, 160))) do (nelx, nely)
    r = timings(nelx, nely, rng)
    println(
        "n = $(Int(r[1])): forward $(r[2]) s, adjoint +$(r[3]) s, direct $(r[4]) s, FD $(r[5]) s",
    )
    return r
end
open(io -> JSON.print(io, rows), joinpath(out, "gradcost.json"), "w")
