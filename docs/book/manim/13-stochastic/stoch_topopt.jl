# Computes the load-scenario data of the stochastic chapter with TopOpt.jl and
# writes JSON files to the directory given as the first argument:
#
#   load_rank.json   singular values of two 100-scenario load matrices on a
#                    solid 40 × 20 cantilever, 3 base loads in random
#                    combinations (rank 3) and 100 independent point loads, and
#                    the rank TopOpt.jl's SVD load factorization keeps;
#   estimators.json  relative error of the Hutchinson (Rademacher) and Hadamard
#                    trace estimators of Σ_i f_iᵀK⁻¹f_i against the number of
#                    probes, for the 100 independent loads (200 trials each).
#
# The loads are unit point loads in random directions on random nodes of the
# right half of the cantilever.
using TopOpt, JSON, LinearAlgebra, SparseArrays, Random, Zygote
using TopOpt.TopOptProblems: getncells

out = ARGS[1]
mkpath(out)

const NELX, NELY = 40, 20
problem = PointLoadCantilever((NELX, NELY), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
solver = FEASolver(DirectSolver, problem; xmin=1e-9, penalty=PowerPenaltyFun(3.0))
solver.vars .= 1
solver()
ndof = TopOpt.TopOptProblems.ndofs(problem.ch.dh)
fixed = problem.ch.prescribed_dofs
free = setdiff(1:ndof, fixed)

# x and y DOFs of every node with x ≥ NELX / 2
right_half = let grid = problem.ch.dh.grid, cd = problem.metadata.cell_dofs
    d = Dict{Int,Tuple{Int,Int}}()
    for (c, cell) in enumerate(grid.cells), (a, n) in enumerate(cell.nodes)
        grid.nodes[n].x[1] >= NELX / 2 - 1e-9 && (d[n] = (cd[2a - 1, c], cd[2a, c]))
    end
    [d[k] for k in sort(collect(keys(d)))]
end

function point_loads(L, rng)
    F = zeros(ndof, L)
    for (k, n) in enumerate(randperm(rng, length(right_half))[1:L])
        a = 2π * rand(rng)
        F[right_half[n][1], k] = cos(a)
        F[right_half[n][2], k] = sin(a)
    end
    return F
end

# rank kept by TopOpt.jl's SVD load factorization (default rtol) and its cut-off
function svd_rank(F)
    rows, _, _, inds = TopOpt.Functions._svd_load_factorization(sparse(F))
    return length(inds), max(length(rows), size(F, 2)) * eps()
end

let L = 100, rng = MersenneTwister(1)
    F_low = point_loads(3, rng) * randn(rng, 3, L)
    F_full = point_loads(L, rng)
    s_low = svdvals(F_low[free, :])
    s_full = svdvals(F_full[free, :])
    r_low, tol_low = svd_rank(F_low)
    r_full, tol_full = svd_rank(F_full)
    println("load rank: low $r_low (tol $tol_low), full $r_full (tol $tol_full)")
    open(joinpath(out, "load_rank.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "s_low" => s_low,
                "s_full" => s_full,
                "rtol" => tol_full,
                "r_low" => r_low,
                "r_full" => r_full,
            ),
        )
    end
end

# Sylvester's construction of the n × n Hadamard matrix (n a power of 2)
function hadamard(n)
    H = ones(1, 1)
    while size(H, 1) < n
        H = [H H; H -H]
    end
    return H
end

let L = 100, trials = 200, nvs = (1, 2, 4, 8, 16, 32, 64), rng = MersenneTwister(2)
    F = point_loads(L, rng)
    K = Symmetric(sparse(solver.globalinfo.K)[free, free])
    X = cholesky(K) \ F[free, :]
    C = F[free, :]' * X  # L × L; the diagonal holds the scenario compliances
    exact = tr(C)
    # the same trace from TopOpt.jl's MeanComplianceFun (mean over the L cases)
    ml = MultiLoad(problem, sparse(F))
    x = PseudoDensities(ones(getncells(problem)))
    mean_exact = MeanComplianceFun(ml, solver; method=:exact)(x)
    @assert L * mean_exact ≈ exact
    est(V) = sum(dot(V[:, k], C * V[:, k]) for k in axes(V, 2)) / size(V, 2)
    Vr = rand(rng, [-1.0, 1.0], L, 4)
    @assert L * MeanComplianceFun(ml, solver; method=:trace, V=Vr)(x) ≈ est(Vr)
    H = hadamard(128)[1:L, :]  # rows truncated to L entries
    hut, had = Float64[], Float64[]
    for nv in nvs
        errs = [abs(est(rand(rng, [-1.0, 1.0], L, nv)) - exact) / exact for _ in 1:trials]
        push!(hut, sqrt(sum(abs2, errs) / trials))
        push!(had, abs(est(H[:, 1:nv]) - exact) / exact)
    end
    println("estimators: exact = $exact, Hutchinson rms = $hut, Hadamard = $had")
    open(joinpath(out, "estimators.json"), "w") do io
        return JSON.print(
            io, Dict("nv" => collect(nvs), "hut" => hut, "had" => had, "L" => L)
        )
    end
end
