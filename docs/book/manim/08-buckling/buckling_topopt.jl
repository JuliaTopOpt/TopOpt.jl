# Computes the continuum buckling data of the buckling chapter with TopOpt.jl
# (ElasticityProblem, FEASolver and `buckling`, which assembles K and the
# geometric stiffness Kσ) and writes JSON files to the directory given as the
# first argument:
#
#   column.json   a Q4 cantilever column (length 10, width 1, clamped base,
#                 unit compressive load on the top): λ_cr against Euler's
#                 π²EI/(4L²) for 1, 2, 4 and 8 elements across the width, the
#                 first mode of the 2 × 20 mesh, and K, Kσ and f of that mesh
#                 for the LOBPCG figure;
#   void.json     a 40 × 30 density design (solid plate on two columns, thin
#                 void gap above a pedestal): the first critical factors and
#                 modes with Kσ scaled like K, and with Kσ = 0 where ρ < 0.1;
#   bcspec.json   the spectrum of S = K + c Kσ at c = 0.5 λ_cr of a 4 × 12
#                 column as TopOpt.jl assembles it (mean diagonal on the
#                 constrained DOFs of K, zero rows and columns in Kσ), and of
#                 the reduced free-DOF matrix.
#
# Nodes and DOFs are written in the order j (nx + 1) + i, DOFs (x, y) per node,
# which the figures use.
using TopOpt, JSON, LinearAlgebra, SparseArrays
using TopOpt.TopOptProblems: rawmatrix, getncells

out = ARGS[1]
mkpath(out)

const PENALTY_P = 3.0

# column/plate of nx × ny square elements of size h, base clamped, a total
# unit downward load shared by the top nodes
function clamped_block(nx, ny, h)
    top = [(i * h, ny * h) for i in 0:nx]
    return ElasticityProblem(
        RectilinearGrid((nx, ny), (h, h)),
        1.0,
        0.3;
        supports=[(x -> x[2] <= 1e-9, 1:2)],
        loads=[(p, (0.0, -1.0 / length(top))) for p in top],
        planestress=true,
    )
end

# permutation from TopOpt.jl's DOF numbering to the node-major order
function node_order(problem, nx, h)
    grid = problem.ch.dh.grid
    cd = problem.metadata.cell_dofs
    nnodes = length(grid.nodes)
    perm = zeros(Int, 2 * nnodes)
    xy = zeros(nnodes, 2)
    for (e, cell) in enumerate(grid.cells), (a, n) in enumerate(cell.nodes)
        x = grid.nodes[n].x
        k = round(Int, x[2] / h) * (nx + 1) + round(Int, x[1] / h)
        xy[k + 1, :] .= x
        perm[2k + 1] = cd[2a - 1, e]
        perm[2k + 2] = cd[2a, e]
    end
    return perm, xy
end

function elements(nx, ny)
    return [
        [
            j * (nx + 1) + i,
            j * (nx + 1) + i + 1,
            (j + 1) * (nx + 1) + i + 1,
            (j + 1) * (nx + 1) + i,
        ] for j in 0:(ny - 1) for i in 0:(nx - 1)
    ]
end

# the k smallest positive λ of (K + λ Kσ) φ = 0 on the free DOFs
function critical(K, Kσ, free, k)
    F = eigen(Symmetric(Matrix(-Kσ[free, free])), Symmetric(Matrix(K[free, free])))
    order = sortperm(F.values; rev=true)[1:k]  # μ = 1/λ, largest first
    modes = zeros(size(K, 1), k)
    modes[free, :] .= F.vectors[:, order]
    return 1 ./ F.values[order], modes
end

# solve, then K and Kσ with the element factors of K (TopOpt.jl's default);
# `ks` replaces the factors of Kσ when given
function analyse(problem, x; xmin=1e-3, p=PENALTY_P, ks=nothing)
    solver = FEASolver(DirectSolver, problem; xmin, penalty=PowerPenaltyFun(p))
    solver.vars .= x
    solver()
    K, Kσ = buckling(
        problem, solver.globalinfo, solver.elementinfo, x, solver.penalty, xmin
    )
    K, Kσ = sparse(K), sparse(Kσ)  # full storage, also from a Symmetric wrapper
    if ks !== nothing
        # Kσ from the unscaled element matrices, scaled by `ks`
        Kσs = TopOpt.TopOptProblems.get_Kσs(
            problem,
            solver.u,
            solver.elementinfo.cellvalues,
            ones(length(x)),
            PowerPenaltyFun(1.0),
            0.0,
        )
        cd = problem.metadata.cell_dofs
        I, J, V = Int[], Int[], Float64[]
        for e in eachindex(Kσs), b in axes(cd, 1), a in axes(cd, 1)
            push!(I, cd[a, e])
            push!(J, cd[b, e])
            push!(V, ks[e] * Kσs[e][a, b])
        end
        Kσ = sparse(I, J, V, size(K)...)
    end
    free = setdiff(1:size(K, 1), problem.ch.prescribed_dofs)
    return solver, K, Kσ, free
end

dense(A) = [collect(r) for r in eachrow(Matrix(A))]

# -------------------------------------------------------------- Q4 column
let L = 10.0, H = 1.0
    rows = []
    d = Dict{String,Any}()
    for n in (1, 2, 4, 8)
        h = H / n
        ny = round(Int, L / h)
        problem = clamped_block(n, ny, h)
        solver, K, Kσ, free = analyse(problem, ones(n * ny))
        λ, modes = critical(K, Kσ, free, 2)
        euler = π^2 * H^3 / 12 / (4 * L^2)
        push!(rows, [n, λ[1], euler])
        println("column n = $n: λ_cr = $(λ[1]), Euler = $euler, ratio = $(λ[1] / euler)")
        if n == 2
            perm, xy = node_order(problem, n, h)
            f = solver.globalinfo.f
            d["xy"] = [collect(r) for r in eachrow(xy)]
            d["en"] = elements(n, ny)
            d["mode"] = modes[perm, 1]
            # matrices of the LOBPCG figure, free DOFs only
            fr = [k for k in perm if k in free]
            d["K"] = dense(K[fr, fr])
            d["Ks"] = dense(Kσ[fr, fr])
            d["lam"] = λ[1]
        end
    end
    d["rows"] = rows
    open(io -> JSON.print(io, d), joinpath(out, "column.json"), "w")
end

# ------------------------------------------------------ void-mode design
function portal(nx=40, ny=30, colw=4, plate=5, gap=2)
    ρ = zeros(ny, nx)  # row 1 at the bottom
    ρ[:, 1:colw] .= 1
    ρ[:, (nx - colw + 1):nx] .= 1
    ρ[(ny - plate + 1):ny, :] .= 1
    ρ[1:(ny - plate - gap), (colw + 3):(nx - colw - 2)] .= 1
    return ρ
end

let nx = 40, ny = 30
    ρ = portal(nx, ny)
    x = vec(permutedims(ρ))  # cell (i, j) at i + (j - 1) nx, as in RectilinearGrid
    problem = clamped_block(nx, ny, 1.0)
    perm, xy = node_order(problem, nx, 1.0)
    d = Dict{String,Any}("rho" => [collect(r) for r in eachrow(ρ)])
    d["xy"] = [collect(r) for r in eachrow(xy)]
    d["en"] = elements(nx, ny)
    cd = problem.metadata.cell_dofs
    function run(xmin, threshold; k=4)
        g = @. xmin + (1 - xmin) * x^PENALTY_P
        ks = threshold === nothing ? nothing : ifelse.(x .< threshold, 0.0, g)
        solver, K, Kσ, free = analyse(problem, x; xmin, ks)
        λ, modes = critical(K, Kσ, free, k)
        # share of the elastic modal energy φᵀKφ in elements with ρ < 0.5
        Kes = solver.elementinfo.Kes
        efrac = map(1:k) do m
            e = [
                g[c] * dot(modes[cd[:, c], m], rawmatrix(Kes[c]) * modes[cd[:, c], m]) for
                c in eachindex(x)
            ]
            return sum(e[x .< 0.5]) / sum(e)
        end
        return λ, modes, efrac
    end
    for (key, thr) in (("same", nothing), ("cut", 0.1))
        λ, modes, efrac = run(1e-3, thr)
        d["$(key)_lam"] = λ
        d["$(key)_mode"] = modes[perm, 1]
        d["$(key)_efrac"] = efrac
        println("void $key: λ = $λ, energy in void = $efrac")
    end
    d["tab"] = [
        [xm, run(xm, nothing; k=1)[1][1], run(xm, 0.1; k=1)[1][1]] for
        xm in (1e-2, 1e-3, 1e-4)
    ]
    println("void table: ", d["tab"])
    open(io -> JSON.print(io, d), joinpath(out, "void.json"), "w")
end

# ------------------------------------------- spectrum with constrained DOFs
let nx = 4, ny = 12
    problem = clamped_block(nx, ny, 1.0)
    solver, K, Kσ, free = analyse(problem, ones(nx * ny))
    λ, _ = critical(K, Kσ, free, 1)
    c = 0.5 * λ[1]
    fixed = problem.ch.prescribed_dofs
    mK = K[fixed[1], fixed[1]]
    full = eigvals(Symmetric(Matrix(K + c * Kσ)))
    red = eigvals(Symmetric(Matrix(K[free, free] + c * Kσ[free, free])))
    d = Dict(
        "full" => full,
        "red" => red,
        "mK" => mK,
        "nfixed" => length(fixed),
        "lam" => λ[1],
        "c" => c,
        "logdet_full" => sum(log, full),
        "logdet_red" => sum(log, red),
    )
    println(
        "bc spectrum: λ_cr = $(λ[1]), m_K = $mK, artificial = $(count(v -> isapprox(v, mK; rtol=1e-9), full)), ",
        "Δ log det = $(d["logdet_full"] - d["logdet_red"]), nfixed log m_K = $(length(fixed) * log(mK))",
    )
    open(io -> JSON.print(io, d), joinpath(out, "bcspec.json"), "w")
end
