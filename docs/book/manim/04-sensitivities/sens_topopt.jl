# Computes the finite-element data of the sensitivities chapter with TopOpt.jl
# and writes JSON files to the directory given as the first argument:
#
#   adjoint.json     solid 60 × 20 cantilever: element energies of the real
#                    displacement u and of the adjoint λ for J = downward
#                    deflection at the top of mid-span, and dJ/dρ_e by Zygote
#                    through DisplacementFun, with a finite-difference check;
#   selfweight.json  the same cantilever under its own (penalized) weight only:
#                    the stiffness term u_eᵀK_e⁰u_e, the load term 2 f_e⁰ᵀu_e
#                    and ∂c/∂ρ_e from ComplianceFun, with a finite difference;
#   lowrank.json     three load cases with f₃ = 2 f₁ on a solid 40 × 20
#                    cantilever: singular values of F, the compliance of each
#                    case from its own solve and from the r = 2 retained modes;
#   hutchinson.json  24 random load cases: Σ c_i = tr(FᵀK⁻¹F), the running
#                    Hutchinson estimates with Rademacher and Gaussian probes,
#                    and the sensitivity maps of MeanComplianceFun (:exact and
#                    :trace with the first n_v probes).
#
# Element fields are (nely, nelx) arrays with row 1 at the top.
using TopOpt, JSON, LinearAlgebra, SparseArrays, Zygote, Random, Statistics
using TopOpt.TopOptProblems: rawmatrix, getncells

out = ARGS[1]
mkpath(out)

function cantilever(nelx, nely)
    return PointLoadCantilever((nelx, nely), (1.0, 1.0), 1.0, 0.3, 1.0; planestress=true)
end

# element (i, j) from the bottom left -> image row nely - j, column i + 1
function as_grid(problem, nely, v)
    grid = problem.ch.dh.grid
    img = zeros(nely, getncells(grid) ÷ nely)
    for (c, cell) in enumerate(grid.cells)
        x = sum(grid.nodes[n].x for n in cell.nodes) / 4
        img[nely - floor(Int, x[2]), floor(Int, x[1]) + 1] = v[c]
    end
    return [collect(r) for r in eachrow(img)]
end

# DOF of component `d` of the node at (x, y)
function node_dof(problem, x, y, d)
    grid = problem.ch.dh.grid
    cd = problem.metadata.cell_dofs
    for (c, cell) in enumerate(grid.cells), (a, n) in enumerate(cell.nodes)
        p = grid.nodes[n].x
        (abs(p[1] - x) < 1e-9 && abs(p[2] - y) < 1e-9) && return cd[2(a - 1) + d, c]
    end
    return error("no node at ($x, $y)")
end

# u_eᵀ K_e⁰ v_e for every element
function elem_energy(solver, u, v=u)
    cd = solver.problem.metadata.cell_dofs
    Kes = solver.elementinfo.Kes
    return [dot(u[cd[:, e]], rawmatrix(Kes[e]) * v[cd[:, e]]) for e in axes(cd, 2)]
end

# K⁻¹ b with the boundary-condition-applied stiffness matrix of the solver
function ksolve(solver, b)
    K = solver.globalinfo.K
    K = K isa Symmetric ? K : Symmetric(K)
    free = setdiff(1:size(K, 1), solver.problem.ch.prescribed_dofs)
    x = zeros(size(b))
    x[free, :] .= cholesky(Symmetric(sparse(K)[free, free])) \ b[free, :]
    return x
end

const p = 3.0
const emin = 1e-9
dg(x) = p * (1 - emin) * x^(p - 1)

# ------------------------------------------------------------ adjoint field
let nelx = 60, nely = 20
    problem = cantilever(nelx, nely)
    solver = FEASolver(DirectSolver, problem; xmin=emin, penalty=PowerPenaltyFun(p))
    disp = DisplacementFun(solver)
    n = getncells(problem)
    x = ones(n)
    w = zeros(TopOpt.TopOptProblems.ndofs(problem.ch.dh))
    w[node_dof(problem, nelx / 2, nely, 2)] = -1.0  # J = downward deflection there
    J(x) = dot(w, disp(PseudoDensities(x)).u)
    u = disp(PseudoDensities(x)).u
    λ = ksolve(solver, w)
    sens = Zygote.gradient(J, x)[1]
    # finite-difference check on one element a quarter span from the wall
    grid = problem.ch.dh.grid
    cent = [sum(grid.nodes[k].x for k in c.nodes) / 4 for c in grid.cells]
    e = findfirst(
        c -> floor(Int, c[1]) == nelx ÷ 4 && floor(Int, c[2]) == nely - 1 - nely ÷ 2, cent
    )
    h = 1e-6
    fd = (J(x) - J(x .- h .* (1:n .== e))) / h
    adj = -dg(1.0) * elem_energy(solver, λ, u)[e]
    println("adjoint: J = $(J(x)), element $e: Zygote $(sens[e]), formula $adj, FD $fd")
    open(joinpath(out, "adjoint.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "nelx" => nelx,
                "nely" => nely,
                "eu" => as_grid(problem, nely, elem_energy(solver, u)),
                "el" => as_grid(problem, nely, elem_energy(solver, λ)),
                "sens" => as_grid(problem, nely, sens),
                "adj" => sens[e],
                "fd" => fd,
                "J" => J(x),
            ),
        )
    end
end

# -------------------------------------------------------------- self-weight
# TopOpt.jl assembles a body force ρ_m g with g = 9.81 downward, scaled by the
# penalized density like the stiffness. A unit weight per unit volume needs the
# mass density 1/9.81; ElasticityProblem has none, so it is supplied here.
let nelx = 60, nely = 20
    problem = ElasticityProblem(
        RectilinearGrid((nelx, nely), (1.0, 1.0)),
        1.0,
        0.3;
        supports=[(x -> x[1] <= 1e-9, 1:2)],
        loads=[],
        planestress=true,
    )
    @eval TopOpt.TopOptProblems.getdensity(::$(typeof(problem))) = 1 / 9.81
    solver = FEASolver(DirectSolver, problem; xmin=emin, penalty=PowerPenaltyFun(p))
    comp = ComplianceFun(solver)
    n = getncells(problem)
    x = ones(n)
    c(x) = comp(PseudoDensities(x))
    net = Zygote.gradient(c, x)[1]
    u = copy(solver.u)
    cd = problem.metadata.cell_dofs
    fes = solver.elementinfo.fes
    stiff = elem_energy(solver, u)
    load = [2 * dot(fes[e], u[cd[:, e]]) for e in 1:n]
    @assert maximum(abs, net .- dg(1.0) .* (load .- stiff)) < 1e-8 * maximum(abs, net)
    grid = problem.ch.dh.grid
    cent = [sum(grid.nodes[k].x for k in c.nodes) / 4 for c in grid.cells]
    e = findfirst(
        c -> floor(Int, c[1]) == nelx - 3 && floor(Int, c[2]) == nely - 1 - nely ÷ 2, cent
    )
    h = 1e-6
    fd = (c(x) - c(x .- h .* (1:n .== e))) / h
    println(
        "self-weight: element $e: gradient $(net[e]), FD $fd, positive share $(count(>(0), net) / n)",
    )
    open(joinpath(out, "selfweight.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "stiff" => as_grid(problem, nely, stiff),
                "load" => as_grid(problem, nely, load),
                "net" => as_grid(problem, nely, net),
                "fd" => fd,
                "adj" => net[e],
                "frac_pos" => count(>(0), net) / n,
            ),
        )
    end
end

# ---------------------------------------------------------- low-rank loads
let nelx = 40, nely = 20
    problem = cantilever(nelx, nely)
    solver = FEASolver(DirectSolver, problem; xmin=emin, penalty=PowerPenaltyFun(p))
    solver.vars .= 1
    solver()
    ndof = TopOpt.TopOptProblems.ndofs(problem.ch.dh)
    F = zeros(ndof, 3)
    F[node_dof(problem, nelx, nely / 2, 2), 1] = -1.0  # tip load
    F[node_dof(problem, nelx / 2, nely, 2), 2] = -1.0  # mid-span top load
    F[:, 3] .= 2 .* F[:, 1]                             # a scaled copy of load 1
    Uf, S, Vf = svd(F)
    r = count(>(1e-12 * S[1]), S)
    c_exact = [dot(F[:, i], ksolve(solver, F[:, i])) for i in 1:3]
    US = Uf[:, 1:r] .* S[1:r]'
    Q = ksolve(solver, US)
    M = US' * Q
    c_svd = [dot(Vf[i, 1:r], M * Vf[i, 1:r]) for i in 1:3]
    # the same mean through TopOpt.jl's MultiLoad and the SVD estimator
    mean_svd = MeanComplianceFun(MultiLoad(problem, sparse(F)), solver; method=:exact_svd)(
        PseudoDensities(ones(getncells(problem)))
    )
    println(
        "low rank: S = $S, c = $c_exact, via modes $c_svd, MeanComplianceFun = $mean_svd"
    )
    open(joinpath(out, "lowrank.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "S" => S,
                "r" => r,
                "c_exact" => c_exact,
                "c_svd" => c_svd,
                "mean" => mean_svd,
            ),
        )
    end
end

# --------------------------------------------------------------- Hutchinson
let nelx = 40, nely = 20, L = 24, nprobe = 400
    rng = MersenneTwister(3)
    problem = cantilever(nelx, nely)
    solver = FEASolver(DirectSolver, problem; xmin=emin, penalty=PowerPenaltyFun(p))
    n = getncells(problem)
    x = ones(n)
    solver.vars .= x
    solver()
    ndof = TopOpt.TopOptProblems.ndofs(problem.ch.dh)
    # random downward loads on three nodes of the right edge or the right half of the top
    cand = vcat([(nelx, y) for y in 0:nely], [(xx, nely) for xx in (nelx ÷ 2):(nelx - 1)])
    F = zeros(ndof, L)
    for i in 1:L, k in randperm(rng, length(cand))[1:3]
        F[node_dof(problem, cand[k]..., 2), i] = -rand(rng)
    end
    U = ksolve(solver, F)
    c = [dot(F[:, i], U[:, i]) for i in 1:L]
    trace = sum(c)
    ml = MultiLoad(problem, sparse(F))
    # MeanComplianceFun returns the mean over the L cases; × L gives Σ c_i
    exact_fun = MeanComplianceFun(ml, solver; method=:exact)
    exact_map = L .* Zygote.gradient(z -> exact_fun(PseudoDensities(z)), x)[1]
    est = Dict{String,Any}()
    maps = Dict{String,Any}()
    for kind in ("rademacher", "gaussian")
        V = kind == "rademacher" ? rand(rng, [-1.0, 1.0], L, nprobe) : randn(rng, L, nprobe)
        Z = ksolve(solver, F * V)
        single = [dot(F * V[:, k], Z[:, k]) for k in 1:nprobe]
        est[kind] = Dict(
            "single" => single,
            "running" => cumsum(single) ./ (1:nprobe),
            "sigma" => std(single),
        )
        if kind == "rademacher"
            for nv in (1, 10, 100)
                f = MeanComplianceFun(ml, solver; method=:trace, V=V[:, 1:nv])
                g = L .* Zygote.gradient(z -> f(PseudoDensities(z)), x)[1]
                maps[string(nv)] = as_grid(problem, nely, g)
            end
            # check: TopOpt.jl's trace estimator equals the mean of the probe values
            f = MeanComplianceFun(ml, solver; method=:trace, V=V[:, 1:10])
            @assert L * f(PseudoDensities(x)) ≈ sum(single[1:10]) / 10
        end
    end
    println(
        "Hutchinson: Σc = $trace, exact mean × L = $(L * exact_fun(PseudoDensities(x))), ",
        "400 probes: $(est["rademacher"]["running"][end]) (±1), $(est["gaussian"]["running"][end]) (Gaussian)",
    )
    open(joinpath(out, "hutchinson.json"), "w") do io
        return JSON.print(
            io,
            Dict(
                "c" => c,
                "trace" => trace,
                "est" => est,
                "maps" => maps,
                "exact_map" => as_grid(problem, nely, exact_map),
            ),
        )
    end
end
