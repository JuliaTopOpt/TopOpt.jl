# Computes the data for the buckling-chapter truss figures (08-buckling).
# Mirrors docs/tutorials/buckling.qmd: the 2D truss tim_2d.json, compliance-only
# MMA baseline, then the SDP barrier method (SDPBarrierAlg with Ipopt) for the
# stability constraint K + c Kσ ⪰ 0, for c = 1 (the tutorial value) and c = 5.
# For every design it records the smallest eigenvalue of S = K + c Kσ, the
# critical load factor λ_cr of K φ = -λ Kσ φ on the free DOFs, and the
# critical mode. With keep_all = true it also records every barrier stage.
# Writes one JSON file. Usage: julia buckling_sdp_run.jl out.json
using TopOpt, LinearAlgebra, Zygote
using Nonconvex, NonconvexSemidefinite, NonconvexIpopt
const Ferrite = TopOpt.Ferrite  # TopOpt loads Ferrite; no direct dependency needed
using JSON

out = ARGS[1]
tut = joinpath(@__DIR__, "..", "..", "..", "tutorials", "tim_2d.json")
node_points, elements, _, _, fixities, load_cases = load_truss_json(tut)
loads = load_cases["0"]
mats = TrussFEAMaterial(1.0, 0.3)
crosssecs = TrussFEACrossSec(800.0)
problem = TrussProblem(node_points, elements, loads, fixities, mats, crosssecs)
ncells = length(elements)

xmin, V = 0.0001, 0.5
x0 = fill(1.0, ncells)
solver = FEASolver(DirectSolver, problem; xmin=xmin)
ch = problem.ch
dh = ch.dh
comp = ComplianceFun(solver)
dp = DisplacementFun(solver)
assemble_k = AssembleKFun(problem)
element_k = ElementKFun(solver)
truss_element_kσ = TrussElementKσFun(problem, solver)
volfrac = VolumeFun(solver)

# node -> (x dof, y dof)
nodedofs = zeros(Int, length(node_points), 2)
for (ci, cell) in enumerate(dh.grid.cells)
    cd = Ferrite.celldofs(dh, ci)
    for (a, n) in enumerate(cell.nodes)
        nodedofs[n, :] = cd[(2a - 1):(2a)]
    end
end
free = setdiff(1:Ferrite.ndofs(dh), ch.prescribed_dofs)

function matrices(x)
    xd = PseudoDensities(x)
    u = dp(xd)
    K = assemble_k(element_k(xd))
    Kσ = assemble_k(truss_element_kσ(u, xd))
    return u, K, Kσ
end

function buckling_matrix(x, c)
    xd = PseudoDensities(x)
    u = dp(xd)
    K = apply_boundary_with_meandiag!(assemble_k(element_k(xd)), ch)
    Kσ = apply_boundary_with_zerodiag!(assemble_k(truss_element_kσ(u, xd)), ch)
    return Array(K + c * Kσ)
end

function diagnose(x, c)
    u, K, Kσ = matrices(x)
    Kf = Symmetric(Matrix(K)[free, free])
    Kσf = Symmetric(Matrix(Kσ)[free, free])
    # K φ = -λ Kσ φ  <=>  (-Kσ) φ = (1/λ) K φ; the largest 1/λ gives λ_cr
    F = eigen(Symmetric(-Matrix(Kσf)), Kf)
    i = argmax(F.values)
    λcr = 1 / F.values[i]
    φ = zeros(Ferrite.ndofs(dh))
    φ[free] = F.vectors[:, i] / maximum(abs, F.vectors[:, i])
    return Dict(
        "compliance" => comp(PseudoDensities(x)),
        "volume" => volfrac(PseudoDensities(x)),
        "lambda_min_S" => eigmin(Symmetric(buckling_matrix(x, c))),
        "lambda_cr" => λcr,
        "x" => x,
        "u" => [u[nodedofs[n, :]] for n in axes(nodedofs, 1)],
        "mode" => [φ[nodedofs[n, :]] for n in axes(nodedofs, 1)],
    )
end

obj = x -> comp(PseudoDensities(x))
vol_constr(x) = volfrac(PseudoDensities(x)) - V

# compliance-only baseline (independent of c)
model1 = Model(obj)
addvar!(model1, zeros(ncells), ones(ncells))
add_ineq_constraint!(model1, vol_constr)
t1 = @elapsed r1 = optimize(
    model1, MMA87(), x0; options=MMAOptions(; maxiter=200, tol=Tolerance(; kkt=1e-4))
)
println("compliance-only: obj = ", r1.minimum, "  time = ", t1)

# the same compliance-only problem with Ipopt (L-BFGS), for the MMA/Ipopt comparison
t1i = @elapsed r1i = optimize(
    model1,
    IpoptAlg(),
    x0;
    options=IpoptOptions(; max_iter=200, hessian_approximation="limited-memory"),
)
println("compliance-only (Ipopt): obj = ", r1i.minimum, "  time = ", t1i)

runs = Dict{String,Any}()
for c in (1.0, 5.0)
    S0min = eigmin(Symmetric(buckling_matrix(x0, c)))
    println("c = ", c, ": λ_min(S(x0)) = ", S0min)
    entry = Dict{String,Any}(
        "c" => c, "lambda_min_S_x0" => S0min, "compliance_only" => diagnose(r1.minimizer, c)
    )
    if S0min > 0
        model = Model(obj)
        addvar!(model, zeros(ncells), ones(ncells))
        add_ineq_constraint!(model, vol_constr)
        add_sd_constraint!(model, x -> buckling_matrix(x, c))
        options = SDPBarrierOptions(;
            sub_options=IpoptOptions(; max_iter=200), keep_all=true
        )
        t2 = @elapsed r2 = optimize(model, SDPBarrierAlg(; sub_alg=IpoptAlg()), x0; options)
        stages = map(enumerate(r2.results)) do (k, (f, xk))
            return Dict(
                "stage" => k,
                "barrier_coef" => 0.1^(k - 1),
                "compliance" => f,
                "volume" => volfrac(PseudoDensities(xk)),
                "lambda_min_S" => eigmin(Symmetric(buckling_matrix(xk, c))),
                "lambda_cr" => diagnose(xk, c)["lambda_cr"],
            )
        end
        entry["sdp"] = diagnose(r2.minimizer, c)
        entry["sdp_time"] = t2
        entry["sdp_optimal_stage"] = r2.optimal_ind
        entry["stages"] = stages
        println("  SDP: obj = ", r2.minimum, "  stage = ", r2.optimal_ind, "  time = ", t2)
    end
    runs[string(c)] = entry
end

open(out, "w") do io
    return JSON.print(
        io,
        Dict(
            "nodes" => [collect(n.x) for n in dh.grid.nodes],
            "cells" => [collect(cell.nodes) for cell in dh.grid.cells],
            "fixed_dofs" => ch.prescribed_dofs,
            "loads" => Dict(string(k) => collect(v) for (k, v) in loads),
            "mma_compliance_only" =>
                Dict("compliance" => r1.minimum, "time" => t1, "x" => r1.minimizer),
            "ipopt_compliance_only" =>
                Dict("compliance" => r1i.minimum, "time" => t1i, "x" => r1i.minimizer),
            "runs" => runs,
        ),
    )
end
println("wrote ", out)
