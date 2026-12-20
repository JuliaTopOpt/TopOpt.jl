using TopOpt, LinearAlgebra

function linear_representation_solver(problem)
    T = TopOpt.TopOptProblems.floattype(problem)
    return FEASolver(DirectSolver, problem; xmin=T(1e-3), penalty=LinearPenaltyFun{T}())
end

function levelset_initial_design(
    rep::TopOpt.LevelSet.LevelSetRepresentation, solver, holes, target::Real
)
    T = TopOpt.TopOptProblems.floattype(rep.problem)
    rect_grid = getrectgrid(rep.problem)
    nelx, nely = rect_grid.nels
    sd = TopOpt.LevelSet.initial_signed_distance(nelx, nely, holes; sizes=rect_grid.sizes)
    sd = T.(sd)
    sd = clamp.(sd, -rep.phi_bound, rep.phi_bound)
    vol = VolumeFun(solver)
    span = T(maximum(rect_grid.sizes .* rect_grid.nels))
    f(shift) = vol(rep(sd .+ shift)) - T(target)
    lo, hi = -span, span
    flo, fhi = f(lo), f(hi)
    flo <= 0 <= fhi || throw(
        ArgumentError(
            "levelset_initial_design: cannot bracket volume target $target (values $flo, $fhi).",
        ),
    )
    for _ in 1:80
        mid = (lo + hi) / 2
        if f(mid) < 0
            lo = mid
        else
            hi = mid
        end
        abs(hi - lo) <= T(1e-10) && break
    end
    sd = clamp.(sd .+ (lo + hi) / 2, -rep.phi_bound, rep.phi_bound)
    n = design_dimension(rep)
    return sd, fill(-rep.phi_bound, n), fill(rep.phi_bound, n)
end

function solve_representation(
    rep,
    solver,
    objective,
    constraint,
    x0,
    lower,
    upper;
    maxiter::Integer=20,
    stop_tol::Real=1e-3,
)
    obj = x -> objective(rep(x))
    con = x -> constraint(rep(x))
    model = Model(obj)
    addvar!(model, lower, upper)
    add_ineq_constraint!(model, con)
    options = MMAOptions(;
        maxiter=Int(maxiter), tol=Nonconvex.Tolerance(; kkt=stop_tol), verbose=false
    )
    history = Vector{Vector{Float64}}()
    result = optimize(
        model,
        MMA87(),
        copy(x0);
        options,
        callback=(s; kwargs...) -> push!(history, copy(s.x)),
    )
    x = result.minimizer
    densities = rep(x)
    vol = VolumeFun(solver)
    return (
        problem=rep.problem,
        solver=solver,
        representation=rep,
        x=x,
        densities=densities,
        objective=objective(densities),
        volume=vol(densities),
        history=history,
        result=result,
    )
end
