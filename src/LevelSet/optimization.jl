# Standard compliance optimization for arbitrary design representations on a
# shared structural problem.

function _volume_shift(
    sd::AbstractVector, rep::AbstractDesignRepresentation, vol, target::Real, span::Real
)
    T = eltype(sd)
    lo = -T(span)
    hi = T(span)
    f(shift) = vol(rep(sd .+ shift)) - T(target)
    flo = f(lo)
    fhi = f(hi)
    flo <= 0 <= fhi || throw(
        ArgumentError(
            "level_set_compliance_minimization: cannot bracket a signed-distance shift reaching volume fraction $target (values at ±$span are $(flo + target), $(fhi + target)).",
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
    return (lo + hi) / 2
end

function _linear_material_solver(problem::StiffnessTopOptProblem)
    T = TopOptProblems.floattype(problem)
    return FEASolver(DirectSolver, problem; xmin=T(1e-3), penalty=LinearPenaltyFun{T}())
end

function _run_compliance_representation(
    problem::StiffnessTopOptProblem,
    rep::AbstractDesignRepresentation,
    solver;
    x0,
    lower,
    upper,
    max_area::Real,
    maxiter::Integer,
    stop_tol::Real,
    verbose::Bool,
)
    T = TopOptProblems.floattype(problem)
    comp = ComplianceFun(solver)
    vol = VolumeFun(solver)
    obj = x -> comp(rep(x))
    constr = x -> vol(rep(x)) - T(max_area)

    model = Nonconvex.Model(obj)
    Nonconvex.addvar!(model, lower, upper)
    Nonconvex.add_ineq_constraint!(model, constr)
    options = MMAOptions(;
        maxiter=Int(maxiter), tol=Nonconvex.Tolerance(; kkt=T(stop_tol)), verbose=verbose
    )
    history = Vector{Vector{Float64}}()
    result = Nonconvex.optimize(
        model,
        MMA87(),
        copy(x0);
        options,
        callback=(s; kwargs...) -> push!(history, copy(s.x)),
    )
    x_final = T.(result.minimizer)
    densities_final = rep(x_final)
    final_obj = comp(densities_final)
    final_vol = vol(densities_final)
    verbose && println(
        "compliance optimization: obj=",
        final_obj,
        " volume=",
        final_vol,
        " iterations=",
        length(history),
    )
    return (
        problem=problem,
        solver=solver,
        representation=rep,
        x=x_final,
        densities=densities_final,
        objective=final_obj,
        volume=final_vol,
        history=history,
        result=result,
    )
end

"""
    ersatz_compliance_minimization(problem::StiffnessTopOptProblem;
        max_area=0.5, x0=nothing, maxiter=20, stop_tol=1e-3, verbose=false)

Minimize compliance on `problem` with a linear/ersatz material law using
element densities as design variables (`DensityRepresentation`). `problem` is
any `StiffnessTopOptProblem`, for example an `ElasticityProblem`, a
`PointLoadCantilever`, or an `LBeam`. Cells excluded by `getdomainmask(problem)`
are held at zero density and excluded from the volume denominator.
"""
function ersatz_compliance_minimization(
    problem::StiffnessTopOptProblem;
    max_area::Real=0.5,
    x0=nothing,
    maxiter::Integer=20,
    stop_tol::Real=1e-3,
    verbose::Bool=false,
)
    T = TopOptProblems.floattype(problem)
    rep = DensityRepresentation(problem)
    n = design_dimension(rep)
    solver = _linear_material_solver(problem)
    lower = zeros(T, n)
    upper = ones(T, n)
    x_init = if x0 === nothing
        fill(T(max_area), n)
    else
        length(x0) == n || throw(
            DimensionMismatch(
                "ersatz_compliance_minimization: x0 has length $(length(x0)), expected $n.",
            ),
        )
        clamp.(T.(x0), lower, upper)
    end
    return _run_compliance_representation(
        problem, rep, solver; x0=x_init, lower, upper, max_area, maxiter, stop_tol, verbose
    )
end

"""
    level_set_compliance_minimization(problem::StiffnessTopOptProblem;
        max_area=0.5, holes=(), bandwidth=nothing, x0=nothing,
        feasible_initial=true, phi_bound=nothing, maxiter=20, stop_tol=1e-3,
        verbose=false)

Minimize compliance on `problem` using the [`LevelSetRepresentation`](@ref).
The problem must lie on a 2D `RectilinearGrid`; excluded domain cells from
`getdomainmask(problem)` are represented as void. `holes` are `(x, y, r)`
circular holes used to initialize the signed-distance field when `x0` is
omitted. When `feasible_initial=true`, the initial signed-distance field is
shifted to the requested `max_area`.
"""
function level_set_compliance_minimization(
    problem::StiffnessTopOptProblem;
    max_area::Real=0.5,
    holes=(),
    bandwidth=nothing,
    x0=nothing,
    feasible_initial::Bool=true,
    phi_bound=nothing,
    maxiter::Integer=20,
    stop_tol::Real=1e-3,
    verbose::Bool=false,
)
    rect_grid = _require_rect_grid(problem)
    TopOptProblems.getdim(problem) == 2 || throw(
        ArgumentError(
            "level_set_compliance_minimization: only 2D problems are supported, got dimension $(TopOptProblems.getdim(problem)).",
        ),
    )
    T = TopOptProblems.floattype(problem)
    rep = LevelSetRepresentation(problem; bandwidth, phi_bound)
    n = design_dimension(rep)
    solver = _linear_material_solver(problem)
    vol = VolumeFun(solver)
    nelx, nely = rect_grid.nels
    sd_init = if x0 === nothing
        initial_signed_distance(nelx, nely, holes; sizes=rect_grid.sizes)
    else
        length(x0) == n || throw(
            DimensionMismatch(
                "level_set_compliance_minimization: x0 has length $(length(x0)), expected $n.",
            ),
        )
        T.(x0)
    end
    sd_init = clamp.(sd_init, -rep.phi_bound, rep.phi_bound)
    if feasible_initial
        span = T(maximum(rect_grid.sizes .* rect_grid.nels))
        sd_init = sd_init .+ _volume_shift(sd_init, rep, vol, max_area, span)
        sd_init = clamp.(sd_init, -rep.phi_bound, rep.phi_bound)
    end
    lower = fill(-rep.phi_bound, n)
    upper = fill(rep.phi_bound, n)
    result = _run_compliance_representation(
        problem, rep, solver; x0=sd_init, lower, upper, max_area, maxiter, stop_tol, verbose
    )
    return (result..., area_fractions=to_level_set_cells(problem, result.densities.x))
end
