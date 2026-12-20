# Standard optimization for design representations on a shared structural
# problem.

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

function _run_representation_optimization(
    problem::StiffnessTopOptProblem,
    rep::AbstractDesignRepresentation,
    solver,
    objective_fn;
    x0,
    lower,
    upper,
    max_area::Real,
    maxiter::Integer,
    stop_tol::Real,
    verbose::Bool,
    label::AbstractString,
)
    T = TopOptProblems.floattype(problem)
    vol = VolumeFun(solver)
    obj = x -> objective_fn(rep(x))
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
    final_obj = objective_fn(densities_final)
    final_vol = vol(densities_final)
    verbose && println(
        label,
        ": obj=",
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

function _level_set_initial_design(
    problem::StiffnessTopOptProblem,
    rep::LevelSetRepresentation,
    solver;
    max_area::Real,
    holes,
    x0,
    feasible_initial::Bool,
)
    rect_grid = _require_rect_grid(problem)
    TopOptProblems.getdim(problem) == 2 || throw(
        ArgumentError(
            "level-set driver: only 2D problems are supported, got dimension $(TopOptProblems.getdim(problem)).",
        ),
    )
    T = TopOptProblems.floattype(problem)
    n = design_dimension(rep)
    nelx, nely = rect_grid.nels
    sd_init = if x0 === nothing
        initial_signed_distance(nelx, nely, holes; sizes=rect_grid.sizes)
    else
        length(x0) == n || throw(
            DimensionMismatch(
                "level-set driver: x0 has length $(length(x0)), expected $n."
            ),
        )
        T.(x0)
    end
    sd_init = clamp.(sd_init, -rep.phi_bound, rep.phi_bound)
    if feasible_initial
        vol = VolumeFun(solver)
        span = T(maximum(rect_grid.sizes .* rect_grid.nels))
        sd_init = sd_init .+ _volume_shift(sd_init, rep, vol, max_area, span)
        sd_init = clamp.(sd_init, -rep.phi_bound, rep.phi_bound)
    end
    return sd_init, fill(-rep.phi_bound, n), fill(rep.phi_bound, n)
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
    return _run_representation_optimization(
        problem,
        rep,
        solver,
        ComplianceFun(solver);
        x0=x_init,
        lower,
        upper,
        max_area,
        maxiter,
        stop_tol,
        verbose,
        label="ersatz compliance",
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
    _require_rect_grid(problem)
    rep = LevelSetRepresentation(problem; bandwidth, phi_bound)
    solver = _linear_material_solver(problem)
    x_init, lower, upper = _level_set_initial_design(
        problem, rep, solver; max_area, holes, x0, feasible_initial
    )
    result = _run_representation_optimization(
        problem,
        rep,
        solver,
        ComplianceFun(solver);
        x0=x_init,
        lower,
        upper,
        max_area,
        maxiter,
        stop_tol,
        verbose,
        label="level-set compliance",
    )
    return (result..., area_fractions=to_level_set_cells(problem, result.densities.x))
end

"""
    ersatz_stress_minimization(problem::StiffnessTopOptProblem;
        max_area=0.4, p_norm=6.0, weight_exponent=1.0, area_threshold=0.0,
        x0=nothing, maxiter=20, stop_tol=1e-3, verbose=false)

Minimize the p-norm von Mises stress on `problem` using element densities as
design variables (`DensityRepresentation`) and `StressPNormFun`/`VolumeFun`.
"""
function ersatz_stress_minimization(
    problem::StiffnessTopOptProblem;
    max_area::Real=0.4,
    p_norm::Real=6.0,
    weight_exponent::Real=1.0,
    area_threshold::Real=0.0,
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
                "ersatz_stress_minimization: x0 has length $(length(x0)), expected $n.",
            ),
        )
        clamp.(T.(x0), lower, upper)
    end
    spf = StressPNormFun(solver; p=p_norm, weight_exponent, area_threshold)
    return _run_representation_optimization(
        problem,
        rep,
        solver,
        spf;
        x0=x_init,
        lower,
        upper,
        max_area,
        maxiter,
        stop_tol,
        verbose,
        label="ersatz stress",
    )
end

"""
    level_set_stress_minimization(problem::StiffnessTopOptProblem;
        max_area=0.4, holes=(), bandwidth=nothing, x0=nothing,
        feasible_initial=true, phi_bound=nothing, p_norm=6.0,
        weight_exponent=1.0, area_threshold=0.0, maxiter=20, stop_tol=1e-3,
        verbose=false)

Minimize the p-norm von Mises stress on `problem` using the
[`LevelSetRepresentation`](@ref) and `StressPNormFun`/`VolumeFun`. The problem
must lie on a 2D `RectilinearGrid`.
"""
function level_set_stress_minimization(
    problem::StiffnessTopOptProblem;
    max_area::Real=0.4,
    holes=(),
    bandwidth=nothing,
    x0=nothing,
    feasible_initial::Bool=true,
    phi_bound=nothing,
    p_norm::Real=6.0,
    weight_exponent::Real=1.0,
    area_threshold::Real=0.0,
    maxiter::Integer=20,
    stop_tol::Real=1e-3,
    verbose::Bool=false,
)
    _require_rect_grid(problem)
    rep = LevelSetRepresentation(problem; bandwidth, phi_bound)
    solver = _linear_material_solver(problem)
    x_init, lower, upper = _level_set_initial_design(
        problem, rep, solver; max_area, holes, x0, feasible_initial
    )
    spf = StressPNormFun(solver; p=p_norm, weight_exponent, area_threshold)
    result = _run_representation_optimization(
        problem,
        rep,
        solver,
        spf;
        x0=x_init,
        lower,
        upper,
        max_area,
        maxiter,
        stop_tol,
        verbose,
        label="level-set stress",
    )
    return (result..., area_fractions=to_level_set_cells(problem, result.densities.x))
end
