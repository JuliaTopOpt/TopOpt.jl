# Shared-FEA 3D level-set compliance minimization.

function _require_openlsto_grid_3d(problem::StiffnessTopOptProblem)
    rect_grid = _require_rect_grid(problem)
    TopOptProblems.getdim(problem) == 3 || throw(
        ArgumentError(
            "LevelSet 3D OpenLSTO-compatible driver requires a 3D problem, got dimension $(TopOptProblems.getdim(problem)).",
        ),
    )
    all(isapprox.(rect_grid.sizes, 1; atol=1e-10)) || throw(
        ArgumentError(
            "LevelSet 3D OpenLSTO-compatible driver requires unit cell sizes, got $(rect_grid.sizes).",
        ),
    )
    return rect_grid
end

"""
    compliance_minimization_3d(problem::StiffnessTopOptProblem; ...)

Run the 3D level-set compliance-minimization loop on `problem` using the
shared `StiffnessTopOptProblem`/`FEASolver` and
`LevelSetSensitivityAnalysis3D`, while reusing the OpenLSTO 3D level-set,
marching-cubes, fast-marching, velocity-extension, and advection primitives.
The problem must be 3D on a unit-cell `RectilinearGrid`.

Keyword arguments: `holes` (vector of `[x, y, z, r]`), `max_iterations`,
`max_vol` (percentage volume fraction target), `move_limit`, `pin_support`
(`:none`, `:soft`, or `:hard`), `sensitivity_mapping` (`:gauss_least_squares`
or `:local_perturbation`), `perturbation` (local-perturbation magnitude,
default `0.15`), and `verbose`.
"""
function compliance_minimization_3d(
    problem::StiffnessTopOptProblem;
    holes::Vector{Vector{Float64}}=Vector{Vector{Float64}}(),
    max_iterations::Integer=50,
    max_vol::Real=30.0,
    move_limit::Real=0.25,
    pin_support::Symbol=:none,
    sensitivity_mapping::Symbol=:gauss_least_squares,
    perturbation::Real=0.15,
    verbose::Bool=true,
)
    pin_support in (:none, :soft, :hard) || throw(
        ArgumentError(
            "compliance_minimization_3d: pin_support must be :none, :soft, or :hard; got $(repr(pin_support)).",
        ),
    )
    _validate_sensitivity_mapping(sensitivity_mapping)
    sensitivity_mapping === :local_perturbation && _validate_perturbation(perturbation)
    rect_grid = _require_openlsto_grid_3d(problem)
    nelx, nely, nelz = rect_grid.nels
    T = TopOptProblems.floattype(problem)
    solver = FEASolver(DirectSolver, problem; xmin=zero(T), penalty=LinearPenaltyFun{T}())
    sens = LevelSetSensitivityAnalysis3D(problem, solver)
    boundary_conditions = _problem_boundary_conditions(problem)

    lsm = OpenLSTO.LevelSet3D(nelx, nely, nelz; holes)
    lsm.boundary_conditions = boundary_conditions
    if pin_support == :hard
        OpenLSTO.fix_solid_face!(lsm, :x, 0)
    end

    compliances = Float64[]
    areas = Float64[]
    bsens = Float64[]
    vsens = Float64[]
    area_fractions_ls = Vector{Float64}(undef, lsm.num_cells)

    for iteration in 1:max_iterations
        OpenLSTO.marching_cubes_wrapper!(lsm)
        OpenLSTO.setup_narrow_band!(lsm)
        OpenLSTO.calculate_volume_fractions!(lsm)

        for e in eachindex(area_fractions_ls)
            v = lsm.volumefraction_vector[e]
            area_fractions_ls[e] = v < 1e-3 ? 1e-3 : v
        end
        set_area_fractions!(sens, area_fractions_ls)
        _solve_forward!(sens)
        compliance = compute_compliance_sensitivities!(sens)
        push!(compliances, compliance)
        push!(areas, sum(lsm.volumefraction_vector) / (nelx * nely * nelz))

        npts = lsm.num_boundary_pts
        resize!(bsens, npts)
        resize!(vsens, npts)
        if sensitivity_mapping === :gauss_least_squares
            for i in 1:npts
                x = lsm.boundary_pts_one_vector[3i - 2]
                y = lsm.boundary_pts_one_vector[3i - 1]
                z = lsm.boundary_pts_one_vector[3i]
                s = hex_boundary_sensitivity(sens, x, y, z)
                bs = -s
                if x >= nelx - 2 && z <= 2
                    bs = 1.0e5
                elseif pin_support == :soft && x <= 2
                    bs = 1.0e5
                end
                bsens[i] = bs
                vsens[i] = -1.0
            end
        else
            local_bsens, local_vsens = _local_perturbation_sensitivities_3d(
                lsm, sens.element_sensitivities, 1e-3, perturbation; support=1.5
            )
            for i in 1:npts
                x = lsm.boundary_pts_one_vector[3i - 2]
                z = lsm.boundary_pts_one_vector[3i]
                bs = local_bsens[i]
                if x >= nelx - 2 && z <= 2
                    bs = 1.0e5
                elseif pin_support == :soft && x <= 2
                    bs = 1.0e5
                end
                bsens[i] = bs
                vsens[i] = local_vsens[i]
            end
        end

        OpenLSTO.perform_optimization_3d(
            lsm.boundary_pts_one_vector,
            lsm.boundary_areas,
            bsens,
            vsens,
            max_vol,
            move_limit,
            nelx,
            nely,
            nelz,
            lsm.volumefraction_vector;
            out=lsm.opt_vel,
        )

        OpenLSTO.extrapolate_velocities!(lsm)
        OpenLSTO.reinitialise!(lsm)
        OpenLSTO.setup_narrow_band!(lsm)
        OpenLSTO.fast_marching_method!(lsm, lsm.indices_considered_inside)
        lsm.phi_temp .= -lsm.phi_temp
        OpenLSTO.fast_marching_method!(lsm, lsm.indices_considered_outside)
        lsm.phi_temp .= -lsm.phi_temp
        OpenLSTO.advect!(lsm)

        verbose && println(
            rpad(iteration, 4),
            " compliance=",
            round(compliance; digits=4),
            " volfrac=",
            round(areas[end]; digits=4),
        )
    end

    return (
        level_set=lsm,
        problem=problem,
        solver=solver,
        sensitivities=sens,
        boundary_conditions=boundary_conditions,
        compliances=compliances,
        areas=areas,
    )
end
