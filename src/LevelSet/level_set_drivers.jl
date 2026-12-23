# Shared-FEA level-set compliance and stress minimization drivers.
#
# The level-set mesh, signed-distance field, boundary discretization, fast
# marching, and velocity extension use the primitives in TopOpt.OpenLSTO. The
# structural problem, stiffness assembly, linear solve, and boundary
# sensitivities use the shared StiffnessTopOptProblem/FEASolver and
# LevelSetSensitivityAnalysis in this module. The sensitivity_mapping keyword
# selects between OpenLSTO Gauss-point least-squares sensitivities and
# ParaLeSTO discrete-adjoint local-perturbation sensitivities; the stress
# driver also selects element-average or Gauss-point p-norm aggregation.

function _problem_boundary_conditions(problem::StiffnessTopOptProblem)
    loads = [
        (Int(node), Vector{Float64}(f)) for
        (node, f) in sort(collect(TopOptProblems.getcloaddict(problem)))
    ]
    dim = TopOptProblems.getdim(problem)
    node_dofs = problem.metadata.node_dofs
    prescribed = Set(problem.ch.prescribed_dofs)
    nnodes = size(node_dofs, 2)
    supports = Tuple{Int,Vector{Int}}[]
    for comp in 1:dim
        nodes = Int[node for node in 1:nnodes if node_dofs[comp, node] in prescribed]
        isempty(nodes) || push!(supports, (comp, nodes))
    end
    return OpenLSTO.LevelSetBoundaryConditions(loads, supports)
end

"""
    LevelSetResult

The result of [`compliance_minimization`](@ref) or
[`stress_minimization`](@ref). Holds the final level set, its discretized
boundary, the shared structural problem and solver, the sensitivity analysis,
the boundary conditions, and the per-iteration objective and area-fraction
histories.
"""
struct LevelSetResult{L,B,P,S,SA,BC}
    level_set::L
    boundary::B
    problem::P
    solver::S
    sensitivities::SA
    boundary_conditions::BC
    objectives::Vector{Float64}
    areas::Vector{Float64}
end

"""
    area_fractions(result::LevelSetResult)

Re-discretize the final level set and return the per-cell material area
fraction in level-set cell order (x-fastest).
"""
function area_fractions(result::LevelSetResult)
    boundary = OpenLSTO.LevelSetBoundary(result.level_set)
    OpenLSTO.discretise!(boundary, 2)
    OpenLSTO.compute_area_fractions!(boundary)
    return [element.area for element in result.level_set.mesh.elements]
end

function _require_openlsto_grid(problem::StiffnessTopOptProblem)
    rect_grid = _require_rect_grid(problem)
    TopOptProblems.getdim(problem) == 2 || throw(
        ArgumentError(
            "LevelSet OpenLSTO-compatible drivers only support 2D problems, got dimension $(TopOptProblems.getdim(problem)).",
        ),
    )
    all(isapprox.(rect_grid.sizes, 1; atol=1e-10)) || throw(
        ArgumentError(
            "LevelSet OpenLSTO-compatible drivers require unit cell sizes, got $(rect_grid.sizes).",
        ),
    )
    return rect_grid
end

"""
    compliance_minimization(problem::StiffnessTopOptProblem; ...)

Run the level-set compliance-minimization loop on `problem`, using the shared
`StiffnessTopOptProblem`/`FEASolver` for the structural solve and sensitivity
analysis, and the OpenLSTO level-set primitives for boundary evolution. The
problem must be 2D, defined on a unit-cell `RectilinearGrid`; its supports and
loads define the structural boundary conditions.

Keyword arguments match `OpenLSTO.compliance_minimization` (without the
structure-defining parameters): `holes`, `move_limit`, `narrow_band_cells`,
`is_fixed_domain`, `max_iterations`, `max_area`, `max_diff`,
`hole_nucleation`, `hole_cfl`, `hole_l_band`, `new_hole_area_limit`, and
`verbose`. In addition:

- `sensitivity_mapping=:gauss_least_squares` selects the OpenLSTO continuous
  Gauss-point/weighted-least-squares boundary sensitivities;
  `sensitivity_mapping=:local_perturbation` selects the ParaLeSTO discrete
  adjoint mapping through local nodal perturbations of the signed-distance
  field.
- `perturbation=0.15` is the normalized perturbation magnitude used only by
  `sensitivity_mapping=:local_perturbation`.

Dynamic `hole_nucleation` is part of the OpenLSTO variant and is rejected with
the local-perturbation mapping.
"""
function compliance_minimization(
    problem::StiffnessTopOptProblem;
    holes::Union{Nothing,Vector{OpenLSTO.LevelSetHole}}=nothing,
    move_limit::Real=0.5,
    narrow_band_cells::Integer=6,
    is_fixed_domain::Bool=false,
    max_iterations::Integer=300,
    max_area::Real=0.5,
    max_diff::Real=1e-4,
    hole_nucleation::Bool=false,
    hole_cfl::Real=0.15,
    hole_l_band::Real=2.0,
    new_hole_area_limit::Real=0.03,
    sensitivity_mapping::Symbol=:gauss_least_squares,
    perturbation::Real=0.15,
    verbose::Bool=true,
)
    _validate_sensitivity_mapping(sensitivity_mapping)
    if sensitivity_mapping === :local_perturbation
        _validate_perturbation(perturbation)
        hole_nucleation && throw(
            ArgumentError(
                "compliance_minimization: hole_nucleation is not supported with sensitivity_mapping=:local_perturbation.",
            ),
        )
    end
    rect_grid = _require_openlsto_grid(problem)
    nelx, nely = rect_grid.nels
    T = TopOptProblems.floattype(problem)
    solver = FEASolver(DirectSolver, problem; xmin=zero(T), penalty=LinearPenaltyFun{T}())
    sens = LevelSetSensitivityAnalysis(problem, solver)
    boundary_conditions = _problem_boundary_conditions(problem)

    lsm_mesh = OpenLSTO.LevelSetMesh(nelx, nely)
    mesh_area = Float64(lsm_mesh.width) * Float64(lsm_mesh.height)
    level_set = if holes === nothing
        OpenLSTO.LevelSet(lsm_mesh, move_limit, narrow_band_cells, is_fixed_domain)
    else
        OpenLSTO.LevelSet(lsm_mesh, holes, move_limit, narrow_band_cells, is_fixed_domain)
    end
    OpenLSTO.reinitialise!(level_set)
    boundary = OpenLSTO.LevelSetBoundary(level_set)

    h = max(lsm_mesh.width / nelx, lsm_mesh.height / nely)
    h_bar = h
    h_flag = false
    h_lsf = zeros(lsm_mesh.nNodes)
    h_index = hole_nucleation ? fill(false, lsm_mesh.nNodes) : Bool[]
    h_nsens_temp = hole_nucleation ? zeros(lsm_mesh.nNodes, 2) : zeros(0, 0)
    h_esens = hole_nucleation ? zeros(lsm_mesh.nElements, 2) : zeros(0, 0)
    h_nsens = hole_nucleation ? zeros(lsm_mesh.nNodes, 2) : zeros(0, 0)
    lambdas = zeros(2)
    if hole_nucleation
        for inode in 1:(lsm_mesh.nNodes)
            h_nsens_temp[inode, 2] = -1.0
        end
    end

    area_fractions_ls = Vector{Float64}(undef, lsm_mesh.nElements)
    optimise = OpenLSTO.LevelSetOptimizer(boundary.points, move_limit)
    optimise.length_x = Float64(lsm_mesh.width)
    optimise.length_y = Float64(lsm_mesh.height)
    optimise.mesh_area = mesh_area
    optimise.max_area = Float64(max_area)

    n_reinit = 0
    n_iterations = 0
    objectives = Float64[]
    areas = Float64[]
    relative_difference = 1.0

    verbose && println("--------------------------------")
    verbose && println(rpad("Iteration", 10), rpad("Compliance", 14), "Area")
    verbose && println("--------------------------------")

    while n_iterations < max_iterations
        n_iterations += 1

        OpenLSTO.discretise!(boundary, 2)
        OpenLSTO.compute_area_fractions!(boundary)

        for e in 1:(lsm_mesh.nElements)
            a = lsm_mesh.elements[e].area
            area_fractions_ls[e] = a < 1e-3 ? 1e-3 : a
        end

        set_area_fractions!(sens, area_fractions_ls)
        _solve_forward!(sens)
        compute_compliance_sensitivities!(sens)

        if sensitivity_mapping === :gauss_least_squares
            for i in eachindex(boundary.points)
                bsens = compute_boundary_sensitivity(sens, boundary.points[i].coord)
                boundary.points[i].sensitivities[1] = -bsens
                boundary.points[i].sensitivities[2] = -1.0
            end
        else
            bsens, vsens = _local_perturbation_sensitivities_2d(
                level_set,
                boundary,
                sens.element_sensitivities,
                1e-3,
                perturbation;
                support=1.5,
            )
            for i in eachindex(boundary.points)
                boundary.points[i].sensitivities[1] = bsens[i]
                boundary.points[i].sensitivities[2] = vsens[i]
            end
        end

        optimise.boundary_area = boundary.area
        OpenLSTO.solve_with_newton_raphson!(optimise)
        time_step = optimise.timeStep

        if hole_nucleation &&
            n_iterations > 5 &&
            (boundary.area / mesh_area) > 1.05 * max_area
            h_count = OpenLSTO.hole_map!(h_index, lsm_mesh, level_set, h, hole_l_band)

            if h_count > 0
                for inode in 1:(lsm_mesh.nNodes)
                    h_nsens_temp[inode, 1] = 0.0
                end
                for inode in eachindex(h_index)
                    h_index[inode] || continue
                    h_nsens_temp[inode, 1] =
                        -compute_boundary_sensitivity(sens, lsm_mesh.nodes[inode].coord)
                end

                fill!(h_esens, 0.0)
                for iel in 1:(lsm_mesh.nElements)
                    for ind in 1:4
                        inode = lsm_mesh.elements[iel].nodes[ind]
                        h_esens[iel, 1] += 0.25 * h_nsens_temp[inode, 1]
                        h_esens[iel, 2] += 0.25 * h_nsens_temp[inode, 2]
                    end
                end

                fill!(h_nsens, 0.0)
                for iel in 1:(lsm_mesh.nElements)
                    for ind in 1:4
                        inode = lsm_mesh.elements[iel].nodes[ind]
                        h_nsens[inode, 1] += 0.25 * h_esens[iel, 1]
                        h_nsens[inode, 2] += 0.25 * h_esens[iel, 2]
                    end
                end

                lambdas[1] = -optimise.lambda_f
                lambdas[2] = -optimise.lambda_g

                if h_flag
                    fill!(h_lsf, h_bar)
                    OpenLSTO.get_h_lsf!(h_index, h_nsens, lambdas, h_lsf)
                    h_flag = false
                else
                    OpenLSTO.get_h_lsf!(h_index, h_nsens, lambdas, h_lsf)

                    for inode in 1:(lsm_mesh.nNodes)
                        if h_index[inode] && h_lsf[inode] < 0
                            h_flag = true
                        end
                    end

                    area_h_lsf = OpenLSTO.hole_area_fractions(lsm_mesh, h_lsf)
                    area_lsf = OpenLSTO.hole_area_fractions(
                        lsm_mesh, level_set.signedDistance
                    )

                    if h_flag
                        hole_area_fraction = (mesh_area - area_h_lsf) / area_lsf
                        temp_min_h_lsf = 1.0
                        if hole_area_fraction > new_hole_area_limit
                            for inode in 1:(lsm_mesh.nNodes)
                                temp_min_h_lsf = min(temp_min_h_lsf, h_lsf[inode])
                            end
                        end
                        while hole_area_fraction > new_hole_area_limit
                            for inode in 1:(lsm_mesh.nNodes)
                                h_lsf[inode] -= 0.005 * temp_min_h_lsf
                            end
                            area_h_lsf = OpenLSTO.hole_area_fractions(lsm_mesh, h_lsf)
                            hole_area_fraction = (mesh_area - area_h_lsf) / area_lsf
                        end

                        for inode in 1:(lsm_mesh.nNodes)
                            if h_index[inode] && hole_area_fraction > 1e-3
                                if h_lsf[inode] <= h_bar &&
                                    h_lsf[inode] < level_set.signedDistance[inode]
                                    level_set.signedDistance[inode] = h_lsf[inode]
                                end
                            end
                        end
                    end

                    if h_flag
                        OpenLSTO.reinitialise!(level_set)
                    end
                end
            end
        end

        OpenLSTO.compute_velocities!(level_set, boundary.points)
        OpenLSTO.compute_gradients!(level_set)
        is_reinitialised = OpenLSTO.update!(level_set, time_step)

        if !is_reinitialised
            if n_reinit == 20
                OpenLSTO.reinitialise!(level_set)
                n_reinit = 0
            end
        else
            n_reinit = 0
        end
        n_reinit += 1

        area = boundary.area / mesh_area
        push!(objectives, sens.objective)
        push!(areas, area)

        if n_iterations > 5
            objective_value_k = sens.objective
            relative_difference = 0.0
            for i in 1:5
                objective_value_m = objectives[n_iterations - i]
                relative_difference = max(
                    relative_difference,
                    abs((objective_value_k - objective_value_m) / objective_value_k),
                )
            end
        end

        verbose && println(
            rpad(string(n_iterations), 10),
            rpad(string(round(sens.objective; digits=4)), 14),
            round(area; digits=4),
        )

        if relative_difference < max_diff && area < 1.001 * max_area
            break
        end
    end

    return LevelSetResult(
        level_set, boundary, problem, solver, sens, boundary_conditions, objectives, areas
    )
end

"""
    stress_minimization(problem::StiffnessTopOptProblem; ...)

Run the level-set stress-minimization loop on `problem` on the L-beam
benchmark domain (top edge fixed, downward point load on the right edge at
2/5 height). The problem must be 2D, defined on a unit-cell
`RectilinearGrid`; its structural response comes from the shared
`FEASolver`/`LevelSetSensitivityAnalysis`. The objective is the p-norm of the
von Mises stress. Returns a [`LevelSetResult`](@ref) whose `objectives` field
holds the per-iteration p-norm stress.

Keyword arguments match `OpenLSTO.stress_minimization` (without the
structure-defining parameters): `holes`, `move_limit`, `narrow_band_cells`,
`max_iterations`, `max_area`, `max_diff`, `p_norm`, `least_sq_radius`,
`reduced_move_limit`, and `verbose`. The stress variant is selected with:

- `sensitivity_mapping=:gauss_least_squares` (default) or
  `:local_perturbation`, as in [`compliance_minimization`](@ref);
- `stress_aggregation=:element_average` (default OpenLSTO element-average
  stress with density weight `stress_weight_exponent=1` and active threshold
  `stress_area_threshold=0.1`) or `:gauss_point` (Gauss-point p-norm of the
  ParaLeSTO/thesis form with `stress_weight_exponent=1` and no active cutoff by
  default);
- `perturbation=0.15` for the local-perturbation sensitivity mapping;
- `stress_weight_exponent` and `stress_area_threshold` configure the
  density-weighted p-norm stress. The default `stress_area_threshold` is
  `0.1` for `:element_average` and `0.0` for `:gauss_point`.
"""
function stress_minimization(
    problem::StiffnessTopOptProblem;
    holes::Union{Nothing,Vector{OpenLSTO.LevelSetHole}}=nothing,
    move_limit::Real=0.5,
    narrow_band_cells::Integer=6,
    max_iterations::Integer=500,
    max_area::Real=0.4,
    max_diff::Real=5e-4,
    p_norm::Real=6.0,
    least_sq_radius::Real=2.0,
    reduced_move_limit::Real=0.15,
    sensitivity_mapping::Symbol=:gauss_least_squares,
    stress_aggregation::Symbol=:element_average,
    perturbation::Real=0.15,
    stress_weight_exponent::Real=1.0,
    stress_area_threshold::Union{Nothing,Real}=nothing,
    verbose::Bool=true,
)
    _validate_sensitivity_mapping(sensitivity_mapping)
    _validate_stress_aggregation(stress_aggregation)
    if sensitivity_mapping === :local_perturbation
        _validate_perturbation(perturbation)
    end
    p_norm > 0 ||
        throw(ArgumentError("stress_minimization: p_norm must be positive, got $p_norm."))
    stress_weight_exponent >= 0 || throw(
        ArgumentError(
            "stress_minimization: stress_weight_exponent must be nonnegative, got $stress_weight_exponent.",
        ),
    )
    threshold = if stress_area_threshold === nothing
        (stress_aggregation === :gauss_point ? 0.0 : 0.1)
    else
        stress_area_threshold
    end
    threshold >= 0 || throw(
        ArgumentError(
            "stress_minimization: stress_area_threshold must be nonnegative, got $threshold.",
        ),
    )
    rect_grid = _require_openlsto_grid(problem)
    nelx, nely = rect_grid.nels
    T = TopOptProblems.floattype(problem)
    solver = FEASolver(DirectSolver, problem; xmin=zero(T), penalty=LinearPenaltyFun{T}())
    sens = LevelSetSensitivityAnalysis(problem, solver)
    boundary_conditions = _problem_boundary_conditions(problem)

    lsm_mesh = OpenLSTO.LevelSetMesh(nelx, nely)
    inner_x = 2 / 5 * nelx
    inner_y = 2 / 5 * nely
    vertical_edge = [
        OpenLSTO.Coord(inner_x - 0.01, inner_y - 0.01),
        OpenLSTO.Coord(inner_x + 0.01, nely + 0.01),
    ]
    horizontal_edge = [
        OpenLSTO.Coord(inner_x - 0.01, inner_y - 0.01),
        OpenLSTO.Coord(nelx + 0.01, inner_y + 0.01),
    ]
    OpenLSTO.create_mesh_boundary!(lsm_mesh, vertical_edge)
    OpenLSTO.create_mesh_boundary!(lsm_mesh, horizontal_edge)

    level_set = if holes === nothing
        OpenLSTO.LevelSet(
            lsm_mesh,
            OpenLSTO._default_lbeam_holes(nelx, nely),
            move_limit,
            narrow_band_cells,
            false,
        )
    else
        OpenLSTO.LevelSet(lsm_mesh, holes, move_limit, narrow_band_cells, false)
    end
    kill_region = [
        OpenLSTO.Coord(inner_x + 0.01, inner_y + 0.01),
        OpenLSTO.Coord(nelx + 0.01, nely + 0.01),
    ]
    OpenLSTO.kill_nodes!(level_set, kill_region)
    OpenLSTO.create_level_set_boundary!(level_set, vertical_edge)
    OpenLSTO.create_level_set_boundary!(level_set, horizontal_edge)
    fix_points = [
        OpenLSTO.Coord(nelx - 3.01, 2 / 5 * nely - 2.01),
        OpenLSTO.Coord(nelx + 0.01, 2 / 5 * nely + 0.01),
    ]
    OpenLSTO.fix_nodes!(level_set, fix_points)
    OpenLSTO.reinitialise!(level_set)
    boundary = OpenLSTO.LevelSetBoundary(level_set)

    mesh_area =
        Float64(lsm_mesh.width) * Float64(lsm_mesh.height) -
        (Float64(lsm_mesh.width) - inner_x) * (Float64(lsm_mesh.height) - inner_y)

    n_reinit = 0
    n_iterations = 0
    stresses = Float64[]
    areas = Float64[]
    relative_difference = 1.0
    area_fractions_ls = Vector{Float64}(undef, lsm_mesh.nElements)
    optimise = OpenLSTO.LevelSetOptimizer(boundary.points, move_limit)
    optimise.length_x = Float64(lsm_mesh.width)
    optimise.length_y = Float64(lsm_mesh.height)
    optimise.mesh_area = mesh_area
    optimise.max_area = Float64(max_area)

    verbose && println("---------------------------------------------")
    verbose &&
        println(rpad("Iteration", 10), rpad("Objective", 14), rpad("Tvm_max", 12), "Area")
    verbose && println("---------------------------------------------")

    while n_iterations < max_iterations
        n_iterations += 1

        OpenLSTO.discretise!(boundary, 2)
        OpenLSTO.compute_area_fractions!(boundary)

        for e in 1:(lsm_mesh.nElements)
            a = lsm_mesh.elements[e].area
            area_fractions_ls[e] = a < 1e-6 ? 1e-6 : a
        end

        set_area_fractions!(sens, area_fractions_ls)
        _solve_forward!(sens)
        if stress_aggregation === :gauss_point
            compute_gauss_point_stress_sensitivities!(
                sens,
                p_norm;
                weight_exponent=stress_weight_exponent,
                area_threshold=threshold,
            )
        else
            compute_stress_sensitivities!(sens, p_norm)
        end

        if sensitivity_mapping === :gauss_least_squares
            for i in eachindex(boundary.points)
                bsens = compute_boundary_sensitivity(
                    sens,
                    boundary.points[i].coord;
                    radius=least_sq_radius,
                    indicator=1,
                    p_norm,
                )
                boundary.points[i].sensitivities[1] = -bsens
                boundary.points[i].sensitivities[2] = -1.0
            end
        else
            bsens, vsens = _local_perturbation_sensitivities_2d(
                level_set,
                boundary,
                sens.element_sensitivities,
                1e-6,
                perturbation;
                support=1.5,
            )
            for i in eachindex(boundary.points)
                boundary.points[i].sensitivities[1] = bsens[i]
                boundary.points[i].sensitivities[2] = vsens[i]
            end
        end

        optimise.boundary_area = boundary.area
        OpenLSTO.solve_lbeam_stress_with_newton_raphson!(optimise, reduced_move_limit)
        time_step = optimise.timeStep

        OpenLSTO.compute_velocities!(level_set, boundary.points)
        OpenLSTO.compute_gradients!(level_set)
        is_reinitialised = OpenLSTO.update!(level_set, time_step)

        if !is_reinitialised
            if n_reinit == 1
                OpenLSTO.reinitialise!(level_set)
                n_reinit = 0
            end
        else
            n_reinit = 0
        end
        n_reinit += 1

        area = boundary.area / mesh_area
        push!(stresses, sens.objective)
        push!(areas, area)

        if n_iterations > 5
            objective_value_k = sens.objective
            relative_difference = 0.0
            for i in 1:5
                objective_value_m = stresses[n_iterations - i]
                relative_difference = max(
                    relative_difference,
                    abs((objective_value_k - objective_value_m) / objective_value_k),
                )
            end
        end

        verbose && println(
            rpad(string(n_iterations), 10),
            rpad(string(round(sens.objective; digits=4)), 14),
            rpad(string(round(sens.von_mises_max; digits=4)), 12),
            round(area; digits=4),
        )

        if relative_difference <= max_diff && area <= 1.001 * max_area
            break
        end
    end

    return LevelSetResult(
        level_set, boundary, problem, solver, sens, boundary_conditions, stresses, areas
    )
end
