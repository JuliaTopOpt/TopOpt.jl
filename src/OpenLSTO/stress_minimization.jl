# Stress minimization on an L-beam with the level-set method (a port of
# `projects/stress_min/lbeam.cpp`). Minimizes the p-norm of the von Mises
# stress subject to a volume constraint, using the adjoint-based stress
# sensitivity and the L-beam-specific velocity bounds.

# Five-hole L-beam seeding scaled from the 100x100 upstream default: holes lie
# at 20%, 50%, and 80% of the domain dimensions with radius 10% of the shorter
# side (radius 10 on the reference 100x100 mesh).
function _default_lbeam_holes(nelx::Int, nely::Int)
    r = min(nelx, nely) / 10.0
    return LevelSetHole[
        LevelSetHole(0.2 * nelx, 0.2 * nely, r),
        LevelSetHole(0.2 * nelx, 0.5 * nely, r),
        LevelSetHole(0.2 * nelx, 0.8 * nely, r),
        LevelSetHole(0.5 * nelx, 0.2 * nely, r),
        LevelSetHole(0.8 * nelx, 0.2 * nely, r),
    ]
end

"""
    stress_minimization(; nelx, nely, ...)

Run the OpenLSTO level-set stress-minimization loop on the L-beam problem
(top edge fixed, downward point load on the right edge at 2/5 height). The
objective is the p-norm of the von Mises stress; the sensitivities use the
adjoint method ([`compute_stress_sensitivities!`](@ref)). Returns a
[`LevelSetResult`](@ref) whose `objectives` field holds the per-iteration
p-norm stress.

Keyword arguments:
  - `nelx`, `nely`: number of finite elements (and level-set cells) in x and y.
  - `E`, `nu`, `rho`: material properties.
  - `holes`: initial circular holes; defaults to the five-hole L-beam seeding.
  - `move_limit`, `narrow_band_cells`: level-set parameters.
  - `max_iterations`, `max_area`, `max_diff`, `p_norm`, `reduced_move_limit`:
    stopping and optimization parameters.
"""
function stress_minimization(;
    nelx::Integer=100,
    nely::Integer=100,
    E::Real=1.0,
    nu::Real=0.3,
    rho::Real=1.0,
    holes::Union{Nothing,Vector{LevelSetHole}}=nothing,
    move_limit::Real=0.5,
    narrow_band_cells::Integer=6,
    max_iterations::Integer=500,
    max_area::Real=0.4,
    max_diff::Real=5e-4,
    p_norm::Real=6.0,
    least_sq_radius::Real=2.0,
    reduced_move_limit::Real=0.15,
    verbose::Bool=true,
)
    nelx = Int(nelx)
    nely = Int(nely)
    (nelx > 0 && nely > 0) || throw(
        ArgumentError(
            "stress_minimization: nelx and nely must be positive; got $nelx x $nely"
        ),
    )

    # Finite element setup: top edge fixed, point load on the right edge.
    fea_mesh = FEMesh(nelx, nely)
    material = SolidMaterial(E, nu, rho)
    w = nelx + 1
    fixed_dofs = Int[]
    for x in 0:nelx
        node = nely * w + x + 1
        push!(fixed_dofs, 2node - 1, 2node)
    end
    study = StationaryStudy(fea_mesh, material, fixed_dofs)
    sens = SensitivityAnalysis(study)

    load_y = round(Int, nely * 2 / 5)
    # The tip load is split over the two right-edge nodes nearest
    # (nelx, 2/5 nely), mirroring `lbeam.cpp`'s `GetNodesByCoordinates` box of
    # tolerance (1.1, 0.1): nodes (nelx - 1, load_y) and (nelx, load_y) each
    # carry -3.0 / 2 = -1.5.
    load_nodes = [load_y * w + nelx, load_y * w + nelx + 1]
    load_dofs = Int[]
    for node in load_nodes
        push!(load_dofs, 2node - 1, 2node)
    end
    load_values = [0.0, -1.5, 0.0, -1.5]
    assemble_f!(study, load_dofs, load_values)
    boundary_conditions = LevelSetBoundaryConditions(
        [(node, [0.0, -1.5]) for node in load_nodes],
        _supports_from_fixed_dofs(fixed_dofs, 2),
    )

    # Level-set setup: L-beam domain with an inner corner at 2/5 width and
    # 2/5 height.
    lsm_mesh = LevelSetMesh(nelx, nely)
    inner_x = 2 / 5 * nelx
    inner_y = 2 / 5 * nely
    vertical_edge = [
        Coord(inner_x - 0.01, inner_y - 0.01), Coord(inner_x + 0.01, nely + 0.01)
    ]
    horizontal_edge = [
        Coord(inner_x - 0.01, inner_y - 0.01), Coord(nelx + 0.01, inner_y + 0.01)
    ]
    create_mesh_boundary!(lsm_mesh, vertical_edge)
    create_mesh_boundary!(lsm_mesh, horizontal_edge)

    level_set = if holes === nothing
        LevelSet(
            lsm_mesh,
            _default_lbeam_holes(nelx, nely),
            move_limit,
            narrow_band_cells,
            false,
        )
    else
        LevelSet(lsm_mesh, holes, move_limit, narrow_band_cells, false)
    end
    kill_region = [Coord(inner_x + 0.01, inner_y + 0.01), Coord(nelx + 0.01, nely + 0.01)]
    kill_nodes!(level_set, kill_region)
    create_level_set_boundary!(level_set, vertical_edge)
    create_level_set_boundary!(level_set, horizontal_edge)
    fix_points = [
        Coord(nelx - 3.01, 2 / 5 * nely - 2.01), Coord(nelx + 0.01, 2 / 5 * nely + 0.01)
    ]
    fix_nodes!(level_set, fix_points)
    reinitialise!(level_set)
    boundary = LevelSetBoundary(level_set)

    mesh_area =
        Float64(lsm_mesh.width) * Float64(lsm_mesh.height) -
        (Float64(lsm_mesh.width) - inner_x) * (Float64(lsm_mesh.height) - inner_y)

    n_reinit = 0
    n_iterations = 0
    stresses = Float64[]
    areas = Float64[]
    relative_difference = 1.0
    area_fractions = Vector{Float64}(undef, lsm_mesh.nElements)
    optimise = LevelSetOptimizer(boundary.points, move_limit)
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

        discretise!(boundary, 2)
        compute_area_fractions!(boundary)

        for e in 1:(lsm_mesh.nElements)
            a = lsm_mesh.elements[e].area
            area_fractions[e] = a < 1e-6 ? 1e-6 : a
        end

        set_area_fractions!(study, area_fractions)
        assemble_K_with_area_fractions!(study)
        solve!(study)
        compute_stress_sensitivities!(sens, p_norm)

        for i in eachindex(boundary.points)
            bsens = compute_boundary_sensitivity(
                sens, boundary.points[i].coord; radius=least_sq_radius, indicator=1, p_norm
            )
            boundary.points[i].sensitivities[1] = -bsens
            boundary.points[i].sensitivities[2] = -1.0
        end

        optimise.boundary_area = boundary.area
        solve_lbeam_stress_with_newton_raphson!(optimise, reduced_move_limit)
        time_step = optimise.timeStep

        compute_velocities!(level_set, boundary.points)
        compute_gradients!(level_set)
        is_reinitialised = update!(level_set, time_step)

        if !is_reinitialised
            if n_reinit == 1
                reinitialise!(level_set)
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
        level_set, boundary, study, sens, boundary_conditions, stresses, areas
    )
end
