# Newton-Raphson solve for the boundary-point velocities (a port of
# `M2DO_LSM/src/optimise.cpp`). Given the boundary-point sensitivities of the
# objective (`sensitivities[1]`) and the volume constraint
# (`sensitivities[2] = -1`), it solves for the Lagrange multiplier λ_f so the
# volume constraint is met, then applies the boundary points' normal
# velocities `v = -min(λ_f s_f + λ_g s_g, d)`.

"""
    LevelSetOptimizer(boundary_points, move_limit)

Solves for the boundary-point velocities that advance the level set while
satisfying the volume constraint. Uses a Newton-Raphson iteration on the
Lagrange multiplier (a port of `M2DO_LSM/src/optimise.cpp`).
"""
mutable struct LevelSetOptimizer
    boundaryPoints::Vector{LevelSetBoundaryPoint}
    moveLimit::Float64
    boundary_area::Float64
    mesh_area::Float64
    max_area::Float64
    length_x::Float64
    length_y::Float64
    lambda_f::Float64
    lambda_g::Float64
    timeStep::Float64
    lengths::Vector{Float64}
    sens1::Vector{Float64}
    sens2::Vector{Float64}
    domain_distance::Vector{Float64}
    upper_bound::Vector{Float64}
    lower_bound::Vector{Float64}
end

function LevelSetOptimizer(boundaryPoints::Vector{LevelSetBoundaryPoint}, moveLimit::Real)
    return LevelSetOptimizer(
        boundaryPoints,
        Float64(moveLimit),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        Float64[],
        Float64[],
        Float64[],
        Float64[],
        Float64[],
        Float64[],
    )
end

function _resize_optimizer_workspace!(optimise::LevelSetOptimizer, n::Int)
    resize!(optimise.lengths, n)
    resize!(optimise.sens1, n)
    resize!(optimise.sens2, n)
    resize!(optimise.domain_distance, n)
    resize!(optimise.upper_bound, n)
    resize!(optimise.lower_bound, n)
    return optimise
end

function _max_abs_sensitivity(boundaryPoints::Vector{LevelSetBoundaryPoint})
    abssens = 0.0
    for bp in boundaryPoints
        a = abs(bp.sensitivities[1])
        if !isfinite(a)
            return a
        end
        if a > abssens
            abssens = a
        end
    end
    return abssens
end

function _newton_area_unbounded(
    lambda_cur::Float64,
    boundary_area::Float64,
    lambda_g::Float64,
    lengths::Vector{Float64},
    sens1::Vector{Float64},
    sens2::Vector{Float64},
    domain_distance::Vector{Float64},
    n::Int,
)
    area = boundary_area
    for i in 1:n
        area +=
            lengths[i] *
            min(domain_distance[i], lambda_g * sens2[i] + lambda_cur * sens1[i])
    end
    return area
end

function _newton_area_lbeam(
    lambda_cur::Float64,
    boundary_area::Float64,
    lambda_g::Float64,
    lengths::Vector{Float64},
    sens1::Vector{Float64},
    sens2::Vector{Float64},
    upper_bound::Vector{Float64},
    lower_bound::Vector{Float64},
    n::Int,
)
    area = boundary_area
    for i in 1:n
        z = min(upper_bound[i], lambda_g * sens2[i] + lambda_cur * sens1[i])
        z = max(lower_bound[i], z)
        area += lengths[i] * z
    end
    return area
end

function solve_with_newton_raphson!(optimise::LevelSetOptimizer)
    boundaryPoints = optimise.boundaryPoints
    bpointsize = length(boundaryPoints)
    bpointsize > 0 || throw(
        ArgumentError(
            "solve_with_newton_raphson!: boundaryPoints must contain at least one point"
        ),
    )
    optimise.timeStep = 1.0
    _resize_optimizer_workspace!(optimise, bpointsize)
    lengths = optimise.lengths
    sens1 = optimise.sens1
    sens2 = optimise.sens2
    domain_distance = optimise.domain_distance

    # Normalise the objective sensitivities.
    abssens = _max_abs_sensitivity(boundaryPoints)
    (isfinite(abssens) && abssens > 0.0) || throw(
        ArgumentError(
            "solve_with_newton_raphson!: objective sensitivities must have a finite, " *
            "nonzero maximum absolute value; got $abssens",
        ),
    )
    for i in 1:bpointsize
        bp = boundaryPoints[i]
        s = bp.sensitivities[1] / abssens
        bp.sensitivities[1] = s
        lengths[i] = bp.length
        sens1[i] = s
        sens2[i] = bp.sensitivities[2]
    end

    optimise.lambda_g = optimise.moveLimit

    fraction_area = 0.5
    target_area = optimise.boundary_area
    for i in 1:bpointsize
        target_area += lengths[i] * fraction_area * (-optimise.lambda_g)
    end
    target_area = max(optimise.max_area * optimise.mesh_area, target_area)

    # Signed distance from each boundary point to the domain boundary.
    for i in 1:bpointsize
        curpt = boundaryPoints[i].coord
        domdist = min(
            abs(curpt.x - 0.0),
            abs(curpt.x - optimise.length_x),
            abs(curpt.y - 0.0),
            abs(curpt.y - optimise.length_y),
        )
        if curpt.x - optimise.length_x >= 0.0 ||
            -(curpt.x - 0.0) >= 0.0 ||
            curpt.y - optimise.length_y >= 0.0 ||
            -(curpt.y - 0.0) >= 0.0
            domdist = -domdist
        end
        domain_distance[i] = domdist
    end

    lambda_0 = 0.0
    delta_lambda = 0.1
    converged = false
    new_area0 = _newton_area_unbounded(
        lambda_0,
        optimise.boundary_area,
        optimise.lambda_g,
        lengths,
        sens1,
        sens2,
        domain_distance,
        bpointsize,
    )
    for _ in 1:50
        if abs(new_area0 - target_area) < 1e-3
            converged = true
            break
        end
        new_area2 = _newton_area_unbounded(
            lambda_0 + delta_lambda,
            optimise.boundary_area,
            optimise.lambda_g,
            lengths,
            sens1,
            sens2,
            domain_distance,
            bpointsize,
        )
        new_area1 = _newton_area_unbounded(
            lambda_0 - delta_lambda,
            optimise.boundary_area,
            optimise.lambda_g,
            lengths,
            sens1,
            sens2,
            domain_distance,
            bpointsize,
        )
        slope = (new_area2 - new_area1) / 2 / delta_lambda
        (isfinite(slope) && abs(slope) > eps(Float64)) || throw(
            ArgumentError(
                "solve_with_newton_raphson!: zero or non-finite area slope ($slope); " *
                "the volume Lagrange multiplier cannot be updated",
            ),
        )
        lambda_0 -= (new_area0 - target_area) / slope
        isfinite(lambda_0) || throw(
            ArgumentError(
                "solve_with_newton_raphson!: volume Lagrange multiplier became non-finite",
            ),
        )
        new_area0 = _newton_area_unbounded(
            lambda_0,
            optimise.boundary_area,
            optimise.lambda_g,
            lengths,
            sens1,
            sens2,
            domain_distance,
            bpointsize,
        )
        if abs(new_area0 - target_area) < 1e-3
            converged = true
            break
        end
    end
    converged || throw(
        ErrorException(
            "solve_with_newton_raphson!: Newton-Raphson volume solve did not converge " *
            "within 50 iterations (area residual $(abs(new_area0 - target_area)))",
        ),
    )
    optimise.lambda_f = lambda_0

    for i in 1:bpointsize
        bp = boundaryPoints[i]
        bp.velocity =
            -min(
                optimise.lambda_f * sens1[i] + optimise.lambda_g * sens2[i],
                domain_distance[i],
            )
    end

    # CFL: scale the velocities when the largest magnitude exceeds the move limit.
    absvel = 0.0
    for bp in boundaryPoints
        a = abs(bp.velocity)
        if !isfinite(a)
            absvel = a
            break
        end
        if a > absvel
            absvel = a
        end
    end
    if absvel > optimise.moveLimit
        for bp in boundaryPoints
            bp.velocity *= optimise.moveLimit / absvel
        end
    end
    return optimise
end

# Optimum boundary-point velocities for the L-beam stress problem
# (OpenLSTO's `Solve_LbeamStress_With_NewtonRaphson`). Uses a reduced move
# limit for the bounds and the L-beam inner-corner distance to clamp the
# velocities.
function solve_lbeam_stress_with_newton_raphson!(
    optimise::LevelSetOptimizer, reduced_move_limit::Real
)
    boundaryPoints = optimise.boundaryPoints
    bpointsize = length(boundaryPoints)
    bpointsize > 0 || throw(
        ArgumentError(
            "solve_lbeam_stress_with_newton_raphson!: boundaryPoints must contain at least one point",
        ),
    )
    optimise.timeStep = 1.0
    _resize_optimizer_workspace!(optimise, bpointsize)
    lengths = optimise.lengths
    sens1 = optimise.sens1
    sens2 = optimise.sens2
    upper_bound = optimise.upper_bound
    lower_bound = optimise.lower_bound
    domain_distance = optimise.domain_distance

    abssens = _max_abs_sensitivity(boundaryPoints)
    (isfinite(abssens) && abssens > 0.0) || throw(
        ArgumentError(
            "solve_lbeam_stress_with_newton_raphson!: objective sensitivities must have a " *
            "finite, nonzero maximum absolute value; got $abssens",
        ),
    )
    for i in 1:bpointsize
        bp = boundaryPoints[i]
        s = bp.sensitivities[1] / abssens
        bp.sensitivities[1] = s
        lengths[i] = bp.length
        sens1[i] = s
        sens2[i] = bp.sensitivities[2]
    end

    optimise.lambda_g = Float64(reduced_move_limit)

    fraction_area = 0.25
    target_area = optimise.boundary_area
    for i in 1:bpointsize
        target_area += lengths[i] * fraction_area * (-optimise.lambda_g)
    end
    target_area = max(optimise.max_area * optimise.mesh_area, target_area)

    for i in 1:bpointsize
        bp = boundaryPoints[i]
        domdist = min(
            abs(bp.coord.x - 0.0),
            abs(bp.coord.x - optimise.length_x),
            abs(bp.coord.y - 0.0),
            abs(bp.coord.y - optimise.length_y),
        )
        domdist1 = min(
            bp.coord.x - 0.4 * optimise.length_x,
            -bp.coord.x + optimise.length_x,
            bp.coord.y - 0.4 * optimise.length_y,
            -bp.coord.y + optimise.length_y,
        )
        domdist = min(-domdist1, domdist)
        upper_bound[i] = min(domdist, Float64(reduced_move_limit))
        lower_bound[i] = -Float64(reduced_move_limit)
    end

    lambda_0 = 0.0
    delta_lambda = 0.1
    converged = false
    saturated = false
    new_area0 = _newton_area_lbeam(
        lambda_0,
        optimise.boundary_area,
        optimise.lambda_g,
        lengths,
        sens1,
        sens2,
        upper_bound,
        lower_bound,
        bpointsize,
    )
    for _ in 1:250
        old_small = abs(new_area0 - target_area) / optimise.mesh_area < 1e-3
        new_area2 = _newton_area_lbeam(
            lambda_0 + delta_lambda,
            optimise.boundary_area,
            optimise.lambda_g,
            lengths,
            sens1,
            sens2,
            upper_bound,
            lower_bound,
            bpointsize,
        )
        new_area1 = _newton_area_lbeam(
            lambda_0 - delta_lambda,
            optimise.boundary_area,
            optimise.lambda_g,
            lengths,
            sens1,
            sens2,
            upper_bound,
            lower_bound,
            bpointsize,
        )
        slope = (new_area2 - new_area1) / 2 / delta_lambda
        isfinite(slope) || throw(
            ArgumentError(
                "solve_lbeam_stress_with_newton_raphson!: non-finite area slope " *
                "($slope); the volume Lagrange multiplier cannot be updated",
            ),
        )
        if abs(slope) <= eps(Float64)
            # If every boundary velocity is clamped at its box bound across
            # the finite-difference stencil, the zero slope is the flat
            # saturated response of an unreachable target area (upstream
            # OpenLSTO lets lambda diverge and uses the saturated velocities).
            all_clamped = true
            lam_lo = lambda_0 - delta_lambda
            lam_hi = lambda_0 + delta_lambda
            for i in 1:bpointsize
                z_lo = optimise.lambda_g * sens2[i] + lam_lo * sens1[i]
                z_hi = optimise.lambda_g * sens2[i] + lam_hi * sens1[i]
                clamped_lo =
                    z_lo >= upper_bound[i] - 1.0e-9 || z_lo <= lower_bound[i] + 1.0e-9
                clamped_hi =
                    z_hi >= upper_bound[i] - 1.0e-9 || z_hi <= lower_bound[i] + 1.0e-9
                if !(clamped_lo && clamped_hi)
                    all_clamped = false
                    break
                end
            end
            all_clamped || throw(
                ArgumentError(
                    "solve_lbeam_stress_with_newton_raphson!: zero area slope ($slope) " *
                    "without saturated box bounds; the volume Lagrange multiplier " *
                    "cannot be updated",
                ),
            )
            saturated = true
            break
        end
        lambda_0 -= (new_area0 - target_area) / slope
        isfinite(lambda_0) || throw(
            ArgumentError(
                "solve_lbeam_stress_with_newton_raphson!: volume Lagrange multiplier became non-finite",
            ),
        )
        new_area0 = _newton_area_lbeam(
            lambda_0,
            optimise.boundary_area,
            optimise.lambda_g,
            lengths,
            sens1,
            sens2,
            upper_bound,
            lower_bound,
            bpointsize,
        )
        new_small = abs(new_area0 - target_area) / optimise.mesh_area < 1e-3
        if old_small && new_small
            converged = true
            break
        end
    end
    (converged || saturated) || throw(
        ErrorException(
            "solve_lbeam_stress_with_newton_raphson!: Newton-Raphson volume solve did not " *
            "converge within 250 iterations (relative area residual " *
            "$(abs(new_area0 - target_area) / optimise.mesh_area))",
        ),
    )
    optimise.lambda_f = lambda_0

    for i in 1:bpointsize
        bp = boundaryPoints[i]
        z = min(upper_bound[i], optimise.lambda_f * sens1[i] + optimise.lambda_g * sens2[i])
        z = max(lower_bound[i], z)
        bp.velocity = -z
    end

    absvel = 0.0
    for bp in boundaryPoints
        a = abs(bp.velocity)
        if !isfinite(a)
            absvel = a
            break
        end
        if a > absvel
            absvel = a
        end
    end
    if absvel > optimise.moveLimit
        for bp in boundaryPoints
            bp.velocity *= optimise.moveLimit / absvel
        end
    end
    return optimise
end
