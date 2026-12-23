# 3D level-set compliance minimization (a port of
# `projects/3d/comp_min.cpp`). Minimizes compliance subject to a volume
# constraint on a cantilever (left face fixed, downward line load on the
# bottom edge of the right face).

function _newton_volume_3d(
    lambda_cur::Float64,
    vol::Float64,
    cg::Vector{Float64},
    domain_distance::Vector{Float64},
    lambda_g::Float64,
    sg::Vector{Float64},
    sf::Vector{Float64},
    n::Int,
)
    v = vol
    for i in 1:n
        v -= cg[i] * min(domain_distance[i], lambda_g * sg[i] + lambda_cur * sf[i])
    end
    return v
end

# Optimum boundary-point velocities (a port of `PerformOptimization` in
# `M2DO_3D_LSM/lsm_opti_3d.cpp`, `algo == 0` Newton-Raphson branch).
function perform_optimization_3d(
    boundary_pts_one_vector::Vector{Float64},
    boundary_areas::Vector{Float64},
    bsens::Vector{Float64},
    vsens::Vector{Float64},
    max_vol::Real,
    move_limit::Real,
    nx::Real,
    ny::Real,
    nz::Real,
    volume_fractions::Vector{Float64};
    out::Union{Nothing,Vector{Float64}}=nothing,
)
    bpointsize = length(bsens)
    bpointsize > 0 || throw(
        ArgumentError(
            "perform_optimization_3d: no boundary-point sensitivities were provided"
        ),
    )
    length(boundary_pts_one_vector) == 3 * bpointsize || throw(
        DimensionMismatch(
            "perform_optimization_3d: boundary_pts_one_vector has length " *
            "$(length(boundary_pts_one_vector)); expected $(3 * bpointsize)",
        ),
    )
    length(boundary_areas) == bpointsize || throw(
        DimensionMismatch(
            "perform_optimization_3d: boundary_areas has length $(length(boundary_areas)); " *
            "expected $bpointsize",
        ),
    )
    length(vsens) == bpointsize || throw(
        DimensionMismatch(
            "perform_optimization_3d: vsens has length $(length(vsens)); expected $bpointsize",
        ),
    )
    vol = sum(volume_fractions)
    abssens = maximum(abs, bsens)
    (isfinite(abssens) && abssens > 0.0) || throw(
        ArgumentError(
            "perform_optimization_3d: objective sensitivities must have a finite, nonzero " *
            "maximum absolute value; got $abssens",
        ),
    )
    sf = -bsens ./ abssens
    sg = vsens
    cg = sg .* boundary_areas

    lambda_g = move_limit
    percent_vol = 0.5
    target_vol = vol + percent_vol * lambda_g * sum(cg)
    target_vol = max(max_vol * nx * ny * nz / 100.0, target_vol)
    (isfinite(target_vol) && target_vol > 0.0) || throw(
        ArgumentError(
            "perform_optimization_3d: target volume must be finite and positive; got $target_vol",
        ),
    )

    domain_distance = zeros(bpointsize)
    for i in 1:bpointsize
        x = boundary_pts_one_vector[3i - 2]
        y = boundary_pts_one_vector[3i - 1]
        z = boundary_pts_one_vector[3i]
        domdist = min(
            abs(x - 0.0), abs(x - nx), abs(y - 0.0), abs(y - ny), abs(z - 0.0), abs(z - nz)
        )
        if x - nx >= 0 ||
            -(x - 0) >= 0 ||
            y - ny >= 0 ||
            -(y - 0) >= 0 ||
            z - nz >= 0 ||
            -(z - 0) >= 0
            domdist = -domdist
        end
        domain_distance[i] = min(domdist, move_limit)
    end

    lambda_0 = 0.0
    delta_lambda = 0.01
    converged = false
    new_vol0 = _newton_volume_3d(
        lambda_0, vol, cg, domain_distance, lambda_g, sg, sf, bpointsize
    )
    for _ in 1:50
        if abs(new_vol0 - target_vol) / target_vol < 1.0e-3
            converged = true
            break
        end
        new_vol2 = _newton_volume_3d(
            lambda_0 + delta_lambda, vol, cg, domain_distance, lambda_g, sg, sf, bpointsize
        )
        new_vol1 = _newton_volume_3d(
            lambda_0 - delta_lambda, vol, cg, domain_distance, lambda_g, sg, sf, bpointsize
        )
        slope = (new_vol2 - new_vol1) / 2 / delta_lambda
        (isfinite(slope) && abs(slope) > eps(Float64)) || throw(
            ArgumentError(
                "perform_optimization_3d: zero or non-finite volume slope ($slope); " *
                "the volume Lagrange multiplier cannot be updated",
            ),
        )
        lambda_0 -= (new_vol0 - target_vol) / slope
        isfinite(lambda_0) || throw(
            ArgumentError(
                "perform_optimization_3d: volume Lagrange multiplier became non-finite"
            ),
        )
        new_vol0 = _newton_volume_3d(
            lambda_0, vol, cg, domain_distance, lambda_g, sg, sf, bpointsize
        )
        if abs(new_vol0 - target_vol) / target_vol < 1.0e-3
            converged = true
            break
        end
    end
    converged || throw(
        ErrorException(
            "perform_optimization_3d: Newton-Raphson volume solve did not converge " *
            "within 50 iterations (relative volume residual " *
            "$(abs(new_vol0 - target_vol) / target_vol))",
        ),
    )
    lambda_f = lambda_0

    if out === nothing
        opt_vel = zeros(bpointsize)
    else
        resize!(out, bpointsize)
        opt_vel = out
    end
    for i in 1:bpointsize
        opt_vel[i] = min(lambda_f * sf[i] + lambda_g * sg[i], domain_distance[i])
        opt_vel[i] = clamp(opt_vel[i], -move_limit, move_limit)
    end
    return opt_vel
end

"""
    compliance_minimization_3d(; nelx, nely, nelz, ...)

Run the OpenLSTO 3D level-set compliance-minimization loop on a cantilever
(left face fixed, downward line load on the bottom edge of the right face).
Returns a `NamedTuple` with the final `level_set` ([`LevelSet3D`](@ref)), the
[`HexStudy`](@ref), the boundary conditions, and the per-iteration
`compliances` and volume-fraction `areas`.

Like the upstream `projects/3d/comp_min.cpp`, only the load region is pinned
solid by default (`pin_support=:none`). To also keep material on the left-face
supports — which the optimizer can otherwise erode onto void — pass
`pin_support=:soft` (a large support sensitivity, analogous to the load pin)
or `pin_support=:hard` (clamp the signed distance on the support face so the
contour cannot recede past it).
"""
function compliance_minimization_3d(;
    nelx::Integer=40,
    nely::Integer=20,
    nelz::Integer=20,
    E::Real=1.0,
    nu::Real=0.3,
    rho::Real=1.0,
    holes::Vector{Vector{Float64}}=Vector{Float64}[],
    max_iterations::Integer=50,
    max_vol::Real=30.0,
    move_limit::Real=0.25,
    pin_support::Symbol=:none,
    verbose::Bool=true,
)
    nelx = Int(nelx)
    nely = Int(nely)
    nelz = Int(nelz)
    pin_support in (:none, :soft, :hard) || throw(
        ArgumentError(
            "compliance_minimization_3d: pin_support must be :none, :soft, or :hard; " *
            "got $(repr(pin_support))",
        ),
    )

    material = HexMaterial(E, nu, rho)
    fixed_dofs = Int[]
    for y in 0:nely
        for z in 0:nelz
            node = _hex_node(nelx, nely, 0, y, z)
            push!(fixed_dofs, 3node - 2, 3node - 1, 3node)
        end
    end
    study = HexStudy(nelx, nely, nelz, material, fixed_dofs)

    load_dofs = Int[]
    load_values = Float64[]
    load_nodes = Tuple{Int,Vector{Float64}}[]
    for y in 0:nely
        node = _hex_node(nelx, nely, nelx, y, 0)
        append!(load_dofs, [3node - 2, 3node - 1, 3node])
        append!(load_values, [0.0, 0.0, -1.0])
        push!(load_nodes, (node, [0.0, 0.0, -1.0]))
    end
    assemble_hex_f!(study, load_dofs, load_values)
    boundary_conditions = LevelSetBoundaryConditions(
        load_nodes, _supports_from_fixed_dofs(fixed_dofs, 3)
    )

    lsm = LevelSet3D(nelx, nely, nelz; holes)
    lsm.boundary_conditions = boundary_conditions
    if pin_support == :hard
        fix_solid_face!(lsm, :x, 0)
    end

    compliances = Float64[]
    areas = Float64[]
    bsens = Float64[]
    vsens = Float64[]

    for iteration in 1:max_iterations
        marching_cubes_wrapper!(lsm)
        setup_narrow_band!(lsm)
        calculate_volume_fractions!(lsm)

        for e in eachindex(study.area_fractions)
            v = lsm.volumefraction_vector[e]
            study.area_fractions[e] = v < 1e-3 ? 1e-3 : v
        end
        assemble_hex_K!(study)
        solve_hex!(study)
        compliance = compute_hex_compliance_sensitivities!(study)
        push!(compliances, compliance)
        push!(areas, sum(lsm.volumefraction_vector) / (nelx * nely * nelz))

        npts = lsm.num_boundary_pts
        resize!(bsens, npts)
        resize!(vsens, npts)
        for i in 1:npts
            x = lsm.boundary_pts_one_vector[3i - 2]
            y = lsm.boundary_pts_one_vector[3i - 1]
            z = lsm.boundary_pts_one_vector[3i]
            s = hex_boundary_sensitivity(study, x, y, z)
            bs = -s
            # Pin the load (bottom edge of the right face) so the boundary
            # does not erode material from it.
            if x >= nelx - 2 && z <= 2
                bs = 1.0e5
            elseif pin_support == :soft && x <= 2
                bs = 1.0e5
            end
            bsens[i] = bs
            vsens[i] = -1.0
        end

        perform_optimization_3d(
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

        extrapolate_velocities!(lsm)
        reinitialise!(lsm)
        setup_narrow_band!(lsm)

        fast_marching_method!(lsm, lsm.indices_considered_inside)
        lsm.phi_temp .= -lsm.phi_temp
        fast_marching_method!(lsm, lsm.indices_considered_outside)
        lsm.phi_temp .= -lsm.phi_temp

        advect!(lsm)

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
        study=study,
        boundary_conditions=boundary_conditions,
        compliances=compliances,
        areas=areas,
    )
end
