# Boundary sensitivity mapping variants for the shared-FEA level-set drivers.
#
# The OpenLSTO path samples Gauss-point sensitivity fields at boundary points
# with weighted least squares. The ParaLeSTO path maps exact element-density
# sensitivities to boundary points through a local perturbation of the nodal
# signed-distance field (Kambampati et al. 2021; Jauregui 2026, Sec. 3.2.1).
# The public drivers select the mapping with `sensitivity_mapping`.

const _SENSITIVITY_MAPPINGS = (:gauss_least_squares, :local_perturbation)
const _STRESS_AGGREGATIONS = (:element_average, :gauss_point)

function _validate_sensitivity_mapping(mapping::Symbol)
    mapping in _SENSITIVITY_MAPPINGS || throw(
        ArgumentError(
            "sensitivity_mapping must be :gauss_least_squares or :local_perturbation; got $(repr(mapping)).",
        ),
    )
    return mapping
end

function _validate_stress_aggregation(aggregation::Symbol)
    aggregation in _STRESS_AGGREGATIONS || throw(
        ArgumentError(
            "stress_aggregation must be :element_average or :gauss_point; got $(repr(aggregation)).",
        ),
    )
    return aggregation
end

function _validate_perturbation(perturbation::Real)
    (isfinite(perturbation) && perturbation > 0) || throw(
        ArgumentError(
            "perturbation must be finite and positive for local perturbation sensitivities; got $perturbation.",
        ),
    )
    return Float64(perturbation)
end

function _local_perturbation_sensitivities_2d(
    level_set::OpenLSTO.LevelSet,
    boundary::OpenLSTO.LevelSetBoundary,
    element_sensitivities::AbstractVector{<:Real},
    area_floor::Real,
    perturbation::Real;
    support::Real=1.5,
)
    perturb = _validate_perturbation(perturbation)
    support > 0 || throw(ArgumentError("support must be positive; got $support."))
    mesh = level_set.mesh
    ncell = mesh.nElements
    length(element_sensitivities) == ncell || throw(
        DimensionMismatch(
            "local perturbation mapping expected $ncell element sensitivities, got $(length(element_sensitivities)).",
        ),
    )
    floor_value = Float64(area_floor)
    floor_value >= 0 ||
        throw(ArgumentError("area_floor must be nonnegative; got $area_floor."))

    nbpts = length(boundary.points)
    bsens = zeros(Float64, nbpts)
    vsens = zeros(Float64, nbpts)
    margin = Float64(support) + 2.0
    nelx, nely = mesh.width, mesh.height

    for (ip, point) in enumerate(boundary.points)
        px = point.coord.x
        py = point.coord.y
        ix0 = max(0, floor(Int, px - margin))
        ix1 = min(nelx - 1, ceil(Int, px + margin))
        iy0 = max(0, floor(Int, py - margin))
        iy1 = min(nely - 1, ceil(Int, py + margin))
        width = ix1 - ix0 + 1
        height = iy1 - iy0 + 1

        mini_mesh = OpenLSTO.LevelSetMesh(width, height)
        mini = OpenLSTO._empty_level_set(mini_mesh, 0.5, 6, false)
        for ly in 0:height, lx in 0:width
            gx = ix0 + lx
            gy = iy0 + ly
            gnode = OpenLSTO.xy_to_index(mesh, gx, gy)
            lnode = OpenLSTO.xy_to_index(mini_mesh, lx, ly)
            mini.signedDistance[lnode] = level_set.signedDistance[gnode]
            mini_mesh.nodes[lnode].isActive = mesh.nodes[gnode].isActive
            mini_mesh.nodes[lnode].isFixed = mesh.nodes[gnode].isFixed
        end

        for ly in 0:height, lx in 0:width
            gx = ix0 + lx
            gy = iy0 + ly
            gnode = OpenLSTO.xy_to_index(mesh, gx, gy)
            mesh.nodes[gnode].isFixed && continue
            distance = hypot(px - gx, py - gy)
            weight = max(0.0, Float64(support) - distance)
            weight == 0.0 && continue
            lnode = OpenLSTO.xy_to_index(mini_mesh, lx, ly)
            mini.signedDistance[lnode] -= perturb * weight
        end

        mini_boundary = OpenLSTO.LevelSetBoundary(mini)
        OpenLSTO.discretise!(mini_boundary, 2)
        OpenLSTO.compute_area_fractions!(mini_boundary)

        objective_sensitivity = 0.0
        volume_sensitivity = 0.0
        for ly in 0:(height - 1), lx in 0:(width - 1)
            gx = ix0 + lx
            gy = iy0 + ly
            gcell = gx + nelx * gy + 1
            lcell = lx + width * ly + 1
            after_fraction = max(mini_mesh.elements[lcell].area, floor_value)
            before_fraction = max(mesh.elements[gcell].area, floor_value)
            delta_fraction = after_fraction - before_fraction
            abs(delta_fraction) <= 1.0e-3 * perturb && continue
            q = delta_fraction / perturb
            objective_sensitivity += element_sensitivities[gcell] * q
            volume_sensitivity += q
        end
        bsens[ip] = objective_sensitivity
        vsens[ip] = clamp(volume_sensitivity, -1.5, -0.5)
    end
    return bsens, vsens
end

function _hex_volume_fraction_3d(phi::NTuple{8,Float64}, ng::Int, points, weights)
    all(>=(0.0), phi) && return 1.0
    all(<(0.0), phi) && return 0.0
    p1, p2, p3, p4, p5, p6, p7, p8 = phi
    fraction = 0.0
    for gi in 1:ng, gj in 1:ng, gk in 1:ng
        x = points[gi]
        y = points[gj]
        z = points[gk]
        value =
            p1 * (1 - x) * (1 - y) * (1 - z) +
            p2 * x * (1 - y) * (1 - z) +
            p3 * (1 - x) * y * (1 - z) +
            p4 * x * y * (1 - z) +
            p5 * (1 - x) * (1 - y) * z +
            p6 * x * (1 - y) * z +
            p7 * (1 - x) * y * z +
            p8 * x * y * z
        fraction +=
            weights[gi] * weights[gj] * weights[gk] * clamp((ng + 1.0) * value, 0.0, 1.0)
    end
    return fraction
end

function _local_perturbation_sensitivities_3d(
    lsm::OpenLSTO.LevelSet3D,
    element_sensitivities::AbstractVector{<:Real},
    area_floor::Real,
    perturbation::Real;
    support::Real=1.5,
    fraction_map=nothing,
)
    perturb = _validate_perturbation(perturbation)
    support > 0 || throw(ArgumentError("support must be positive; got $support."))
    ncell = lsm.num_cells
    length(element_sensitivities) == ncell || throw(
        DimensionMismatch(
            "local perturbation mapping expected $ncell element sensitivities, got $(length(element_sensitivities)).",
        ),
    )
    floor_value = Float64(area_floor)
    floor_value >= 0 ||
        throw(ArgumentError("area_floor must be nonnegative; got $area_floor."))
    ng = lsm.num_gauss_pts
    points = lsm.gauss_points_1d
    weights = lsm.gauss_weights_1d
    fixed_solid = Set(lsm.fixed_solid)
    margin = Float64(support) + 1.0
    nbpts = lsm.num_boundary_pts
    bsens = zeros(Float64, nbpts)
    vsens = zeros(Float64, nbpts)
    nelx, nely, nelz = lsm.nx, lsm.ny, lsm.nz

    for ip in 1:nbpts
        offset = 3 * (ip - 1)
        px = lsm.boundary_pts_one_vector[offset + 1]
        py = lsm.boundary_pts_one_vector[offset + 2]
        pz = lsm.boundary_pts_one_vector[offset + 3]
        ix0 = max(0, floor(Int, px - margin))
        ix1 = min(nelx - 1, ceil(Int, px + margin))
        iy0 = max(0, floor(Int, py - margin))
        iy1 = min(nely - 1, ceil(Int, py + margin))
        iz0 = max(0, floor(Int, pz - margin))
        iz1 = min(nelz - 1, ceil(Int, pz + margin))

        objective_sensitivity = 0.0
        volume_sensitivity = 0.0
        for k in iz0:iz1, j in iy0:iy1, i in ix0:ix1
            cell = i + nelx * j + nelx * nely * k + 1
            corners = (
                (i, j, k),
                (i + 1, j, k),
                (i, j + 1, k),
                (i + 1, j + 1, k),
                (i, j, k + 1),
                (i + 1, j, k + 1),
                (i, j + 1, k + 1),
                (i + 1, j + 1, k + 1),
            )
            node_indices = ntuple(8) do corner_index
                x, y, z = corners[corner_index]
                return OpenLSTO._idx3(lsm, x, y, z)
            end
            before_fraction = if fraction_map === nothing
                max(lsm.volumefraction_vector[cell], floor_value)
            else
                phi_before = ntuple(8) do corner_index
                    return lsm.phi[node_indices[corner_index]]
                end
                max(fraction_map(phi_before), floor_value)
            end
            phi_after = ntuple(8) do corner_index
                x, y, z = corners[corner_index]
                node = node_indices[corner_index]
                value = lsm.phi[node]
                node in fixed_solid && return value
                distance = sqrt((px - x)^2 + (py - y)^2 + (pz - z)^2)
                weight = max(0.0, Float64(support) - distance)
                return value - perturb * weight
            end
            after_fraction = if fraction_map === nothing
                max(_hex_volume_fraction_3d(phi_after, ng, points, weights), floor_value)
            else
                max(fraction_map(phi_after), floor_value)
            end
            delta_fraction = after_fraction - before_fraction
            abs(delta_fraction) <= 1.0e-3 * perturb && continue
            q = delta_fraction / perturb
            objective_sensitivity += element_sensitivities[cell] * q
            volume_sensitivity += q
        end
        bsens[ip] = objective_sensitivity
        vsens[ip] = clamp(volume_sensitivity, -1.5, -0.5)
    end
    return bsens, vsens
end
