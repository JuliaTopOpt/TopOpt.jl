# 3D level-set method (a port of `M2DO_3D_LSM/lsm_3d.cpp`). A signed-distance
# field on a structured grid is discretized with marching cubes and advanced
# by boundary velocities, with the narrow band reinitialized by an Eikonal
# (fast marching) solve.

"""
    LevelSet3D(nx, ny, nz)

A signed-distance level set on a 3D structured grid of `nx x ny x nz` cells.
Positive values are inside the structure. The zero surface is discretized
with marching cubes and advected by boundary velocities.
"""
mutable struct LevelSet3D
    nx::Int
    ny::Int
    nz::Int
    num_grid_pts::Int
    num_cells::Int
    narrow_band_cells::Int
    num_gauss_pts::Int
    phi::Vector{Float64}
    phi_temp::Vector{Float64}
    phi_status::Vector{Int}
    grid_vel::Vector{Float64}
    grid_gradient::Vector{Float64}
    opt_vel::Vector{Float64}
    volumefraction_vector::Vector{Float64}
    boundary_pts::Vector{Vector{Float64}}
    boundary_pts_one_vector::Vector{Float64}
    boundary_areas::Vector{Float64}
    indices_considered_inside::Vector{Int}
    indices_considered_outside::Vector{Int}
    holes::Vector{Vector{Float64}}
    boundary_conditions::Union{Nothing,LevelSetBoundaryConditions}
    fixed_solid::Vector{Int}
    num_boundary_pts::Int
    num_triangles::Int
    triangles::Vector{NTuple{3,NTuple{3,Float64}}}
    mc_int_verts::Vector{NTuple{3,Float64}}
    phi_status_touched::Vector{Int}
    old_phi::Vector{Float64}
    fm_frozen::Vector{Bool}
    fm_mag::Vector{Float64}
    fm_signs::Vector{Float64}
    fm_trial::Vector{Bool}
    fm_seen::Vector{Bool}
    fm_heap_ptr::Vector{Int}
    fm_heap::Heap
    extrap_weight::Vector{Float64}
    extrap_weightedvel::Vector{Float64}
    gauss_points_1d::Vector{Float64}
    gauss_weights_1d::Vector{Float64}
end

function LevelSet3D(
    nx::Integer,
    ny::Integer,
    nz::Integer;
    holes::Vector{Vector{Float64}}=Vector{Float64}[],
    narrow_band_cells::Integer=3,
    num_gauss_pts::Integer=2,
)
    nx = Int(nx)
    ny = Int(ny)
    nz = Int(nz)
    num_grid_pts = (nx + 1) * (ny + 1) * (nz + 1)
    num_cells = nx * ny * nz
    ng = Int(num_gauss_pts)
    gauss_points_1d = [1.0 * (i + 1) / (1.0 + ng) for i in 0:(ng - 1)]
    gauss_weights_1d = fill(1.0 / ng, ng)
    lsm = LevelSet3D(
        nx,
        ny,
        nz,
        num_grid_pts,
        num_cells,
        Int(narrow_band_cells),
        ng,
        zeros(num_grid_pts),
        zeros(num_grid_pts),
        fill(-1, num_grid_pts),
        zeros(num_grid_pts),
        ones(num_grid_pts),
        Float64[],
        Float64[],
        Vector{Vector{Float64}}(),
        Float64[],
        Float64[],
        Int[],
        Int[],
        holes,
        nothing,
        Int[],
        0,
        0,
        NTuple{3,NTuple{3,Float64}}[],
        Vector{NTuple{3,Float64}}(undef, 12),
        Int[],
        zeros(num_grid_pts),
        fill(false, num_grid_pts),
        zeros(num_grid_pts),
        zeros(num_grid_pts),
        fill(false, num_grid_pts),
        fill(false, num_grid_pts),
        zeros(Int, num_grid_pts),
        Heap(num_grid_pts),
        zeros(num_grid_pts),
        zeros(num_grid_pts),
        gauss_points_1d,
        gauss_weights_1d,
    )
    make_box!(lsm)
    return lsm
end

function _refresh_phi_status!(lsm::LevelSet3D)
    for idx in lsm.phi_status_touched
        lsm.phi_status[idx] = -1
    end
    empty!(lsm.phi_status_touched)
    touched = lsm.phi_status_touched
    nb = lsm.narrow_band_cells
    for idx in eachindex(lsm.phi)
        if abs(lsm.phi[idx]) <= nb
            lsm.phi_status[idx] = 1
            push!(touched, idx)
        end
    end
    return nothing
end

# Initialize the signed distance to a box (minimum distance to the domain
# boundary, minus any seeded holes).
function make_box!(lsm::LevelSet3D)
    for x in 0:(lsm.nx)
        for y in 0:(lsm.ny)
            for z in 0:(lsm.nz)
                i = _idx3(lsm, x, y, z)
                val = min(x, lsm.nx - x, y, lsm.ny - y, z, lsm.nz - z)
                for hole in lsm.holes
                    dx = hole[1] - x
                    dy = hole[2] - y
                    dz = hole[3] - z
                    dist = sqrt(dx * dx + dy * dy + dz * dz) - hole[4]
                    val = min(val, dist)
                end
                lsm.phi[i] = val
            end
        end
    end
    copyto!(lsm.phi_temp, lsm.phi)
    _refresh_phi_status!(lsm)
    empty!(lsm.indices_considered_inside)
    empty!(lsm.indices_considered_outside)
    return lsm
end

# Grid-point index (1-based) of (x, y, z), z-fastest (then y, then x).
function _idx3(lsm::LevelSet3D, x::Int, y::Int, z::Int)
    return z + y * (lsm.nz + 1) + x * (lsm.nz + 1) * (lsm.ny + 1) + 1
end

# 0-based grid coordinate (x, y, z) of a 1-based grid-point index.
function _grid_pt(lsm::LevelSet3D, index::Int)
    i0 = index - 1
    x = i0 ÷ ((lsm.nz + 1) * (lsm.ny + 1))
    y = (i0 ÷ (lsm.nz + 1)) % (lsm.ny + 1)
    z = i0 % (lsm.nz + 1)
    return (x, y, z)
end

# Discretize the zero surface with marching cubes, then store the triangle
# centroids (as boundary points) and areas (Heron's formula).
function marching_cubes_wrapper!(lsm::LevelSet3D)
    _marching_cubes_3d!(lsm.triangles, lsm.mc_int_verts, lsm.nx, lsm.ny, lsm.nz, lsm.phi)
    lsm.num_triangles = length(lsm.triangles)
    n = lsm.num_triangles
    old_len = length(lsm.boundary_pts)
    resize!(lsm.boundary_pts_one_vector, 3 * n)
    resize!(lsm.boundary_areas, n)
    for idx in 1:n
        tri = lsm.triangles[idx]
        p1, p2, p3 = tri
        cx = (p1[1] + p2[1] + p3[1]) / 3.0
        cy = (p1[2] + p2[2] + p3[2]) / 3.0
        cz = (p1[3] + p2[3] + p3[3]) / 3.0
        if idx <= old_len
            bp = lsm.boundary_pts[idx]
            bp[1] = cx
            bp[2] = cy
            bp[3] = cz
        else
            push!(lsm.boundary_pts, [cx, cy, cz])
        end
        pos = 3 * (idx - 1)
        lsm.boundary_pts_one_vector[pos + 1] = cx
        lsm.boundary_pts_one_vector[pos + 2] = cy
        lsm.boundary_pts_one_vector[pos + 3] = cz
        a = sqrt((p1[1] - p2[1])^2 + (p1[2] - p2[2])^2 + (p1[3] - p2[3])^2)
        b = sqrt((p1[1] - p3[1])^2 + (p1[2] - p3[2])^2 + (p1[3] - p3[3])^2)
        c = sqrt((p3[1] - p2[1])^2 + (p3[2] - p2[2])^2 + (p3[3] - p2[3])^2)
        s = 0.5 * (a + b + c)
        lsm.boundary_areas[idx] = sqrt(max(s * (s - a) * (s - b) * (s - c), 0.0))
    end
    resize!(lsm.boundary_pts, n)
    lsm.num_boundary_pts = n
    return lsm
end

# Element volume fractions (xyz axis system, x-fastest), computed with Gauss
# points over the signed-distance field.
function calculate_volume_fractions!(lsm::LevelSet3D)
    resize!(lsm.volumefraction_vector, lsm.num_cells)
    ng = lsm.num_gauss_pts
    if length(lsm.gauss_points_1d) != ng
        resize!(lsm.gauss_points_1d, ng)
        resize!(lsm.gauss_weights_1d, ng)
        for i in 1:ng
            lsm.gauss_points_1d[i] = 1.0 * i / (1.0 + ng)
            lsm.gauss_weights_1d[i] = 1.0 / ng
        end
    end
    weights = lsm.gauss_weights_1d
    gauss_points = lsm.gauss_points_1d
    sx = (lsm.nz + 1) * (lsm.ny + 1)
    sy = lsm.nz + 1
    phi = lsm.phi
    for k in 0:(lsm.nz - 1)
        for j in 0:(lsm.ny - 1)
            for i in 0:(lsm.nx - 1)
                counter_cell = i + lsm.nx * j + lsm.nx * lsm.ny * k + 1
                idx1 = _idx3(lsm, i, j, k)
                idx2 = idx1 + sx
                idx3 = idx1 + sy
                idx4 = idx1 + sx + sy
                idx5 = idx1 + 1
                idx6 = idx1 + sx + 1
                idx7 = idx1 + sy + 1
                idx8 = idx1 + sx + sy + 1
                p1 = phi[idx1]
                p2 = phi[idx2]
                p3 = phi[idx3]
                p4 = phi[idx4]
                p5 = phi[idx5]
                p6 = phi[idx6]
                p7 = phi[idx7]
                p8 = phi[idx8]
                if p1 >= 0 &&
                    p2 >= 0 &&
                    p3 >= 0 &&
                    p4 >= 0 &&
                    p5 >= 0 &&
                    p6 >= 0 &&
                    p7 >= 0 &&
                    p8 >= 0
                    lsm.volumefraction_vector[counter_cell] = 1.0
                elseif p1 < 0 &&
                    p2 < 0 &&
                    p3 < 0 &&
                    p4 < 0 &&
                    p5 < 0 &&
                    p6 < 0 &&
                    p7 < 0 &&
                    p8 < 0
                    lsm.volumefraction_vector[counter_cell] = 0.0
                else
                    vf = 0.0
                    for gi in 1:ng, gj in 1:ng, gk in 1:ng
                        xl = gauss_points[gi]
                        yl = gauss_points[gj]
                        zl = gauss_points[gk]
                        up =
                            p1 * (1 - xl) * (1 - yl) * (1 - zl) +
                            p2 * xl * (1 - yl) * (1 - zl) +
                            p3 * (1 - xl) * yl * (1 - zl) +
                            p4 * xl * yl * (1 - zl) +
                            p5 * (1 - xl) * (1 - yl) * zl +
                            p6 * xl * (1 - yl) * zl +
                            p7 * (1 - xl) * yl * zl +
                            p8 * xl * yl * zl
                        u = clamp((1.0 * ng + 1.0) * up, 0.0, 1.0)
                        vf += weights[gi] * weights[gj] * weights[gk] * u
                    end
                    lsm.volumefraction_vector[counter_cell] = vf
                end
            end
        end
    end
    return lsm
end

# Mark grid points in the narrow band and collect the "considered" points
# (inside and outside) for the fast marching reinitialization.
function setup_narrow_band!(lsm::LevelSet3D)
    for idx in lsm.phi_status_touched
        lsm.phi_status[idx] = -1
    end
    empty!(lsm.phi_status_touched)
    touched = lsm.phi_status_touched
    copyto!(lsm.phi_temp, lsm.phi)
    nb = lsm.narrow_band_cells
    sx = (lsm.nz + 1) * (lsm.ny + 1)
    sy = lsm.nz + 1

    for i1 in 1:(lsm.num_boundary_pts)
        cp = lsm.boundary_pts[i1]
        bx = floor(Int, cp[1] + 0.5)
        by = floor(Int, cp[2] + 0.5)
        bz = floor(Int, cp[3] + 0.5)
        cx = cp[1]
        cy = cp[2]
        cz = cp[3]
        # The < 1.0001 Chebyshev condition can only select offsets 0, 1, 2
        # relative to the nearest grid point; clip by nb for narrow bands.
        imin = max(1 - nb, 0)
        imax = min(1 + nb, 2)
        for i in imin:imax, j in imin:imax, k in imin:imax
            x_index = bx + i
            y_index = by + j
            z_index = bz + k
            if x_index > 0 &&
                y_index > 0 &&
                z_index > 0 &&
                x_index < lsm.nx + 2 &&
                y_index < lsm.ny + 2 &&
                z_index < lsm.nz + 2
                if max(
                    abs(x_index - 1 - cx), abs(y_index - 1 - cy), abs(z_index - 1 - cz)
                ) < 1.0001
                    gi = (z_index - 1) + (y_index - 1) * sy + (x_index - 1) * sx + 1
                    if lsm.phi_status[gi] != 1
                        lsm.phi_status[gi] = 1
                        push!(touched, gi)
                    end
                end
            end
        end
    end

    empty!(lsm.indices_considered_inside)
    empty!(lsm.indices_considered_outside)
    for i1 in 1:(lsm.num_boundary_pts)
        cp = lsm.boundary_pts[i1]
        bx = floor(Int, cp[1] + 0.5)
        by = floor(Int, cp[2] + 0.5)
        bz = floor(Int, cp[3] + 0.5)
        cx = cp[1]
        cy = cp[2]
        cz = cp[3]
        for i in (1 - nb):(1 + nb), j in (1 - nb):(1 + nb), k in (1 - nb):(1 + nb)
            x_index = bx + i
            y_index = by + j
            z_index = bz + k
            if max(abs(x_index - 1 - cx), abs(y_index - 1 - cy), abs(z_index - 1 - cz)) <=
                nb
                if x_index > 0 &&
                    y_index > 0 &&
                    z_index > 0 &&
                    x_index < lsm.nx + 2 &&
                    y_index < lsm.ny + 2 &&
                    z_index < lsm.nz + 2
                    gi = (z_index - 1) + (y_index - 1) * sy + (x_index - 1) * sx + 1
                    if lsm.phi_status[gi] < 1
                        lsm.phi_status[gi] = 2
                        push!(touched, gi)
                        if lsm.phi[gi] >= 0
                            push!(lsm.indices_considered_inside, gi)
                        else
                            push!(lsm.indices_considered_outside, gi)
                        end
                    end
                end
            end
        end
    end
    return lsm
end

# Extrapolate boundary-point velocities to the grid by inverse-square
# distance weighting.
function extrapolate_velocities!(lsm::LevelSet3D)
    weight = lsm.extrap_weight
    weightedvel = lsm.extrap_weightedvel
    fill!(weight, 0.0)
    fill!(weightedvel, 0.0)
    fill!(lsm.grid_vel, 0.0)
    vel_band_width = 2
    sx = (lsm.nz + 1) * (lsm.ny + 1)
    sy = lsm.nz + 1
    for i1 in 1:(lsm.num_boundary_pts)
        cp = lsm.boundary_pts[i1]
        bx = floor(Int, cp[1] + 0.5)
        by = floor(Int, cp[2] + 0.5)
        bz = floor(Int, cp[3] + 0.5)
        cx = cp[1]
        cy = cp[2]
        cz = cp[3]
        for i in (1 - vel_band_width):(1 + vel_band_width),
            j in (1 - vel_band_width):(1 + vel_band_width),
            k in (1 - vel_band_width):(1 + vel_band_width)

            x_index = bx + i
            y_index = by + j
            z_index = bz + k
            if x_index > 0 &&
                y_index > 0 &&
                z_index > 0 &&
                x_index < lsm.nx + 2 &&
                y_index < lsm.ny + 2 &&
                z_index < lsm.nz + 2
                dx = x_index - 1 - cx
                dy = y_index - 1 - cy
                dz = z_index - 1 - cz
                dist = sqrt(dx * dx + dy * dy + dz * dz)
                weight_temp = 1.0 / max(dist, 1.0e-6)
                weight_temp *= weight_temp
                idx = (z_index - 1) + (y_index - 1) * sy + (x_index - 1) * sx + 1
                weightedvel[idx] += weight_temp * lsm.opt_vel[i1]
                weight[idx] += weight_temp
            end
        end
    end
    for i in 1:(lsm.num_grid_pts)
        if weight[i] > 0
            lsm.grid_vel[i] = weightedvel[i] / weight[i]
        end
    end
    return lsm
end

# Six face neighbors of grid point (x, y, z), with 0 marking out-of-domain
# directions. Order: -x, +x, -y, +y, -z, +z.
function _grid_neighbors_3d(lsm::LevelSet3D, x::Int, y::Int, z::Int)
    return (
        x > 0 ? _idx3(lsm, x - 1, y, z) : 0,
        x < lsm.nx ? _idx3(lsm, x + 1, y, z) : 0,
        y > 0 ? _idx3(lsm, x, y - 1, z) : 0,
        y < lsm.ny ? _idx3(lsm, x, y + 1, z) : 0,
        z > 0 ? _idx3(lsm, x, y, z - 1) : 0,
        z < lsm.nz ? _idx3(lsm, x, y, z + 1) : 0,
    )
end

# Solve the monotone upwind Eikonal equation for the arrival time T given the
# smallest known arrival time along each grid axis (Inf when an axis has no
# known neighbor): sum_i max(T - a_i, 0)^2 = 1.
function _solve_eikonal_axes(a::Float64, b::Float64, c::Float64)
    # Sort the three axis values (Inf marks an absent axis).
    if a > b
        a, b = b, a
    end
    if b > c
        b, c = c, b
    end
    if a > b
        a, b = b, a
    end
    isfinite(a) || return Inf
    vals = (a, b, c)
    for k in 1:3
        vk = vals[k]
        isfinite(vk) || break
        s1 = 0.0
        s2 = 0.0
        for i in 1:k
            v = vals[i]
            s1 += v
            s2 += v * v
        end
        disc = s1 * s1 - k * (s2 - 1.0)
        disc < 0 && continue
        t = (s1 + sqrt(disc)) / k
        next_val = k < 3 ? vals[k + 1] : Inf
        if t >= vk - 1.0e-12 && t <= next_val + 1.0e-12
            return t
        end
    end
    return a + 1.0
end

# Monotone upwind update of a target node's distance magnitude from frozen
# nodes. Only frozen neighbors with the same sign (or zero) contribute, so
# the two sides of the interface never leak into one another.
function _eikonal_update_3d(
    lsm::LevelSet3D,
    idx::Int,
    frozen::AbstractVector{Bool},
    mag::Vector{Float64},
    signs::Vector{Float64},
)
    target_sign = signs[idx]
    x, y, z = _grid_pt(lsm, idx)
    nbs = _grid_neighbors_3d(lsm, x, y, z)
    axis_mins = (Inf, Inf, Inf)
    for axis in 1:3
        n1 = nbs[2 * axis - 1]
        n2 = nbs[2 * axis]
        best = Inf
        for nb in (n1, n2)
            nb == 0 && continue
            frozen[nb] || continue
            sn = signs[nb]
            (sn == 0.0 || target_sign == 0.0 || sn == target_sign) || continue
            best = min(best, mag[nb])
        end
        if axis == 1
            axis_mins = (best, axis_mins[2], axis_mins[3])
        elseif axis == 2
            axis_mins = (axis_mins[1], best, axis_mins[3])
        else
            axis_mins = (axis_mins[1], axis_mins[2], best)
        end
    end
    return _solve_eikonal_axes(axis_mins...)
end

# Solve the Eikonal equation at a single grid point from its current neighbors
# (a monotone Gauss-Seidel update preserving the field's sign).
function solve_eikonal!(lsm::LevelSet3D, x::Int, y::Int, z::Int)
    idx = _idx3(lsm, x, y, z)
    value = lsm.phi_temp[idx]
    value == 0.0 && return lsm
    target_sign = sign(value)
    nbs = _grid_neighbors_3d(lsm, x, y, z)
    axis_mins = (Inf, Inf, Inf)
    for axis in 1:3
        n1 = nbs[2 * axis - 1]
        n2 = nbs[2 * axis]
        best = Inf
        for nb in (n1, n2)
            nb == 0 && continue
            v = lsm.phi_temp[nb]
            (sign(v) == 0.0 || sign(v) == target_sign) || continue
            best = min(best, abs(v))
        end
        if axis == 1
            axis_mins = (best, axis_mins[2], axis_mins[3])
        elseif axis == 2
            axis_mins = (axis_mins[1], best, axis_mins[3])
        else
            axis_mins = (axis_mins[1], axis_mins[2], best)
        end
    end
    t = _solve_eikonal_axes(axis_mins...)
    isfinite(t) && (lsm.phi_temp[idx] = target_sign * t)
    return lsm
end

# Update the velocity at a frozen grid point from its already-frozen neighbors
# (inverse-distance-like weighting over the nearest accepted neighbor per
# axis), clamped to the move-limit range.
function _update_velocity_from_frozen!(
    lsm::LevelSet3D,
    idx::Int,
    frozen::AbstractVector{Bool},
    mag::Vector{Float64},
    signs::Vector{Float64},
)
    x, y, z = _grid_pt(lsm, idx)
    nbs = _grid_neighbors_3d(lsm, x, y, z)
    target_sign = signs[idx]
    total_weight = 0.0
    weighted_vel = 0.0
    for axis in 1:3
        n1 = nbs[2 * axis - 1]
        n2 = nbs[2 * axis]
        best_nb = 0
        best_mag = Inf
        for nb in (n1, n2)
            nb == 0 && continue
            frozen[nb] || continue
            sn = signs[nb]
            (sn == 0.0 || target_sign == 0.0 || sn == target_sign) || continue
            if mag[nb] < best_mag
                best_mag = mag[nb]
                best_nb = nb
            end
        end
        if best_nb != 0
            weight = max(mag[idx] - mag[best_nb], 1.0e-6)
            total_weight += weight
            weighted_vel += weight * lsm.grid_vel[best_nb]
        end
    end
    if total_weight > 0.0
        lsm.grid_vel[idx] = clamp(weighted_vel / total_weight, -1.0, 1.0)
    end
    return lsm
end

# Legacy single-node entry point: recompute the velocity at (x, y, z) from
# neighboring grid points that are closer to the interface.
function update_velocity!(lsm::LevelSet3D, x::Int, y::Int, z::Int)
    idx = _idx3(lsm, x, y, z)
    phi = lsm.phi_temp
    target_sign = sign(phi[idx])
    nbs = _grid_neighbors_3d(lsm, x, y, z)
    total_weight = 0.0
    weighted_vel = 0.0
    for axis in 1:3
        n1 = nbs[2 * axis - 1]
        n2 = nbs[2 * axis]
        best_nb = 0
        best_abs = abs(phi[idx])
        for nb in (n1, n2)
            nb == 0 && continue
            v = phi[nb]
            (sign(v) == 0.0 || sign(v) == target_sign) || continue
            if abs(v) < best_abs
                best_abs = abs(v)
                best_nb = nb
            end
        end
        if best_nb != 0
            weight = max(abs(phi[idx]) - abs(phi[best_nb]), 1.0e-6)
            total_weight += weight
            weighted_vel += weight * lsm.grid_vel[best_nb]
        end
    end
    if total_weight > 0.0
        lsm.grid_vel[idx] = clamp(weighted_vel / total_weight, -1.0, 1.0)
    end
    return lsm
end

# Run a monotone upwind fast-marching solve over all non-frozen nodes. The
# initial frozen mask and magnitudes define the known/frozen set; every other
# node's magnitude is computed in increasing arrival-time order.
function _run_fmm_magnitude_3d!(
    lsm::LevelSet3D,
    frozen::AbstractVector{Bool},
    mag::Vector{Float64},
    signs::Vector{Float64};
    update_velocity::Bool=false,
)
    n = lsm.num_grid_pts
    trial = lsm.fm_trial
    fill!(trial, false)
    heap = lsm.fm_heap
    reset!(heap)
    heap_ptr = lsm.fm_heap_ptr
    fill!(heap_ptr, 0)

    # Seed trial nodes adjacent to the known set.
    for idx in 1:n
        frozen[idx] && continue
        signs[idx] == 0.0 && continue
        t = _eikonal_update_3d(lsm, idx, frozen, mag, signs)
        if isfinite(t)
            mag[idx] = t
            trial[idx] = true
            heap_ptr[idx] = push!(heap, idx, t)
        end
    end

    while !isempty(heap)
        addr, _ = pop!(heap)
        frozen[addr] = true
        update_velocity && _update_velocity_from_frozen!(lsm, addr, frozen, mag, signs)
        x, y, z = _grid_pt(lsm, addr)
        for nb in _grid_neighbors_3d(lsm, x, y, z)
            nb == 0 && continue
            frozen[nb] && continue
            signs[nb] == 0.0 && continue
            t = _eikonal_update_3d(lsm, nb, frozen, mag, signs)
            isfinite(t) || continue
            mag[nb] = t
            if trial[nb]
                set_distance!(heap, heap_ptr[nb], t)
            else
                trial[nb] = true
                heap_ptr[nb] = push!(heap, nb, t)
            end
        end
    end

    all(frozen) || throw(
        ArgumentError(
            "3D fast marching could not reach all nodes: the signed-distance field " *
            "has no zero crossing connecting the remaining region",
        ),
    )
    return nothing
end

# Freeze grid points on (or straddling) the zero interface: exact-zero nodes
# and nodes with an opposite-sign face neighbor, whose distance to the
# interface is estimated by linear interpolation along each crossing axis.
function _freeze_interface_3d!(
    lsm::LevelSet3D,
    old_phi::Vector{Float64},
    frozen::AbstractVector{Bool},
    mag::Vector{Float64},
)
    n = lsm.num_grid_pts
    nfrozen = 0
    for idx in 1:n
        p = old_phi[idx]
        if p == 0.0
            frozen[idx] = true
            mag[idx] = 0.0
            nfrozen += 1
            continue
        end
        x, y, z = _grid_pt(lsm, idx)
        nbs = _grid_neighbors_3d(lsm, x, y, z)
        axis_dists = (Inf, Inf, Inf)
        for axis in 1:3
            best = Inf
            for nb in (nbs[2 * axis - 1], nbs[2 * axis])
                nb == 0 && continue
                q = old_phi[nb]
                if p * q < 0.0
                    best = min(best, abs(p) / (abs(p) + abs(q)))
                end
            end
            if axis == 1
                axis_dists = (best, axis_dists[2], axis_dists[3])
            elseif axis == 2
                axis_dists = (axis_dists[1], best, axis_dists[3])
            else
                axis_dists = (axis_dists[1], axis_dists[2], best)
            end
        end
        inv_sum = 0.0
        for d in axis_dists
            if isfinite(d) && d > 0.0
                inv_sum += 1.0 / (d * d)
            end
        end
        if inv_sum > 0.0
            frozen[idx] = true
            mag[idx] = sqrt(1.0 / inv_sum)
            nfrozen += 1
        end
    end
    nfrozen > 0 || throw(
        ArgumentError(
            "LevelSet3D reinitialization requires at least one zero crossing or " *
            "zero-valued grid point; the field is constant or does not change sign",
        ),
    )
    return nothing
end

"""
    reinitialise!(level_set::LevelSet3D)

Reinitialize `level_set.phi` to a signed distance function by solving the
Eikonal equation with a monotone upwind fast-marching method. Grid points on
the zero interface (or adjacent to it, with linearly interpolated crossing
distances) are frozen, and the remaining points are marched outward in
increasing distance order while preserving the sign of `phi`.
"""
function reinitialise!(lsm::LevelSet3D)
    n = lsm.num_grid_pts
    old_phi = lsm.old_phi
    copyto!(old_phi, lsm.phi)
    frozen = lsm.fm_frozen
    fill!(frozen, false)
    mag = lsm.fm_mag
    fill!(mag, Inf)
    _freeze_interface_3d!(lsm, old_phi, frozen, mag)
    signs = lsm.fm_signs
    for idx in 1:n
        signs[idx] = sign(old_phi[idx])
    end
    _run_fmm_magnitude_3d!(lsm, frozen, mag, signs)
    for idx in eachindex(lsm.phi)
        lsm.phi[idx] = signs[idx] * mag[idx]
    end
    copyto!(lsm.phi_temp, lsm.phi)

    # Refresh the narrow-band status after the field has changed.
    empty!(lsm.indices_considered_inside)
    empty!(lsm.indices_considered_outside)
    _refresh_phi_status!(lsm)
    return lsm
end

# Fast marching: solve the Eikonal equation for the considered points using
# all non-considered points as the frozen/known set, and extend the velocities
# through the narrow band.
function fast_marching_method!(lsm::LevelSet3D, considered::Vector{Int})
    n = lsm.num_grid_pts
    seen = lsm.fm_seen
    fill!(seen, false)
    for idx in considered
        1 <= idx <= n || throw(
            ArgumentError("fast_marching_method!: considered index $idx is outside 1:$n"),
        )
        seen[idx] = true
    end
    signs = lsm.fm_signs
    mag = lsm.fm_mag
    frozen = lsm.fm_frozen
    for idx in 1:n
        v = lsm.phi_temp[idx]
        signs[idx] = sign(v)
        mag[idx] = abs(v)
        frozen[idx] = !seen[idx]
    end
    nfrozen = 0
    for idx in 1:n
        frozen[idx] && (nfrozen += 1)
    end
    for idx in considered
        if signs[idx] == 0.0
            frozen[idx] = true
            mag[idx] = 0.0
            nfrozen += 1
        end
    end
    nfrozen > 0 || throw(
        ArgumentError(
            "fast_marching_method!: at least one known (non-considered) node is required",
        ),
    )
    _run_fmm_magnitude_3d!(lsm, frozen, mag, signs; update_velocity=true)
    for idx in eachindex(lsm.phi_temp)
        lsm.phi_temp[idx] = signs[idx] * mag[idx]
    end
    return lsm
end

# 5th-order Hamilton-Jacobi WENO minus/plus stencils along an axis. The
# field is indexed by a base offset and stride so no per-point closure or
# dynamic dispatch is needed.
@inline _axis_phi(phi::Vector{Float64}, base::Int, q::Int, stride::Int) =
    phi[base + q * stride]

function _weno_minus(phi::Vector{Float64}, base::Int, p::Int, n::Int, stride::Int)
    if p == 0
        v5 = _axis_phi(phi, base, 2, stride) - _axis_phi(phi, base, 1, stride)
        v4 = _axis_phi(phi, base, 1, stride) - _axis_phi(phi, base, 0, stride)
        v3 = v2 = v1 = v4
    elseif p == 1
        v5 = _axis_phi(phi, base, 3, stride) - _axis_phi(phi, base, 2, stride)
        v4 = _axis_phi(phi, base, 2, stride) - _axis_phi(phi, base, 1, stride)
        v3 = _axis_phi(phi, base, 1, stride) - _axis_phi(phi, base, 0, stride)
        v2 = v1 = v3
    elseif p == 2
        v5 = _axis_phi(phi, base, 4, stride) - _axis_phi(phi, base, 3, stride)
        v4 = _axis_phi(phi, base, 3, stride) - _axis_phi(phi, base, 2, stride)
        v3 = _axis_phi(phi, base, 2, stride) - _axis_phi(phi, base, 1, stride)
        v2 = _axis_phi(phi, base, 1, stride) - _axis_phi(phi, base, 0, stride)
        v1 = v2
    elseif p <= n - 2
        v5 = _axis_phi(phi, base, p + 2, stride) - _axis_phi(phi, base, p + 1, stride)
        v4 = _axis_phi(phi, base, p + 1, stride) - _axis_phi(phi, base, p, stride)
        v3 = _axis_phi(phi, base, p, stride) - _axis_phi(phi, base, p - 1, stride)
        v2 = _axis_phi(phi, base, p - 1, stride) - _axis_phi(phi, base, p - 2, stride)
        v1 = _axis_phi(phi, base, p - 2, stride) - _axis_phi(phi, base, p - 3, stride)
    elseif p == n - 1
        v4 = _axis_phi(phi, base, p + 1, stride) - _axis_phi(phi, base, p, stride)
        v3 = _axis_phi(phi, base, p, stride) - _axis_phi(phi, base, p - 1, stride)
        v2 = _axis_phi(phi, base, p - 1, stride) - _axis_phi(phi, base, p - 2, stride)
        v1 = _axis_phi(phi, base, p - 2, stride) - _axis_phi(phi, base, p - 3, stride)
        v5 = v4
    else
        v3 = _axis_phi(phi, base, p, stride) - _axis_phi(phi, base, p - 1, stride)
        v2 = _axis_phi(phi, base, p - 1, stride) - _axis_phi(phi, base, p - 2, stride)
        v1 = _axis_phi(phi, base, p - 2, stride) - _axis_phi(phi, base, p - 3, stride)
        v5 = v4 = v3
    end
    return grad_HJ_WENO(v1, v2, v3, v4, v5)
end

function _weno_plus(phi::Vector{Float64}, base::Int, p::Int, n::Int, stride::Int)
    if p == 0
        v1 = _axis_phi(phi, base, 3, stride) - _axis_phi(phi, base, 2, stride)
        v2 = _axis_phi(phi, base, 2, stride) - _axis_phi(phi, base, 1, stride)
        v3 = _axis_phi(phi, base, 1, stride) - _axis_phi(phi, base, 0, stride)
        v4 = v5 = v3
    elseif p == 1
        v1 = _axis_phi(phi, base, 4, stride) - _axis_phi(phi, base, 3, stride)
        v2 = _axis_phi(phi, base, 3, stride) - _axis_phi(phi, base, 2, stride)
        v3 = _axis_phi(phi, base, 2, stride) - _axis_phi(phi, base, 1, stride)
        v4 = _axis_phi(phi, base, 1, stride) - _axis_phi(phi, base, 0, stride)
        v5 = v4
    elseif p <= n - 3
        v1 = _axis_phi(phi, base, p + 3, stride) - _axis_phi(phi, base, p + 2, stride)
        v2 = _axis_phi(phi, base, p + 2, stride) - _axis_phi(phi, base, p + 1, stride)
        v3 = _axis_phi(phi, base, p + 1, stride) - _axis_phi(phi, base, p, stride)
        v4 = _axis_phi(phi, base, p, stride) - _axis_phi(phi, base, p - 1, stride)
        v5 = _axis_phi(phi, base, p - 1, stride) - _axis_phi(phi, base, p - 2, stride)
    elseif p == n - 2
        v2 = _axis_phi(phi, base, p + 2, stride) - _axis_phi(phi, base, p + 1, stride)
        v3 = _axis_phi(phi, base, p + 1, stride) - _axis_phi(phi, base, p, stride)
        v4 = _axis_phi(phi, base, p, stride) - _axis_phi(phi, base, p - 1, stride)
        v5 = _axis_phi(phi, base, p - 1, stride) - _axis_phi(phi, base, p - 2, stride)
        v1 = v2
    elseif p == n - 1
        v3 = _axis_phi(phi, base, p + 1, stride) - _axis_phi(phi, base, p, stride)
        v4 = _axis_phi(phi, base, p, stride) - _axis_phi(phi, base, p - 1, stride)
        v5 = _axis_phi(phi, base, p - 1, stride) - _axis_phi(phi, base, p - 2, stride)
        v1 = v2 = v3
    else
        v4 = _axis_phi(phi, base, p, stride) - _axis_phi(phi, base, p - 1, stride)
        v5 = _axis_phi(phi, base, p - 1, stride) - _axis_phi(phi, base, p - 2, stride)
        v1 = v2 = v3 = v4
    end
    return grad_HJ_WENO(v1, v2, v3, v4, v5)
end

# Compute the WENO gradient of the signed distance within the narrow band.
function compute_gradients!(lsm::LevelSet3D)
    fill!(lsm.grid_gradient, 1.0)
    phi_temp = lsm.phi_temp
    status = lsm.phi_status
    grid_vel = lsm.grid_vel
    grid_gradient = lsm.grid_gradient
    sy = lsm.nz + 1
    sx = (lsm.nz + 1) * (lsm.ny + 1)
    nx = lsm.nx
    ny = lsm.ny
    nz = lsm.nz
    for x in 0:nx
        for y in 0:ny
            for z in 0:nz
                idx = z + y * sy + x * sx + 1
                status[idx] == 1 || continue
                sgn = grid_vel[idx] < 0 ? -1.0 : 1.0
                base_x = z + y * sy + 1
                base_y = z + x * sx + 1
                base_z = y * sy + x * sx + 1
                grad_x_minus = sgn * _weno_minus(phi_temp, base_x, x, nx, sx)
                grad_x_plus = sgn * _weno_plus(phi_temp, base_x, x, nx, sx)
                grad_y_minus = sgn * _weno_minus(phi_temp, base_y, y, ny, sy)
                grad_y_plus = sgn * _weno_plus(phi_temp, base_y, y, ny, sy)
                grad_z_minus = sgn * _weno_minus(phi_temp, base_z, z, nz, 1)
                grad_z_plus = sgn * _weno_plus(phi_temp, base_z, z, nz, 1)
                grad = 0.0
                grad_x_minus < 0 && (grad += grad_x_minus * grad_x_minus)
                grad_y_minus < 0 && (grad += grad_y_minus * grad_y_minus)
                grad_z_minus < 0 && (grad += grad_z_minus * grad_z_minus)
                grad_x_plus > 0 && (grad += grad_x_plus * grad_x_plus)
                grad_y_plus > 0 && (grad += grad_y_plus * grad_y_plus)
                grad_z_plus > 0 && (grad += grad_z_plus * grad_z_plus)
                grad = sqrt(grad)
                grad < 0.001 && (grad = 1.0)
                grid_gradient[idx] = grad
            end
        end
    end
    return lsm
end

# Advect the level set: phi = phi_temp + grid_vel * grid_gradient, then clamp
# the domain boundary to zero.
function advect!(lsm::LevelSet3D)
    compute_gradients!(lsm)
    for i in 1:(lsm.num_grid_pts)
        lsm.phi[i] = lsm.phi_temp[i] + lsm.grid_vel[i] * lsm.grid_gradient[i]
    end
    for i in 0:(lsm.nx), j in 0:(lsm.ny), k in 0:(lsm.nz)
        is_on_domain =
            i == 0 || i == lsm.nx || j == 0 || j == lsm.ny || k == 0 || k == lsm.nz
        idx = _idx3(lsm, i, j, k)
        if is_on_domain && lsm.phi[idx] > 0
            lsm.phi[idx] = 0.0
        end
    end
    # Nodes marked as fixed-solid are kept on or inside the structure, so the
    # contour can never recede past them (a hard support/load constraint).
    for idx in lsm.fixed_solid
        lsm.phi[idx] = max(lsm.phi[idx], 0.0)
    end
    return lsm
end

"""
    fix_solid_face!(level_set, axis, coord)

Keep the nodes on the `axis == coord` face and its adjacent interior layer
solid, so the zero contour can never recede past that face. Used to enforce a
hard support constraint.
"""
function fix_solid_face!(lsm::LevelSet3D, axis::Symbol, coord::Int)
    for i in 0:(lsm.nx), j in 0:(lsm.ny), k in 0:(lsm.nz)
        on_face = if axis === :x
            i == coord
        elseif axis === :y
            j == coord
        else
            k == coord
        end
        adjacent = if axis === :x
            i == coord + 1
        elseif axis === :y
            j == coord + 1
        else
            k == coord + 1
        end
        if on_face || adjacent
            push!(lsm.fixed_solid, _idx3(lsm, i, j, k))
        end
    end
    unique!(lsm.fixed_solid)
    return lsm
end

"""
    write_stl(level_set, filename)

Write the discretized zero surface of a [`LevelSet3D`](@ref) as an ASCII STL
file.
"""
function write_stl(lsm::LevelSet3D, filename::AbstractString)
    _marching_cubes_3d!(lsm.triangles, lsm.mc_int_verts, lsm.nx, lsm.ny, lsm.nz, lsm.phi)
    lsm.num_triangles = length(lsm.triangles)
    open(filename, "w") do io
        println(io, "solid mysolid")
        for tri in lsm.triangles
            p1, p2, p3 = tri
            write(
                io,
                "facet normal 0 0 0\n  outer loop\n",
                "    vertex $(p1[1]) $(p1[2]) $(p1[3]) \n",
                "    vertex $(p2[1]) $(p2[2]) $(p2[3]) \n",
                "    vertex $(p3[1]) $(p3[2]) $(p3[3]) \n",
                "  end loop\nendfacet\n",
            )
        end
        return println(io, "endsolid mysolid")
    end
    return filename
end
