# Level-set function on a fixed grid (a port of `M2DO_LSM/src/level_set.cpp`).
#
# The signed distance is positive inside the structure and negative outside.
# The zero contour is advanced by a normal velocity extended from the boundary
# points through the narrow band, with the spatial gradient approximated by a
# 5th-order Hamilton-Jacobi WENO upwind stencil.

"""
    LevelSet(mesh; move_limit=0.5, narrow_band_cells=6, is_fixed=false)
    LevelSet(mesh, holes; move_limit=0.5, narrow_band_cells=6, is_fixed=false)

A signed-distance level set on a [`LevelSetMesh`](@ref). Positive values are inside
the structure, negative outside. The zero contour is advanced by a normal
velocity extended from the boundary points, reinitialized by the fast
marching method. `holes` seeds the initial configuration (default: the
"Swiss cheese" arrangement of circular holes).
"""
mutable struct LevelSet
    mesh::LevelSetMesh
    moveLimit::Float64
    bandWidth::Int
    isFixed::Bool
    signedDistance::Vector{Float64}
    velocity::Vector{Float64}
    gradient::Vector{Float64}
    narrowBand::Vector{Int}
    mines::Vector{Int}
    fmm::FastMarchingMethod
    velocityIsSet::Vector{Bool}
    velocityWeight::Vector{Float64}
end

function _empty_level_set(
    mesh::LevelSetMesh, moveLimit::Real, bandWidth::Integer, isFixed::Bool
)
    bandWidth > 2 || error("Width of the narrow band must be greater than 2.")
    0 < moveLimit <= 1 || error("Move limit must be between 0 and 1.")
    return LevelSet(
        mesh,
        Float64(moveLimit),
        Int(bandWidth),
        isFixed,
        zeros(mesh.nNodes),
        zeros(mesh.nNodes),
        zeros(mesh.nNodes),
        Int[],
        Int[],
        FastMarchingMethod(mesh),
        fill(false, mesh.nNodes),
        zeros(mesh.nNodes),
    )
end

function LevelSet(
    mesh::LevelSetMesh, moveLimit::Real=0.5, bandWidth::Integer=6, isFixed::Bool=false
)
    ls = _empty_level_set(mesh, moveLimit, bandWidth, isFixed)
    initialise!(ls, swiss_cheese_holes(mesh.width, mesh.height))
    initialise_narrow_band!(ls)
    return ls
end

function LevelSet(
    mesh::LevelSetMesh,
    holes::Vector{LevelSetHole},
    moveLimit::Real=0.5,
    bandWidth::Integer=6,
    isFixed::Bool=false,
)
    ls = _empty_level_set(mesh, moveLimit, bandWidth, isFixed)
    initialise!(ls, holes)
    initialise_narrow_band!(ls)
    return ls
end

# Signed distance to the closest domain boundary.
function closest_domain_boundary!(ls::LevelSet)
    mesh = ls.mesh
    for i in eachindex(mesh.nodes)
        coord = mesh.nodes[i].coord
        min_x = min(coord.x, mesh.width - coord.x)
        min_y = min(coord.y, mesh.height - coord.y)
        ls.signedDistance[i] = min(min_x, min_y)
    end
end

# Initialise the signed distance from a set of circular holes.
function initialise!(ls::LevelSet, holes::Vector{LevelSetHole})
    mesh = ls.mesh
    closest_domain_boundary!(ls)
    for i in eachindex(mesh.nodes)
        coord = mesh.nodes[i].coord
        for hole in holes
            dx = hole.coord.x - coord.x
            dy = hole.coord.y - coord.y
            dist = sqrt(dx * dx + dy * dy) - hole.r
            if dist < ls.signedDistance[i]
                ls.signedDistance[i] = dist
            end
        end
    end
end

# Distance from a point to the closest domain boundary (helper for
# `initialise!(ls, points)` below).
function point_to_line_distance(v1::Coord, v2::Coord, p::Coord)
    dx = v2.x - v1.x
    dy = v2.y - v1.y
    rSqd = dx * dx + dy * dy
    if rSqd < 1e-6
        dx = p.x - v1.x
        dy = p.y - v1.y
        return sqrt(dx * dx + dy * dy)
    end
    t = ((p.x - v1.x) * dx + (p.y - v1.y) * dy) / rSqd
    t = clamp(t, 0.0, 1.0)
    x = v1.x + t * dx
    y = v1.y + t * dy
    dx = x - p.x
    dy = y - p.y
    return sqrt(dx * dx + dy * dy)
end

function is_left_of_line(v1::Coord, v2::Coord, p::Coord)
    return (v2.x - v1.x) * (p.y - v1.y) - (p.x - v1.x) * (v2.y - v1.y)
end

# Number of polygon edges, treating an explicit closing vertex as redundant and
# wrapping an open vertex list from its last vertex back to its first. Requires
# at least three distinct vertices.
function _polygon_edge_count(vertices::Vector{Coord})
    n = length(vertices)
    n >= 3 || throw(
        ArgumentError("closed polygon interface requires at least 3 vertices; got $n")
    )
    first = vertices[1]
    last = vertices[n]
    m = (first.x == last.x && first.y == last.y) ? n - 1 : n
    m >= 3 || throw(
        ArgumentError(
            "closed polygon interface requires at least 3 distinct vertices; got $m"
        ),
    )
    return m
end

# Winding-number point-in-polygon test (vertices ordered; may be closed or
# open, in which case the last vertex wraps to the first).
function is_inside_polygon(p::Coord, vertices::Vector{Coord})
    m = _polygon_edge_count(vertices)
    windingNumber = 0
    for i in 1:m
        v1 = vertices[i]
        v2 = vertices[i == m ? 1 : i + 1]
        if v1.y <= p.y
            if v2.y > p.y
                if is_left_of_line(v1, v2, p) > 0
                    windingNumber += 1
                end
            end
        else
            if v2.y <= p.y
                if is_left_of_line(v1, v2, p) < 0
                    windingNumber -= 1
                end
            end
        end
    end
    return windingNumber != 0
end

# Initialise the signed distance from a closed piecewise-linear interface
# (positive inside, negative outside).
function initialise!(ls::LevelSet, points::Vector{Coord})
    mesh = ls.mesh
    m = _polygon_edge_count(points)
    closest_domain_boundary!(ls)
    for i in eachindex(mesh.nodes)
        coord = mesh.nodes[i].coord
        for j in 1:m
            v1 = points[j]
            v2 = points[j == m ? 1 : j + 1]
            dist = point_to_line_distance(v1, v2, coord)
            if dist < ls.signedDistance[i]
                ls.signedDistance[i] = dist
            end
        end
        if !is_inside_polygon(coord, points)
            ls.signedDistance[i] *= -1
        end
    end
end

function initialise_narrow_band!(ls::LevelSet)
    mesh = ls.mesh
    mineWidth = ls.bandWidth - 1
    empty!(ls.narrowBand)
    empty!(ls.mines)
    for i in eachindex(mesh.nodes)
        node = mesh.nodes[i]
        node.isActive = false
        node.isMine = false
        if !node.isFixed && (!node.isDomain || !ls.isFixed)
            asd = abs(ls.signedDistance[i])
            if asd < ls.bandWidth
                node.isActive = true
                push!(ls.narrowBand, i)
                if asd > mineWidth
                    node.isMine = true
                    push!(ls.mines, i)
                end
            end
        end
    end
end

# Map boundary-point velocities to level-set nodes using inverse-squared
# distance interpolation.
function initialise_velocities!(ls::LevelSet, boundaryPoints::Vector{LevelSetBoundaryPoint})
    mesh = ls.mesh
    isSet = ls.velocityIsSet
    weight = ls.velocityWeight
    fill!(isSet, false)
    fill!(weight, 0.0)
    fill!(ls.velocity, 0.0)
    nodes = mesh.nodes
    for bp in boundaryPoints
        node = get_closest_node(mesh, bp.coord)
        dx = nodes[node].coord.x - bp.coord.x
        dy = nodes[node].coord.y - bp.coord.y
        rSqd = dx * dx + dy * dy
        if rSqd < 1e-6
            ls.velocity[node] = bp.velocity
            weight[node] = 1.0
            isSet[node] = true
        elseif !isSet[node]
            ls.velocity[node] += bp.velocity / rSqd
            weight[node] += 1.0 / rSqd
        end
        nbs = nodes[node].neighbours
        for j in 1:4
            neighbour = nbs[j]
            if neighbour != 0
                dx = nodes[neighbour].coord.x - bp.coord.x
                dy = nodes[neighbour].coord.y - bp.coord.y
                rSqd = dx * dx + dy * dy
                if rSqd < 1e-6
                    ls.velocity[neighbour] = bp.velocity
                    weight[neighbour] = 1.0
                    isSet[neighbour] = true
                elseif rSqd <= 1.0 && !isSet[neighbour]
                    ls.velocity[neighbour] += bp.velocity / rSqd
                    weight[neighbour] += 1.0 / rSqd
                end
            end
        end
    end
    for node in ls.narrowBand
        if ls.velocity[node] != 0
            ls.velocity[node] /= weight[node]
        end
    end
end

function reinitialise!(ls::LevelSet)
    march!(ls.fmm, ls.signedDistance)
    initialise_narrow_band!(ls)
    return nothing
end

# Extend boundary-point velocities to every narrow-band node.
function compute_velocities!(ls::LevelSet, boundaryPoints::Vector{LevelSetBoundaryPoint})
    initialise_velocities!(ls, boundaryPoints)
    march!(ls.fmm, ls.signedDistance, ls.velocity)
    return nothing
end

# Extend boundary-point velocities with added stochastic noise
# (`computeVelocities` with a temperature and RNG in OpenLSTO). Returns the
# CFL scaling factor applied to the time step (matching upstream; the scale
# is 1.0 unless the noise would violate the move-limit condition).
function compute_velocities!(
    ls::LevelSet,
    boundaryPoints::Vector{LevelSetBoundaryPoint},
    timeStep::Real,
    temperature::Real,
    rng::MersenneTwister,
)
    sqrt2T = sqrt(2.0 * temperature)
    scale = 1.0
    if sqrt2T * sqrt(timeStep) > 0.5 * ls.moveLimit
        scale = (8.0 * timeStep * temperature) / (ls.moveLimit * ls.moveLimit)
        timeStep /= scale
    end
    noise = sqrt2T / sqrt(timeStep)
    for point in boundaryPoints
        point.velocity += noise * normal(rng, 0.0, 1.0)
    end
    compute_velocities!(ls, boundaryPoints)
    return scale
end

function compute_gradients!(ls::LevelSet)
    fill!(ls.gradient, 0.0)
    for node in ls.narrowBand
        ls.gradient[node] = compute_gradient(ls, node)
    end
end

# Advance the zero contour and reinitialise when the front nears the narrow
# band edge. Returns whether a reinitialisation was performed.
function update!(ls::LevelSet, timeStep::Float64)
    mesh = ls.mesh
    for node in ls.narrowBand
        ls.signedDistance[node] -= timeStep * ls.gradient[node] * ls.velocity[node]
        if mesh.nodes[node].isDomain && ls.signedDistance[node] > 0
            ls.signedDistance[node] = 0.0
        end
        empty!(mesh.nodes[node].boundaryPoints)
    end
    for mine in ls.mines
        if abs(ls.signedDistance[mine]) < 1.0
            reinitialise!(ls)
            return true
        end
    end
    return false
end

function signed_distance_at(ls::LevelSet, x::Int, y::Int)
    return ls.signedDistance[xy_to_index(ls.mesh, x, y)]
end

# Kill the nodes in a rectangular or polygonal region: set their signed
# distance to just below zero and mark them fixed (`LevelSet::killNodes`).
function kill_nodes!(ls::LevelSet, points::Vector{Coord})
    if length(points) == 2
        for i in eachindex(ls.mesh.nodes)
            node = ls.mesh.nodes[i]
            if node.coord.x > points[1].x &&
                node.coord.y > points[1].y &&
                node.coord.x < points[2].x &&
                node.coord.y < points[2].y
                ls.signedDistance[i] = -1e-6
                node.isFixed = true
            end
        end
    else
        for i in eachindex(ls.mesh.nodes)
            if is_inside_polygon(ls.mesh.nodes[i].coord, points)
                ls.signedDistance[i] = -1e-6
                ls.mesh.nodes[i].isFixed = true
            end
        end
    end
    return ls
end

# Mark the nodes in a rectangular region as fixed (`LevelSet::fixNodes`).
function fix_nodes!(ls::LevelSet, points::Vector{Coord})
    for node in ls.mesh.nodes
        if node.coord.x > points[1].x &&
            node.coord.y > points[1].y &&
            node.coord.x < points[2].x &&
            node.coord.y < points[2].y
            node.isFixed = true
        end
    end
    return ls
end

# Zero the signed distance in a rectangular region, creating a level-set
# boundary there (`LevelSet::createLevelSetBoundary`).
function create_level_set_boundary!(ls::LevelSet, points::Vector{Coord})
    for i in eachindex(ls.mesh.nodes)
        node = ls.mesh.nodes[i]
        if node.coord.x > points[1].x &&
            node.coord.y > points[1].y &&
            node.coord.x < points[2].x &&
            node.coord.y < points[2].y
            ls.signedDistance[i] = 0.0
        end
    end
    return ls
end

# Modulus of the gradient of the signed distance at a node, using the
# Hamilton-Jacobi WENO upwind approximation (see `LevelSet::computeGradient`).
function compute_gradient(ls::LevelSet, node::Int)
    mesh = ls.mesh
    x = node_x(mesh, node)
    y = node_y(mesh, node)
    sd = ls.signedDistance
    stride = mesh.width + 1
    lsf = sd[node]
    isGradient = false
    grad = 0.0

    # Corner cases where the zero contour runs diagonally through the node.
    if x == 0
        if y == 0
            if abs(sd[node + 1] - lsf) < 1e-6 && abs(sd[node + stride] - lsf) < 1e-6
                grad = abs(lsf - sd[node + 1 + stride]) * sqrt(2.0)
                isGradient = true
            end
        elseif y == mesh.height
            if abs(sd[node + 1] - lsf) < 1e-6 && abs(sd[node - stride] - lsf) < 1e-6
                grad = abs(lsf - sd[node + 1 - stride]) * sqrt(2.0)
                isGradient = true
            end
        end
    elseif x == mesh.width
        if y == 0
            if abs(sd[node - 1] - lsf) < 1e-6 && abs(sd[node + stride] - lsf) < 1e-6
                grad = abs(lsf - sd[node - 1 + stride]) * sqrt(2.0)
                isGradient = true
            end
        elseif y == mesh.height
            if abs(sd[node - 1] - lsf) < 1e-6 && abs(sd[node - stride] - lsf) < 1e-6
                grad = abs(lsf - sd[node - 1 - stride]) * sqrt(2.0)
                isGradient = true
            end
        end
    end

    if !isGradient
        v1 = v2 = v3 = v4 = v5 = 0.0
        sign = ls.velocity[node] < 0 ? -1.0 : 1.0

        # Derivatives to the right.
        if x == 0
            v1 = sd[node + 3] - sd[node + 2]
            v2 = sd[node + 2] - sd[node + 1]
            v3 = sd[node + 1] - sd[node]
            v4 = v3
            v5 = v3
        elseif x == 1
            v1 = sd[node + 3] - sd[node + 2]
            v2 = sd[node + 2] - sd[node + 1]
            v3 = sd[node + 1] - sd[node]
            v4 = sd[node] - sd[node - 1]
            v5 = v4
        elseif x == mesh.width
            v5 = sd[node - 1] - sd[node - 2]
            v4 = sd[node] - sd[node - 1]
            v3 = v4
            v2 = v4
            v1 = v4
        elseif x == mesh.width - 1
            v5 = sd[node - 1] - sd[node - 2]
            v4 = sd[node] - sd[node - 1]
            v3 = sd[node + 1] - sd[node]
            v2 = v3
            v1 = v3
        elseif x == mesh.width - 2
            v5 = sd[node - 1] - sd[node - 2]
            v4 = sd[node] - sd[node - 1]
            v3 = sd[node + 1] - sd[node]
            v2 = sd[node + 2] - sd[node + 1]
            v1 = v2
        else
            v1 = sd[node + 3] - sd[node + 2]
            v2 = sd[node + 2] - sd[node + 1]
            v3 = sd[node + 1] - sd[node]
            v4 = sd[node] - sd[node - 1]
            v5 = sd[node - 1] - sd[node - 2]
        end
        gradRight = sign * grad_HJ_WENO(v1, v2, v3, v4, v5)

        # Derivatives to the left.
        if x == mesh.width
            v1 = sd[node - 2] - sd[node - 3]
            v2 = sd[node - 1] - sd[node - 2]
            v3 = sd[node] - sd[node - 1]
            v4 = v3
            v5 = v3
        elseif x == mesh.width - 1
            v1 = sd[node - 2] - sd[node - 3]
            v2 = sd[node - 1] - sd[node - 2]
            v3 = sd[node] - sd[node - 1]
            v4 = sd[node + 1] - sd[node]
            v5 = v4
        elseif x == 0
            v5 = sd[node + 2] - sd[node + 1]
            v4 = sd[node + 1] - sd[node]
            v3 = v4
            v2 = v4
            v1 = v4
        elseif x == 1
            v5 = sd[node + 2] - sd[node + 1]
            v4 = sd[node + 1] - sd[node]
            v3 = sd[node] - sd[node - 1]
            v2 = v3
            v1 = v3
        elseif x == 2
            v5 = sd[node + 2] - sd[node + 1]
            v4 = sd[node + 1] - sd[node]
            v3 = sd[node] - sd[node - 1]
            v2 = sd[node - 1] - sd[node - 2]
            v1 = v2
        else
            v1 = sd[node - 2] - sd[node - 3]
            v2 = sd[node - 1] - sd[node - 2]
            v3 = sd[node] - sd[node - 1]
            v4 = sd[node + 1] - sd[node]
            v5 = sd[node + 2] - sd[node + 1]
        end
        gradLeft = sign * grad_HJ_WENO(v1, v2, v3, v4, v5)

        # Upward derivatives.
        if y == 0
            v1 = sd[node + 3 * stride] - sd[node + 2 * stride]
            v2 = sd[node + 2 * stride] - sd[node + stride]
            v3 = sd[node + stride] - sd[node]
            v4 = v3
            v5 = v3
        elseif y == 1
            v1 = sd[node + 3 * stride] - sd[node + 2 * stride]
            v2 = sd[node + 2 * stride] - sd[node + stride]
            v3 = sd[node + stride] - sd[node]
            v4 = sd[node] - sd[node - stride]
            v5 = v4
        elseif y == mesh.height
            v5 = sd[node - stride] - sd[node - 2 * stride]
            v4 = sd[node] - sd[node - stride]
            v3 = v4
            v2 = v4
            v1 = v4
        elseif y == mesh.height - 1
            v5 = sd[node - stride] - sd[node - 2 * stride]
            v4 = sd[node] - sd[node - stride]
            v3 = sd[node + stride] - sd[node]
            v2 = v3
            v1 = v3
        elseif y == mesh.height - 2
            v5 = sd[node - stride] - sd[node - 2 * stride]
            v4 = sd[node] - sd[node - stride]
            v3 = sd[node + stride] - sd[node]
            v2 = sd[node + 2 * stride] - sd[node + stride]
            v1 = v2
        else
            v1 = sd[node + 3 * stride] - sd[node + 2 * stride]
            v2 = sd[node + 2 * stride] - sd[node + stride]
            v3 = sd[node + stride] - sd[node]
            v4 = sd[node] - sd[node - stride]
            v5 = sd[node - stride] - sd[node - 2 * stride]
        end
        gradUp = sign * grad_HJ_WENO(v1, v2, v3, v4, v5)

        # Downward derivatives.
        if y == mesh.height
            v1 = sd[node - 2 * stride] - sd[node - 3 * stride]
            v2 = sd[node - stride] - sd[node - 2 * stride]
            v3 = sd[node] - sd[node - stride]
            v4 = v3
            v5 = v3
        elseif y == mesh.height - 1
            v1 = sd[node - 2 * stride] - sd[node - 3 * stride]
            v2 = sd[node - stride] - sd[node - 2 * stride]
            v3 = sd[node] - sd[node - stride]
            v4 = sd[node + stride] - sd[node]
            v5 = v4
        elseif y == 0
            v5 = sd[node + 2 * stride] - sd[node + stride]
            v4 = sd[node + stride] - sd[node]
            v3 = v4
            v2 = v4
            v1 = v4
        elseif y == 1
            v5 = sd[node + 2 * stride] - sd[node + stride]
            v4 = sd[node + stride] - sd[node]
            v3 = sd[node] - sd[node - stride]
            v2 = v3
            v1 = v3
        elseif y == 2
            v5 = sd[node + 2 * stride] - sd[node + stride]
            v4 = sd[node + stride] - sd[node]
            v3 = sd[node] - sd[node - stride]
            v2 = sd[node - stride] - sd[node - 2 * stride]
            v1 = v2
        else
            v1 = sd[node - 2 * stride] - sd[node - 3 * stride]
            v2 = sd[node - stride] - sd[node - 2 * stride]
            v3 = sd[node] - sd[node - stride]
            v4 = sd[node + stride] - sd[node]
            v5 = sd[node + 2 * stride] - sd[node + stride]
        end
        gradDown = sign * grad_HJ_WENO(v1, v2, v3, v4, v5)

        # Upwind combination of the one-sided derivatives.
        gradDown > 0 && (grad += gradDown * gradDown)
        gradLeft > 0 && (grad += gradLeft * gradLeft)
        gradUp < 0 && (grad += gradUp * gradUp)
        gradRight < 0 && (grad += gradRight * gradRight)
        grad = sqrt(grad)
    end

    return grad
end

# 5th-order Hamilton-Jacobi WENO gradient (LevelSet::gradHJWENO).
function grad_HJ_WENO(v1::Float64, v2::Float64, v3::Float64, v4::Float64, v5::Float64)
    oneQuarter = 1.0 / 4.0
    thirteenTwelths = 13.0 / 12.0
    epsv = 1e-6

    s1 = thirteenTwelths * (v1 - 2 * v2 + v3)^2 + oneQuarter * (v1 - 4 * v2 + 3 * v3)^2
    s2 = thirteenTwelths * (v2 - 2 * v3 + v4)^2 + oneQuarter * (v2 - v4)^2
    s3 = thirteenTwelths * (v3 - 2 * v4 + v5)^2 + oneQuarter * (3 * v3 - 4 * v4 + v5)^2

    alpha1 = 0.1 / ((s1 + epsv) * (s1 + epsv))
    alpha2 = 0.6 / ((s2 + epsv) * (s2 + epsv))
    alpha3 = 0.3 / ((s3 + epsv) * (s3 + epsv))

    totalWeight = alpha1 + alpha2 + alpha3
    w1 = alpha1 / totalWeight
    w2 = alpha2 / totalWeight
    w3 = alpha3 / totalWeight

    grad =
        w1 * (2 * v1 - 7 * v2 + 11 * v3) +
        w2 * (5 * v3 - v2 + 2 * v4) +
        w3 * (2 * v3 + 5 * v4 - v5)
    return grad / 6.0
end
