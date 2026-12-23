# Discretised boundary and element area fractions (a port of
# `M2DO_LSM/src/boundary.cpp`). The zero contour of the level set is
# triangulated per element with marching squares, producing boundary points,
# boundary segments, and a material area fraction for each element.

"""
    LevelSetBoundary(level_set)

The discretized boundary of a [`LevelSet`](@ref). [`discretise!`](@ref)
finds the boundary points where the zero contour crosses grid edges (marching
squares) and [`compute_area_fractions!`](@ref) computes the material area
fraction of every cell.
"""
mutable struct LevelSetBoundary
    levelSet::LevelSet
    points::Vector{LevelSetBoundaryPoint}
    segments::Vector{LevelSetBoundarySegment}
    length::Float64
    area::Float64
    cut_vertices::Vector{Coord}
    polygon_workspace::Vector{NTuple{4,Float64}}
end
function LevelSetBoundary(ls::LevelSet)
    return LevelSetBoundary(
        ls,
        LevelSetBoundaryPoint[],
        LevelSetBoundarySegment[],
        0.0,
        0.0,
        Coord[],
        NTuple{4,Float64}[],
    )
end

function LevelSetBoundary(
    levelSet::LevelSet,
    points::Vector{LevelSetBoundaryPoint},
    segments::Vector{LevelSetBoundarySegment},
    length::Real,
    area::Real,
)
    return LevelSetBoundary(
        levelSet,
        points,
        segments,
        Float64(length),
        Float64(area),
        Coord[],
        NTuple{4,Float64}[],
    )
end

function _reset_point!(
    point::LevelSetBoundaryPoint,
    boundary::LevelSetBoundary,
    coord::Coord,
    size_lambdas::Int,
)
    ls = boundary.levelSet
    mesh = ls.mesh
    point.coord = coord
    point.normal = Coord(0.0, 0.0)
    point.length = 0.0
    point.velocity = 0.0
    point.negativeLimit = -ls.moveLimit
    point.positiveLimit = ls.moveLimit
    point.isDomain = false
    point.isFixed = false
    empty!(point.segments)
    empty!(point.neighbours)
    resize!(point.sensitivities, size_lambdas)
    fill!(point.sensitivities, 0.0)

    min_x = min(coord.x, mesh.width - coord.x)
    min_y = min(coord.y, mesh.height - coord.y)
    min_boundary = min(min_x, min_y)
    if min_boundary < ls.moveLimit
        point.negativeLimit = -min_boundary
        if min_boundary < 1e-6
            point.isDomain = true
        end
    end

    node = get_closest_node(mesh, coord)
    if mesh.nodes[node].isDomain
        dx = mesh.nodes[node].coord.x - coord.x
        dy = mesh.nodes[node].coord.y - coord.y
        if abs(dx) < 1e-6 && abs(dy) < 1e-6
            point.isDomain = true
            point.negativeLimit = 0.0
        else
            d = sqrt(dx * dx + dy * dy)
            if -d > point.negativeLimit
                point.negativeLimit = -d
            end
        end
    end
    return point
end

function initialise_point(boundary::LevelSetBoundary, coord::Coord, size_lambdas::Int)
    point = LevelSetBoundaryPoint(
        coord,
        Coord(0.0, 0.0),
        0.0,
        0.0,
        0.0,
        0.0,
        false,
        false,
        Int[],
        Int[],
        zeros(size_lambdas),
    )
    return _reset_point!(point, boundary, coord, size_lambdas)
end

function add_point!(boundary::LevelSetBoundary, coord::Coord, size_lambdas::Int)
    push!(boundary.points, initialise_point(boundary, coord, size_lambdas))
    return length(boundary.points)
end

function _add_point_reusing!(
    boundary::LevelSetBoundary, coord::Coord, size_lambdas::Int, npoints::Int, old_len::Int
)
    npoints += 1
    if npoints <= old_len
        _reset_point!(boundary.points[npoints], boundary, coord, size_lambdas)
    else
        push!(boundary.points, initialise_point(boundary, coord, size_lambdas))
    end
    return npoints
end

# Determine the node and element status flags from the signed distance.
function compute_mesh_status!(boundary::LevelSetBoundary, sd::Vector{Float64})
    mesh = boundary.levelSet.mesh
    for i in eachindex(mesh.nodes)
        empty!(mesh.nodes[i].boundaryPoints)
        if abs(sd[i]) < 1e-6
            mesh.nodes[i].status = NODE_BOUNDARY
        elseif sd[i] < 0
            mesh.nodes[i].status = NODE_OUTSIDE
        else
            mesh.nodes[i].status = NODE_INSIDE
        end
    end
    for i in eachindex(mesh.elements)
        element = mesh.elements[i]
        empty!(element.boundarySegments)
        tallyInside = 0
        tallyOutside = 0
        for j in 1:4
            status = mesh.nodes[element.nodes[j]].status
            if (status & NODE_INSIDE) != 0
                tallyInside += 1
            elseif (status & NODE_OUTSIDE) != 0
                tallyOutside += 1
            end
        end
        if tallyOutside == 0
            element.status = ELEMENT_INSIDE
        elseif tallyInside == 0
            element.status = ELEMENT_OUTSIDE
        else
            element.status = ELEMENT_NONE
        end
    end
end

# Work out the coordinates of a boundary point on an element edge and return
# the index of any previously added point at that location.
function is_added(boundary::LevelSetBoundary, node::Int, edge::Int, distance::Float64)
    mesh = boundary.levelSet.mesh
    nc = mesh.nodes[node].coord
    if edge == 0
        coord = Coord(nc.x + distance, nc.y)
    elseif edge == 1
        coord = Coord(nc.x, nc.y + distance)
    elseif edge == 2
        coord = Coord(nc.x - distance, nc.y)
    else
        coord = Coord(nc.x, nc.y - distance)
    end
    for index in mesh.nodes[node].boundaryPoints
        bp = boundary.points[index]
        if abs(coord.x - bp.coord.x) < 1e-6 && abs(coord.y - bp.coord.y) < 1e-6
            return index, coord
        end
    end
    return -1, coord
end

"""
    discretise!(boundary, size_lambdas)

Discretize the zero contour of the level set into boundary points and
segments with marching squares.
"""
function discretise!(boundary::LevelSetBoundary, size_lambdas::Int)
    ls = boundary.levelSet
    mesh = ls.mesh
    nodes = mesh.nodes
    sd = ls.signedDistance
    old_len = length(boundary.points)
    npoints = 0
    empty!(boundary.segments)
    boundary.length = 0.0

    compute_mesh_status!(boundary, sd)

    for i in 1:(mesh.nElements)
        element = mesh.elements[i]
        if element.status == ELEMENT_OUTSIDE
            continue
        end

        nCut = 0
        bp1 = 0
        bp2 = 0
        bp3 = 0
        bp4 = 0

        for j in 0:3
            n1 = element.nodes[j + 1]
            n2 = element.nodes[(j == 3 ? 0 : j + 1) + 1]
            if nodes[n1].isActive || nodes[n2].isActive
                if (nodes[n1].status | nodes[n2].status) == NODE_CUT
                    d = sd[n1] / (sd[n1] - sd[n2])
                    index, coord = is_added(boundary, n1, j, d)
                    if index < 0
                        npoints = _add_point_reusing!(
                            boundary, coord, size_lambdas, npoints, old_len
                        )
                        index = npoints
                        push!(nodes[n1].boundaryPoints, index)
                        push!(nodes[n2].boundaryPoints, index)
                    end
                    nCut += 1
                    if nCut == 1
                        bp1 = index
                    elseif nCut == 2
                        bp2 = index
                    elseif nCut == 3
                        bp3 = index
                    else
                        bp4 = index
                    end
                elseif (nodes[n1].status & NODE_BOUNDARY) != 0 &&
                    (nodes[n2].status & NODE_BOUNDARY) != 0
                    index, coord = is_added(boundary, n1, 0, 0.0)
                    if index < 0
                        npoints = _add_point_reusing!(
                            boundary, coord, size_lambdas, npoints, old_len
                        )
                        index = npoints
                        push!(nodes[n1].boundaryPoints, index)
                    end
                    start = index
                    index, coord = is_added(boundary, n2, 0, 0.0)
                    if index < 0
                        npoints = _add_point_reusing!(
                            boundary, coord, size_lambdas, npoints, old_len
                        )
                        index = npoints
                        push!(nodes[n2].boundaryPoints, index)
                    end
                    segment = LevelSetBoundarySegment(start, index, i, 0.0, 0.0)
                    segment.length = segment_length(boundary, segment)
                    boundary.length += segment.length
                    push!(element.boundarySegments, length(boundary.segments) + 1)
                    push!(boundary.segments, segment)
                end
            end
        end

        if nCut == 2
            segment = LevelSetBoundarySegment(bp1, bp2, i, 0.0, 0.0)
            segment.length = segment_length(boundary, segment)
            boundary.length += segment.length
            push!(element.boundarySegments, length(boundary.segments) + 1)
            push!(boundary.segments, segment)
        elseif nCut == 1
            for j in 0:3
                node = element.nodes[j + 1]
                if (nodes[node].status & NODE_BOUNDARY) != 0
                    nAfter = element.nodes[(j == 3 ? 0 : j + 1) + 1]
                    nBefore = element.nodes[(j == 0 ? 3 : j - 1) + 1]
                    if (nodes[nAfter].status & NODE_OUTSIDE) != 0 ||
                        (nodes[nBefore].status & NODE_OUTSIDE) != 0
                        index, coord = is_added(boundary, node, 0, 0.0)
                        if index < 0
                            npoints = _add_point_reusing!(
                                boundary, coord, size_lambdas, npoints, old_len
                            )
                            index = npoints
                            push!(nodes[node].boundaryPoints, index)
                        end
                        segment = LevelSetBoundarySegment(bp1, index, i, 0.0, 0.0)
                        segment.length = segment_length(boundary, segment)
                        boundary.length += segment.length
                        push!(element.boundarySegments, length(boundary.segments) + 1)
                        push!(boundary.segments, segment)
                    end
                end
            end
        elseif nCut == 4
            lsfSum = 0.0
            for j in 1:4
                lsfSum += sd[element.nodes[j]]
            end
            status = nodes[element.nodes[1]].status
            if ((status & NODE_INSIDE) != 0 && lsfSum > 0) ||
                ((status & NODE_OUTSIDE) != 0 && lsfSum < 0)
                seg1 = LevelSetBoundarySegment(bp1, bp2, i, 0.0, 0.0)
                seg2 = LevelSetBoundarySegment(bp3, bp4, i, 0.0, 0.0)
            else
                seg1 = LevelSetBoundarySegment(bp1, bp4, i, 0.0, 0.0)
                seg2 = LevelSetBoundarySegment(bp2, bp3, i, 0.0, 0.0)
            end
            for segment in (seg1, seg2)
                segment.length = segment_length(boundary, segment)
                boundary.length += segment.length
                push!(element.boundarySegments, length(boundary.segments) + 1)
                push!(boundary.segments, segment)
            end
            element.status = lsfSum > 0 ? ELEMENT_CENTRE_INSIDE : ELEMENT_CENTRE_OUTSIDE
        elseif nCut == 0 && element.status != ELEMENT_INSIDE
            bn1 = 0
            bn2 = 0
            nBoundary = 0
            for j in 1:4
                node = element.nodes[j]
                if (nodes[node].status & NODE_BOUNDARY) != 0
                    nBoundary += 1
                    if nBoundary == 1
                        bn1 = node
                    elseif nBoundary == 2
                        bn2 = node
                    end
                end
            end
            # Degenerate elements can end up with fewer than two boundary
            # nodes (e.g. right after advection near the band edge); upstream
            # reads uninitialized memory here. Skip such elements instead of
            # crashing with a BoundsError.
            nBoundary >= 2 || continue
            index, coord = is_added(boundary, bn1, 0, 0.0)
            if index < 0
                npoints = _add_point_reusing!(
                    boundary, coord, size_lambdas, npoints, old_len
                )
                index = npoints
                push!(nodes[bn1].boundaryPoints, index)
            end
            start = index
            index, coord = is_added(boundary, bn2, 0, 0.0)
            if index < 0
                npoints = _add_point_reusing!(
                    boundary, coord, size_lambdas, npoints, old_len
                )
                index = npoints
                push!(nodes[bn2].boundaryPoints, index)
            end
            segment = LevelSetBoundarySegment(start, index, i, 0.0, 0.0)
            segment.length = segment_length(boundary, segment)
            boundary.length += segment.length
            push!(element.boundarySegments, length(boundary.segments) + 1)
            push!(boundary.segments, segment)
        end
    end

    resize!(boundary.points, npoints)
    compute_point_lengths!(boundary)
    return boundary
end

function segment_length(boundary::LevelSetBoundary, segment::LevelSetBoundarySegment)
    p1 = boundary.points[segment.start].coord
    p2 = boundary.points[segment.stop].coord
    dx = p1.x - p2.x
    dy = p1.y - p2.y
    return sqrt(dx * dx + dy * dy)
end

function compute_point_lengths!(boundary::LevelSetBoundary)
    for (k, segment) in enumerate(boundary.segments)
        for idx in (segment.start, segment.stop)
            point = boundary.points[idx]
            point.length += 0.5 * segment.length
            push!(point.segments, k)
        end
        push!(boundary.points[segment.start].neighbours, segment.stop)
        push!(boundary.points[segment.stop].neighbours, segment.start)
    end
end

"""
    compute_area_fractions!(boundary)

Compute the material area fraction of every cell from the discretized
boundary and return the total area.
"""
function compute_area_fractions!(boundary::LevelSetBoundary)
    mesh = boundary.levelSet.mesh
    boundary.area = 0.0
    for element in mesh.elements
        if (element.status & ELEMENT_INSIDE) != 0
            element.area = 1.0
        elseif (element.status & ELEMENT_OUTSIDE) != 0
            element.area = 0.0
        else
            element.area = cut_area(boundary, element)
        end
        boundary.area += element.area
    end
    return boundary.area
end

function cut_area(boundary::LevelSetBoundary, element::Element)
    mesh = boundary.levelSet.mesh
    status = (element.status & ELEMENT_CENTRE_OUTSIDE) != 0 ? NODE_OUTSIDE : NODE_INSIDE
    vertices = boundary.cut_vertices
    empty!(vertices)
    for i in 1:4
        node = element.nodes[i]
        if (mesh.nodes[node].status & status) != 0
            push!(vertices, mesh.nodes[node].coord)
        elseif (mesh.nodes[node].status & NODE_BOUNDARY) != 0
            n1 = element.nodes[i == 4 ? 1 : i + 1]
            n2 = element.nodes[i == 1 ? 4 : i - 1]
            if (mesh.nodes[n1].status & NODE_INSIDE) != 0 &&
                (mesh.nodes[n2].status & NODE_INSIDE) != 0
                push!(vertices, mesh.nodes[node].coord)
            end
        end
    end
    for segidx in element.boundarySegments
        segment = boundary.segments[segidx]
        push!(vertices, boundary.points[segment.start].coord)
        push!(vertices, boundary.points[segment.stop].coord)
    end
    area = _polygon_area!(vertices, element.coord, boundary.polygon_workspace)
    if (element.status & ELEMENT_CENTRE_OUTSIDE) != 0
        return 1.0 - area
    end
    return area
end

# Strict weak ordering for polygon vertices keyed by (angle, radius², x, y).
function _polygon_entry_less(a::NTuple{4,Float64}, b::NTuple{4,Float64})
    a[4] != b[4] && return a[4] < b[4]
    a[3] != b[3] && return a[3] < b[3]
    a[1] != b[1] && return a[1] < b[1]
    return a[2] < b[2]
end

function _polygon_area!(
    vertices::Vector{Coord}, centre::Coord, work::Vector{NTuple{4,Float64}}
)
    n = length(vertices)
    n == 0 && return 0.0
    # Cut elements can contribute a vertex twice (e.g. a boundary node that
    # is also a segment endpoint); collapse near-duplicate coordinates first
    # and cache each vertex's angle and squared radius for sorting.
    tol2 = 1.0e-18
    count = 0
    for v in vertices
        duplicate = false
        for k in 1:count
            u = work[k]
            dx = v.x - u[1]
            dy = v.y - u[2]
            if dx * dx + dy * dy <= tol2
                duplicate = true
                break
            end
        end
        duplicate && continue
        dx = v.x - centre.x
        dy = v.y - centre.y
        angle = atan(dy, dx)
        count += 1
        entry = (v.x, v.y, dx * dx + dy * dy, angle)
        if count <= length(work)
            work[count] = entry
        else
            push!(work, entry)
        end
    end
    count < 3 && return 0.0
    for i in 2:count
        item = work[i]
        j = i - 1
        while j >= 1 && _polygon_entry_less(item, work[j])
            work[j + 1] = work[j]
            j -= 1
        end
        work[j + 1] = item
    end
    area = 0.0
    for i in 1:count
        j = i == count ? 1 : i + 1
        area += work[i][1] * work[j][2]
        area -= work[j][1] * work[i][2]
    end
    return abs(0.5 * area)
end

function polygon_area(vertices::Vector{Coord}, centre::Coord)
    return _polygon_area!(vertices, centre, NTuple{4,Float64}[])
end
