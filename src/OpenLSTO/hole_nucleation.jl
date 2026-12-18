# Hole-nucleation scheme for the compliance problem (a port of
# `projects/hole_creation/lsm_hole_insertion.hpp` and
# `projects/hole_creation/boundary_hole.hpp`). A secondary "hole" level-set
# function is built from the extrapolated nodal sensitivities; where it drops
# below zero in regions outside the narrow band, new holes are inserted into
# the primary level-set function and the result is reinitialized by the fast
# marching method.

# Material area enclosed by an arbitrary signed-distance field. The mesh is
# left untouched: each element is split into four triangles around its centre
# and clipped against the zero contour with linear edge interpolation, which
# resolves ambiguous saddle cells using the interpolated centre value.
function hole_area_fractions(mesh::LevelSetMesh, signed_distance::Vector{Float64})
    length(signed_distance) == mesh.nNodes || throw(
        DimensionMismatch(
            "hole_area_fractions: signed_distance has length $(length(signed_distance)); " *
            "expected $(mesh.nNodes)",
        ),
    )
    all(isfinite, signed_distance) || throw(
        ArgumentError("hole_area_fractions: signed_distance contains non-finite values")
    )
    area = 0.0
    for element in mesh.elements
        area += hole_cut_area(mesh, element, signed_distance)
    end
    return area
end

# Clip a triangle with vertex scalar values against the s >= 0 half-plane
# using linear interpolation along the edges, and return the clipped area.
function _clip_triangle_positive_area(
    p1::Coord, s1::Float64, p2::Coord, s2::Float64, p3::Coord, s3::Float64
)
    points = ((p1.x, p1.y), (p2.x, p2.y), (p3.x, p3.y))
    values = (s1, s2, s3)
    clipped = Tuple{Float64,Float64}[]
    for i in 1:3
        j = i == 3 ? 1 : i + 1
        ax, ay = points[i]
        bx, by = points[j]
        sa = values[i]
        sb = values[j]
        in_a = sa >= 0.0
        in_b = sb >= 0.0
        in_a && push!(clipped, (ax, ay))
        if in_a != in_b
            t = sa / (sa - sb)
            push!(clipped, (ax + t * (bx - ax), ay + t * (by - ay)))
        end
    end
    length(clipped) < 3 && return 0.0
    doubled_area = 0.0
    for i in eachindex(clipped)
        ax, ay = clipped[i]
        bx, by = clipped[i == length(clipped) ? 1 : i + 1]
        doubled_area += ax * by - bx * ay
    end
    return 0.5 * abs(doubled_area)
end

# Material area fraction of one element from its nodal signed distances.
function hole_cut_area(
    mesh::LevelSetMesh, element::Element, signed_distance::AbstractVector{<:Real}
)
    n1, n2, n3, n4 = element.nodes
    p1 = mesh.nodes[n1].coord
    p2 = mesh.nodes[n2].coord
    p3 = mesh.nodes[n3].coord
    p4 = mesh.nodes[n4].coord
    s1 = Float64(signed_distance[n1])
    s2 = Float64(signed_distance[n2])
    s3 = Float64(signed_distance[n3])
    s4 = Float64(signed_distance[n4])
    all(s -> s >= 0.0, (s1, s2, s3, s4)) && return 1.0
    all(s -> s < 0.0, (s1, s2, s3, s4)) && return 0.0
    centre = Coord((p1.x + p2.x + p3.x + p4.x) / 4, (p1.y + p2.y + p3.y + p4.y) / 4)
    sc = (s1 + s2 + s3 + s4) / 4
    clipped =
        _clip_triangle_positive_area(p1, s1, p2, s2, centre, sc) +
        _clip_triangle_positive_area(p2, s2, p3, s3, centre, sc) +
        _clip_triangle_positive_area(p3, s3, p4, s4, centre, sc) +
        _clip_triangle_positive_area(p4, s4, p1, s1, centre, sc)
    doubled =
        (p1.x * p2.y - p2.x * p1.y) +
        (p2.x * p3.y - p3.x * p2.y) +
        (p3.x * p4.y - p4.x * p3.y) +
        (p4.x * p1.y - p1.x * p4.y)
    element_area = 0.5 * abs(doubled)
    return clamp(clipped / element_area, 0.0, 1.0)
end

# Identify the nodes and elements available for hole insertion (a port of
# `hole_map`). A node is available when its signed distance is outside the
# narrow band (>= `l_band * h`) and it is active or not fixed. Returns the
# number of available elements and the node/element availability masks.
function hole_map(mesh::LevelSetMesh, level_set::LevelSet, h::Real, l_band::Real)
    nb = l_band * h
    h_index = zeros(Bool, mesh.nNodes)
    for i in eachindex(mesh.nodes)
        node = mesh.nodes[i]
        if level_set.signedDistance[i] >= nb && (node.isActive || !node.isFixed)
            h_index[i] = true
        end
    end

    h_elem = zeros(Bool, mesh.nElements)
    count = 0
    for iel in eachindex(mesh.elements)
        available = false
        for ind in 1:4
            node = mesh.elements[iel].nodes[ind]
            if level_set.signedDistance[node] >= nb &&
                (mesh.nodes[node].isActive || !mesh.nodes[node].isFixed)
                available = true
                break
            end
        end
        if available
            count += 1
            h_elem[iel] = true
        end
    end
    return count, h_index, h_elem
end

# Update the secondary hole level-set function in place (a port of
# `get_h_lsf`): for each available node, subtract the sensitivity weighted by
# the Lagrange multipliers.
function get_h_lsf!(
    h_index::Vector{Bool},
    h_nsens::Vector{Vector{Float64}},
    gammas::Vector{Float64},
    h_lsf::Vector{Float64},
)
    for inode in eachindex(h_index)
        if h_index[inode]
            for j in eachindex(gammas)
                h_lsf[inode] -= gammas[j] * h_nsens[inode][j]
            end
        end
    end
    return h_lsf
end
