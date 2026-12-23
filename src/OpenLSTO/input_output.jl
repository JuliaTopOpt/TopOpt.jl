# Reading and writing of level-set data (a port of
# `M2DO_LSM/src/input_output.cpp`). The VTK files are ASCII ParaView formats
# (rectilinear grids for the signed distance and area fractions); the TXT
# files mirror OpenLSTO's plain-text dumps.

# Zero-padded 4-digit datapoint label, as in OpenLSTO's filename convention.
_zero_pad(datapoint::Integer) = lpad(string(datapoint), 4, '0')

function _vtk_output_path(
    datapoint::Integer, base::AbstractString, directory::AbstractString
)
    name = "$(base)_$(_zero_pad(datapoint)).vtk"
    return isempty(directory) ? name : joinpath(directory, name)
end

function _txt_output_path(
    datapoint::Integer, base::AbstractString, directory::AbstractString
)
    name = "$(base)_$(_zero_pad(datapoint)).txt"
    return isempty(directory) ? name : joinpath(directory, name)
end

function _write_lines(io::IO, values)
    text = join(values, "\n")
    isempty(text) || write(io, text, "\n")
    return nothing
end

# Rectilinear-grid VTK preamble shared by the level-set and area-fraction
# writers: a (width + 1) x (height + 1) grid of unit cells in the z = 0 plane.
function _write_rectilinear_grid_header(io::IO, mesh::LevelSetMesh)
    w = mesh.width
    h = mesh.height
    println(io, "# vtk DataFile Version 3.0")
    println(io, "Para0")
    println(io, "ASCII")
    println(io, "DATASET RECTILINEAR_GRID")
    println(io, "DIMENSIONS $(w + 1) $(h + 1) 1")
    println(io, "X_COORDINATES $(w + 1) int")
    write(io, join(0:w, " "), " \n")
    println(io, "Y_COORDINATES $(h + 1) int")
    write(io, join(0:h, " "), " \n")
    println(io, "Z_COORDINATES 1 int")
    println(io, "0")
    println(io)
    return nothing
end

"""
    save_level_set_vtk(level_set, datapoint; is_velocity=false, is_gradient=false, output_directory="")
    save_level_set_vtk(level_set, filename; is_velocity=false, is_gradient=false)

Write the signed distance function of a [`LevelSet`](@ref) as a ParaView VTK
rectilinear grid, optionally including the nodal velocity and gradient fields.
"""
function save_level_set_vtk(
    level_set::LevelSet,
    datapoint::Integer;
    is_velocity=false,
    is_gradient=false,
    output_directory="",
)
    return save_level_set_vtk(
        level_set,
        _vtk_output_path(datapoint, "level-set", output_directory);
        is_velocity,
        is_gradient,
    )
end

function save_level_set_vtk(
    level_set::LevelSet, filename::AbstractString; is_velocity=false, is_gradient=false
)
    open(filename, "w") do io
        _write_rectilinear_grid_header(io, level_set.mesh)
        println(io, "POINT_DATA $(level_set.mesh.nNodes)")
        println(io, "SCALARS distance float 1")
        println(io, "LOOKUP_TABLE default")
        _write_lines(io, level_set.signedDistance)
        if is_velocity
            println(io, "SCALARS velocity float 1")
            println(io, "LOOKUP_TABLE default")
            _write_lines(io, level_set.velocity)
        end
        if is_gradient
            println(io, "SCALARS gradient float 1")
            println(io, "LOOKUP_TABLE default")
            _write_lines(io, level_set.gradient)
        end
    end
    return filename
end

"""
    save_level_set_txt(level_set, datapoint; output_directory="", is_xy=false)
    save_level_set_txt(level_set, filename; is_xy=false)

Write the signed distance, velocity, and gradient of a [`LevelSet`](@ref) as
plain text, optionally prefixed by the nodal x/y coordinates.
"""
function save_level_set_txt(
    level_set::LevelSet, datapoint::Integer; output_directory="", is_xy=false
)
    return save_level_set_txt(
        level_set, _txt_output_path(datapoint, "level-set", output_directory); is_xy
    )
end

function save_level_set_txt(level_set::LevelSet, filename::AbstractString; is_xy=false)
    sd = level_set.signedDistance
    isempty(sd) && return filename
    open(filename, "w") do io
        if is_xy
            nodes = level_set.mesh.nodes
            rows = (
                "$(nodes[i].coord.x) $(nodes[i].coord.y) $(sd[i]) " *
                "$(level_set.velocity[i]) $(level_set.gradient[i])" for i in eachindex(sd)
            )
            write(io, join(rows, "\n"), "\n")
        else
            rows = (
                "$(sd[i]) $(level_set.velocity[i]) $(level_set.gradient[i])" for
                i in eachindex(sd)
            )
            write(io, join(rows, "\n"), "\n")
        end
    end
    return filename
end

"""
    save_boundary_points_txt(boundary, datapoint; output_directory="")
    save_boundary_points_txt(boundary, filename)

Write the boundary points of a [`LevelSetBoundary`](@ref) (x, y, length) as
plain text.
"""
function save_boundary_points_txt(
    boundary::LevelSetBoundary, datapoint::Integer; output_directory=""
)
    return save_boundary_points_txt(
        boundary, _txt_output_path(datapoint, "boundary-points", output_directory)
    )
end

function save_boundary_points_txt(boundary::LevelSetBoundary, filename::AbstractString)
    isempty(boundary.points) && return filename
    open(filename, "w") do io
        rows = (
            "$(point.coord.x) $(point.coord.y) $(point.length)" for point in boundary.points
        )
        return write(io, join(rows, "\n"), "\n")
    end
    return filename
end

"""
    save_boundary_segments_txt(boundary, datapoint; output_directory="")
    save_boundary_segments_txt(boundary, filename)

Write the boundary segments of a [`LevelSetBoundary`](@ref) (each as two
coordinate pairs separated by a blank line) as plain text.
"""
function save_boundary_segments_txt(
    boundary::LevelSetBoundary, datapoint::Integer; output_directory=""
)
    return save_boundary_segments_txt(
        boundary, _txt_output_path(datapoint, "boundary-segments", output_directory)
    )
end

function save_boundary_segments_txt(boundary::LevelSetBoundary, filename::AbstractString)
    isempty(boundary.segments) && return filename
    open(filename, "w") do io
        for segment in boundary.segments
            start = boundary.points[segment.start]
            stop = boundary.points[segment.stop]
            write(
                io,
                "$(start.coord.x) $(start.coord.y)\n" *
                "$(stop.coord.x) $(stop.coord.y)\n\n",
            )
        end
    end
    return filename
end

"""
    save_area_fractions_vtk(mesh, datapoint; output_directory="")
    save_area_fractions_vtk(mesh, filename)

Write the element area fractions of a [`LevelSetMesh`](@ref) as a ParaView VTK
rectilinear grid (cell data).
"""
function save_area_fractions_vtk(
    mesh::LevelSetMesh, datapoint::Integer; output_directory=""
)
    return save_area_fractions_vtk(
        mesh, _vtk_output_path(datapoint, "area", output_directory)
    )
end

function save_area_fractions_vtk(mesh::LevelSetMesh, filename::AbstractString)
    open(filename, "w") do io
        _write_rectilinear_grid_header(io, mesh)
        println(io, "CELL_DATA $(mesh.nElements)")
        println(io, "SCALARS area float 1")
        println(io, "LOOKUP_TABLE default")
        return _write_lines(io, (element.area for element in mesh.elements))
    end
    return filename
end

"""
    save_area_fractions_txt(mesh, datapoint; output_directory="", is_xy=false)
    save_area_fractions_txt(mesh, filename; is_xy=false)

Write the element area fractions of a [`LevelSetMesh`](@ref) as plain text,
optionally prefixed by the element centre coordinates.
"""
function save_area_fractions_txt(
    mesh::LevelSetMesh, datapoint::Integer; output_directory="", is_xy=false
)
    return save_area_fractions_txt(
        mesh, _txt_output_path(datapoint, "area", output_directory); is_xy
    )
end

function save_area_fractions_txt(mesh::LevelSetMesh, filename::AbstractString; is_xy=false)
    isempty(mesh.elements) && return filename
    open(filename, "w") do io
        if is_xy
            rows = (
                "$(element.coord.x) $(element.coord.y) $(element.area)" for
                element in mesh.elements
            )
            write(io, join(rows, "\n"), "\n")
        else
            rows = ("$(element.area)" for element in mesh.elements)
            write(io, join(rows, "\n"), "\n")
        end
    end
    return filename
end

"""
    boundary_vtk(filename, boundary_points, sensitivities, neighbors)

Write boundary points and their sensitivity fields as a ParaView VTK
unstructured grid of line segments. `boundary_points` is a vector of
coordinates, `sensitivities` a vector of per-field point values, and
`neighbors` the (start, end) index pairs of the segments (1-based point
indices, as stored in `LevelSetBoundarySegment`). The connectivity written to
the file uses VTK's 0-based point indices, matching OpenLSTO's writer.
"""
function boundary_vtk(
    filename::AbstractString,
    boundary_points::AbstractVector{<:AbstractVector},
    sensitivities::AbstractVector{<:AbstractVector},
    neighbors::AbstractVector{<:AbstractVector{<:Integer}},
)
    npoints = length(boundary_points)
    npoints > 0 || throw(
        ArgumentError("boundary_vtk: boundary_points must contain at least one point")
    )
    dim = length(first(boundary_points))
    dim in (2, 3) || throw(
        ArgumentError(
            "boundary_vtk: boundary point coordinates must have 2 or 3 components; got $dim",
        ),
    )
    for (i, point) in enumerate(boundary_points)
        length(point) == dim || throw(
            DimensionMismatch(
                "boundary_vtk: boundary_points[$i] has $(length(point)) components; expected $dim",
            ),
        )
        all(isfinite, point) || throw(
            ArgumentError("boundary_vtk: boundary_points[$i] contains non-finite values"),
        )
    end
    for i in eachindex(sensitivities)
        length(sensitivities[i]) == npoints || throw(
            DimensionMismatch(
                "boundary_vtk: sensitivities[$i] has length $(length(sensitivities[i])); " *
                "expected $npoints",
            ),
        )
        all(isfinite, sensitivities[i]) || throw(
            ArgumentError("boundary_vtk: sensitivities[$i] contains non-finite values")
        )
    end
    nsegments = length(neighbors)
    for i in 1:nsegments
        length(neighbors[i]) == 2 || throw(
            DimensionMismatch(
                "boundary_vtk: neighbors[$i] must have 2 point indices; got $(length(neighbors[i]))",
            ),
        )
        for node in neighbors[i]
            (1 <= node <= npoints) || throw(
                ArgumentError(
                    "boundary_vtk: neighbors[$i] index $node is outside 1:$npoints"
                ),
            )
        end
    end
    open(filename, "w") do io
        println(io, "# vtk DataFile Version 3.0")
        println(io, "Para0")
        println(io, "ASCII")
        println(io, "DATASET UNSTRUCTURED_GRID")
        println(io, "POINTS\t$(npoints)\tdouble")
        if dim == 2
            rows = ("$(point[1])\t$(point[2])\t0" for point in boundary_points)
        else
            rows = ("$(point[1])\t$(point[2])\t$(point[3])" for point in boundary_points)
        end
        write(io, join(rows, "\n"), "\n")
        println(io, "CELLS\t$(nsegments)\t$(3 * nsegments)")
        if nsegments > 0
            rows = (
                "2\t$(neighbors[i][1] - 1)\t$(neighbors[i][2] - 1)" for i in 1:nsegments
            )
            write(io, join(rows, "\n"), "\n")
        end
        println(io, "CELL_TYPES\t$(nsegments)")
        if nsegments > 0
            write(io, repeat("3\n", nsegments))
        end
        println(io, "POINT_DATA\t$(npoints)")
        for i in eachindex(sensitivities)
            println(io, "SCALARS\tSensitivity$(i)\tdouble\t1")
            println(io, "LOOKUP_TABLE DEFAULT")
            write(io, join(sensitivities[i], "\n"), "\n")
            println(io)
        end
    end
    return true
end

"""
    write_optimisation_history_txt(objectives, constraints; output_directory="Output")

Write the optimisation history (`optimisation_history.txt` in
`output_directory`): the objective and constraint values, one row per
iteration.
"""
function write_optimisation_history_txt(
    objectives::AbstractVector{<:Real},
    constraints::AbstractVector{<:AbstractVector{<:Real}};
    output_directory::AbstractString="Output",
)
    isempty(constraints) && throw(
        ArgumentError(
            "write_optimisation_history_txt: constraints must contain at least one vector",
        ),
    )
    for j in eachindex(constraints)
        length(constraints[j]) == length(objectives) || throw(
            DimensionMismatch(
                "write_optimisation_history_txt: constraints[$j] has length " *
                "$(length(constraints[j])); expected $(length(objectives))",
            ),
        )
    end
    path = joinpath(output_directory, "optimisation_history.txt")
    mkpath(dirname(path))
    open(path, "w") do io
        for i in eachindex(objectives)
            row = "$(objectives[i]) \t $(constraints[1][i])"
            for j in 2:length(constraints)
                row *= "\t$(constraints[j][i])"
            end
            write(io, row, "\n")
        end
    end
    return path
end
