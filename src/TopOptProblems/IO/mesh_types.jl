using GeometryBasics: GeometryBasics
using GeometryTypes: GeometryTypes
using ..TopOptProblems: getdh, AbstractTopOptProblem, StiffnessTopOptProblem
using Ferrite, VTKDataTypes

"""
map Ferrite cell type to VTKDataTypes cell type
"""
const ferrite_to_vtk = Dict(
    Triangle => 5,
    QuadraticTriangle => 22,
    Quadrilateral => 9,
    QuadraticQuadrilateral => 28,  # VTK_BIQUADRATIC_QUAD (9 nodes)
    SerendipityQuadraticQuadrilateral => 23,  # VTK_QUADRATIC_QUAD (8 nodes)
    Tetrahedron => 10,
    QuadraticTetrahedron => 24,
    Hexahedron => 12,
    SerendipityQuadraticHexahedron => 25,
)

"""
Converting a Ferrite grid to a VTKUnstructuredData from [VTKDataTypes](https://github.com/mohdibntarek/VTKDataTypes.jl).
"""
function VTKDataTypes.VTKUnstructuredData(grid::Ferrite.Grid{dim,C,T}) where {dim,C,T}
    celltype = get(ferrite_to_vtk, eltype(grid.cells), nothing)
    celltype === nothing && throw(
        ArgumentError(
            "Ferrite cell type $(eltype(grid.cells)) has no VTK cell type mapping."
        ),
    )
    celltypes = [celltype for _ in eachindex(grid.cells)]
    # Ferrite 1.x: `nnodes` is only defined for cell instances, not for the
    # cell Type, so call it on the first cell instead of `eltype(grid.cells)`.
    N = Ferrite.nnodes(first(grid.cells))
    connectivity = copy(reinterpret(NTuple{N,Int}, grid.cells))
    node_coords = Matrix{T}(undef, dim, length(grid.nodes))
    for (nodeidx, node) in enumerate(grid.nodes)
        for d in 1:dim
            node_coords[d, nodeidx] = node.x[d]
        end
    end
    return VTKUnstructuredData(node_coords, celltypes, connectivity)
end
function VTKDataTypes.VTKUnstructuredData(problem::AbstractTopOptProblem)
    return VTKUnstructuredData(getdh(problem).grid)
end
function VTKDataTypes.GLMesh(grid::Ferrite.Grid; kwargs...)
    return GLMesh(VTKUnstructuredData(grid); kwargs...)
end
function VTKDataTypes.GLMesh(problem::AbstractTopOptProblem; kwargs...)
    return GLMesh(VTKUnstructuredData(problem); kwargs...)
end

```
workaround taken from https://github.com/JuliaPlots/Makie.jl/issues/647
TODO: should directly convert VTKDataTypes.VTKUnstructuredData to GeometryBasics.Mesh
Do not want to spend more time on this now...
```
function GeometryBasics.Mesh(glmesh::GeometryTypes.GLNormalVertexcolorMesh)
    newverts = collect(reinterpret(GeometryBasics.Point{3,Float32}, glmesh.vertices))
    newfaces = collect(
        reinterpret(
            GeometryBasics.NgonFace{3,GeometryBasics.OffsetInteger{-1,UInt32}}, glmesh.faces
        ),
    )
    newnormals = collect(reinterpret(GeometryBasics.Vec{3,Float32}, glmesh.normals))
    newcolors = collect(reinterpret(GeometryBasics.Vec{4,Float32}, glmesh.color))
    return GeometryBasics.MetaMesh(newverts, newfaces; normals=newnormals, color=newcolors)
end

"""
Get mesh of the topopt problem with a given topology indicator vector
"""
function GeometryBasics.Mesh(
    problem::AbstractTopOptProblem, topology::AbstractVector; kwargs...
)
    mesh = VTKUnstructuredData(problem)
    ncells = length(mesh.cell_types)
    length(topology) == ncells || throw(
        DimensionMismatch(
            "topology has length $(length(topology)); expected $(ncells) cells."
        ),
    )
    mask = topology .>= 0.5
    inds = findall(!, mask)
    deleteat!(mesh.cell_connectivity, inds)
    deleteat!(mesh.cell_types, inds)
    kept_topology = collect(topology[mask])
    mesh.cell_data["topology"] = kept_topology
    glmesh = GLMesh(mesh; color="topology", kwargs...)
    return GeometryBasics.Mesh(glmesh)
end
