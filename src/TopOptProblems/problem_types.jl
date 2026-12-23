using Ferrite: Cell

"""
    abstract type StiffnessTopOptProblem{dim, T} <: AbstractTopOptProblem end

An abstract stiffness topology optimization problem. All subtypes must have the following fields:
- `ch`: a `Ferrite.ConstraintHandler` struct
- `metadata`: Metadata having various cell-node-dof relationships
"""
abstract type StiffnessTopOptProblem{dim,T} <: AbstractTopOptProblem end

# Fallbacks
"""
    getdim(problem::StiffnessTopOptProblem)

Return the spatial dimension of the problem.
"""
getdim(::StiffnessTopOptProblem{dim,T}) where {dim,T} = dim

"""
    floattype(problem::StiffnessTopOptProblem)

Return the number type used for the problem's coordinates and computations.
"""
floattype(::StiffnessTopOptProblem{dim,T}) where {dim,T} = T
getE(p::StiffnessTopOptProblem) = p.E
getν(p::StiffnessTopOptProblem) = p.ν

"""
    getplanestress(p::StiffnessTopOptProblem)

Return `true` if the problem uses the plane-stress constitutive law
`λ = Eν/(1 - ν²)`, and `false` for plane strain
`λ = Eν/((1 + ν)(1 - 2ν))`. The shear modulus is the same in both cases.
Defaults to `false`.
"""
getplanestress(::StiffnessTopOptProblem) = false

"""
    getrectgrid(problem::StiffnessTopOptProblem)

Return the underlying [`RectilinearGrid`](@ref) for problems defined on one,
and `nothing` otherwise.
"""
getrectgrid(::StiffnessTopOptProblem) = nothing

"""
    getdomainmask(problem::AbstractTopOptProblem)

Return a `BitVector` marking cells that belong to the design domain (`true`)
and cells excluded from it (`false`), or `nothing` when every cell is active.
"""
getdomainmask(::AbstractTopOptProblem) = nothing

"""
    YoungsModulus(p::StiffnessTopOptProblem)

Return the Young's modulus of a structural topology optimization problem.
"""
YoungsModulus(p::StiffnessTopOptProblem) = getE(p)

"""
    PoissonRatio(p::StiffnessTopOptProblem)

Return the Poisson's ratio of a structural topology optimization problem.
"""
PoissonRatio(p::StiffnessTopOptProblem) = getν(p)
getgeomorder(p::StiffnessTopOptProblem) = nnodespercell(p) in (9, 27) ? 2 : 1
getdensity(::StiffnessTopOptProblem{dim,T}) where {dim,T} = T(0)
getmetadata(p::StiffnessTopOptProblem) = p.metadata

"""
    getdh(problem::StiffnessTopOptProblem)

Return the `Ferrite.DofHandler` of the problem.
"""
getdh(p::StiffnessTopOptProblem) = p.ch.dh

"""
    getcloaddict(problem::StiffnessTopOptProblem)

Return the concentrated-load dictionary (node index => load vector).
"""
getcloaddict(p::StiffnessTopOptProblem{dim,T}) where {dim,T} = Dict{Int,Vector{T}}()

"""
    getpressuredict(problem::StiffnessTopOptProblem)

Return the pressure-load dictionary (faceset name => pressure value).
"""
getpressuredict(p::StiffnessTopOptProblem{dim,T}) where {dim,T} = Dict{String,T}()

"""
    getfacesets(problem::StiffnessTopOptProblem)

Return the face sets of the problem's grid.
"""
function getfacesets(p::StiffnessTopOptProblem{dim,T}) where {dim,T}
    return Dict{String,Set{Ferrite.FacetIndex}}()
end
Ferrite.getncells(problem::StiffnessTopOptProblem) = Ferrite.getncells(getdh(problem).grid)

"""
    PointLoadCantilever{dim, T, N, M} <: StiffnessTopOptProblem{dim, T}

A cantilever beam problem with a point load applied at the free end. Available
in 2D and 3D.

```
///**********************************
///*                                *
///*                                * |
///*                                * |
///********************************** v


struct PointLoadCantilever{dim, T, N, M} <: StiffnessTopOptProblem{dim, T}
    rect_grid::RectilinearGrid{dim, T, N, M}
    E::T
    ν::T
    ch::ConstraintHandler{<:DofHandler, T}
    force::T
    force_dof::Integer
    metadata::Metadata
end
```

- `dim`: dimension of the problem
- `T`: number type for computations and coordinates
- `N`: number of nodes in a cell of the grid
- `M`: number of faces in a cell of the grid
- `rect_grid`: a RectilinearGrid struct
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the center right of the cantilever beam (positive is downward)
- `force_dof`: dof number at which the force is applied
- `ch`: a `Ferrite.ConstraintHandler` struct
- `metadata`: Metadata having various cell-node-dof relationships
"""
struct PointLoadCantilever{
    dim,
    T,
    N,
    M,
    Tr<:RectilinearGrid{dim,T,N,M},
    Tc<:ConstraintHandler{<:DofHandler,T},
    Tf<:Integer,
    Tm<:Metadata,
} <: StiffnessTopOptProblem{dim,T}
    rect_grid::Tr
    E::T
    ν::T
    ch::Tc
    force::T
    force_dof::Tf
    metadata::Tm
    planestress::Bool
end
function PointLoadCantilever(rect_grid, E, ν, ch, force, force_dof, metadata)
    return PointLoadCantilever(rect_grid, E, ν, ch, force, force_dof, metadata, false)
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::PointLoadCantilever)
    return println(io, "TopOpt point load cantilever beam problem")
end
getplanestress(p::PointLoadCantilever) = p.planestress

"""
    PointLoadCantilever(nels::NTuple{dim,Int}, sizes::NTuple{dim}, E, ν, force; celltype=:Linear) where {dim}

- `dim`: dimension of the problem
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the center right of the cantilever beam (positive is downward)
- `nels`: number of elements in each direction, a 2-tuple for 2D problems and a 3-tuple for 3D problems
- `sizes`: the size of each element in each direction, a 2-tuple for 2D problems and a 3-tuple for 3D problems
- `celltype`: can be either `:Linear` or `:Quadratic` to determine the order of the geometric and field basis functions and element type. Only isoparametric elements are supported for now.
- `planestress`: use the plane-stress constitutive law (`true`) or plane strain (`false`, default) for 2D problems.

Example:
```
nels = (60,20);
sizes = (1.0,1.0);
E = 1.0;
ν = 0.3;
force = 1.0;

# Linear elements and linear basis functions
celltype = :Linear

# Quadratic elements and quadratic basis functions
#celltype = :Quadratic

problem = PointLoadCantilever(nels, sizes, E, ν, force; celltype)
```
"""
function PointLoadCantilever(
    nels::NTuple{dim,Int},
    sizes::NTuple{dim},
    E=1.0,
    ν=0.3,
    force=1.0;
    celltype::Symbol=:Linear,
    planestress::Bool=false,
) where {dim}
    return _PointLoadCantilever(
        _celltype_tag(celltype), nels, sizes, E, ν, force, planestress
    )
end
function _single_nodeset_node(grid, setname::AbstractString)
    nodes = getnodeset(grid, setname)
    length(nodes) == 1 || throw(
        ArgumentError(
            "Expected exactly one node in nodeset $(repr(setname)), found $(length(nodes)). Check that the mesh supports a unique load node at the geometric midpoint.",
        ),
    )
    return only(nodes)
end

function _PointLoadCantilever(
    ::Val{CellType},
    nels::NTuple{dim,Int},
    sizes::NTuple{dim},
    E=1.0,
    ν=0.3,
    force=1.0,
    planestress::Bool=false,
) where {dim,CellType}
    CellType === :Quadratic &&
        dim !== 2 &&
        throw(
            ArgumentError(
                "Quadratic elements are only supported in 2D; got a $(dim)D problem."
            ),
        )
    iseven(nels[2]) && (length(nels) < 3 || iseven(nels[3])) || throw(
        ArgumentError(
            "Grid does not have an even number of elements along the y and/or z axes."
        ),
    )

    T = float(promote_type(eltype(sizes), typeof(E), typeof(ν), typeof(force)))
    if CellType === :Linear
        rect_grid = RectilinearGrid(nels, T.(sizes); celltype=:Linear)
    else
        rect_grid = RectilinearGrid(nels, T.(sizes); celltype=:Quadratic)
    end

    if haskey(rect_grid.grid.facetsets, "fixed_all")
        pop!(rect_grid.grid.facetsets, "fixed_all")
    end
    #addfaceset!(rect_grid.grid, "fixed_all", x -> left(rect_grid, x));
    addnodeset!(rect_grid.grid, "fixed_all", x -> left(rect_grid, x))

    if haskey(rect_grid.grid.nodesets, "down_force")
        pop!(rect_grid.grid.nodesets, "down_force")
    end
    if dim == 2
        addnodeset!(
            rect_grid.grid, "down_force", x -> right(rect_grid, x) && middley(rect_grid, x)
        )
    else
        addnodeset!(
            rect_grid.grid,
            "down_force",
            x -> right(rect_grid, x) && middley(rect_grid, x) && middlez(rect_grid, x),
        )
    end

    # Create displacement field u
    dh = DofHandler(rect_grid.grid)
    refshape = Ferrite.getrefshape(eltype(rect_grid.grid.cells))
    if CellType === :Linear
        ip = Lagrange{refshape,1}()
        add!(dh, :u, ip^dim) # Add a displacement field
    else
        ip = Lagrange{refshape,2}()
        add!(dh, :u, ip^dim) # Add a displacement field        
    end
    close!(dh)

    ch = ConstraintHandler(T, dh)

    #dbc = Dirichlet(:u, getfacetset(rect_grid.grid, "fixed_all"), (x,t) -> zeros(T, dim), collect(1:dim))
    dbc = Dirichlet(
        :u, getnodeset(rect_grid.grid, "fixed_all"), (x, t) -> zeros(T, dim), collect(1:dim)
    )
    add!(ch, dbc)
    close!(ch)
    t = T(0)
    update!(ch, t)

    metadata = Metadata(dh)

    fnode = _single_nodeset_node(rect_grid.grid, "down_force")
    node_dofs = metadata.node_dofs
    force_dof = node_dofs[2, fnode]

    N = nnodespercell(rect_grid)
    M = nfacespercell(rect_grid)

    return PointLoadCantilever(rect_grid, E, ν, ch, force, force_dof, metadata, planestress)
end

"""
    HalfMBB{dim, T, N, M} <: StiffnessTopOptProblem{dim, T}

The half Messerschmitt-Bölkow-Blohm (MBB) beam problem with a point load at
the top-left corner. Available in 2D and 3D.

```
 |
 |
 v
O*********************************
O*                               *
O*                               *
O*                               *
O*********************************
                                 O


struct HalfMBB{dim, T, N, M} <: StiffnessTopOptProblem{dim, T}
    rect_grid::RectilinearGrid{dim, T, N, M}
    E::T
    ν::T
    ch::ConstraintHandler{<:DofHandler, T}
    force::T
    force_dof::Integer
    metadata::Metadata
end
```

- `dim`: dimension of the problem
- `T`: number type for computations and coordinates
- `N`: number of nodes in a cell of the grid
- `M`: number of faces in a cell of the grid
- `rect_grid`: a RectilinearGrid struct
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the top left of half the MBB (positive is downward)
- `force_dof`: dof number at which the force is applied
- `ch`: a `Ferrite.ConstraintHandler` struct
- `metadata`: Metadata having various cell-node-dof relationships
"""
struct HalfMBB{
    dim,
    T,
    N,
    M,
    Tr<:RectilinearGrid{dim,T,N,M},
    Tc<:ConstraintHandler{<:DofHandler,T},
    Tf<:Integer,
    Tm<:Metadata,
} <: StiffnessTopOptProblem{dim,T}
    rect_grid::Tr
    E::T
    ν::T
    ch::Tc
    force::T
    force_dof::Tf
    metadata::Tm
    planestress::Bool
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::HalfMBB)
    return println(io, "TopOpt half MBB problem")
end
getplanestress(p::HalfMBB) = p.planestress

"""
    HalfMBB(nels::NTuple{dim,Int}, sizes::NTuple{dim}, E, ν, force; celltype=:Linear) where {dim}

- `dim`: dimension of the problem
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the top left of half the MBB (positive is downward)
- `nels`: number of elements in each direction, a 2-tuple for 2D problems and a 3-tuple for 3D problems
- `sizes`: the size of each element in each direction, a 2-tuple for 2D problems and a 3-tuple for 3D problems
- `celltype`: can be either `:Linear` or `:Quadratic` to determine the order of the geometric and field basis functions and element type. Only isoparametric elements are supported for now.
- `planestress`: use the plane-stress constitutive law (`true`) or plane strain (`false`, default) for 2D problems.

Example:
```
nels = (60,20);
sizes = (1.0,1.0);
E = 1.0;
ν = 0.3;
force = -1.0;

# Linear elements and linear basis functions
celltype = :Linear

# Quadratic elements and quadratic basis functions
#celltype = :Quadratic

problem = HalfMBB(nels, sizes, E, ν, force; celltype)
```
"""
function HalfMBB(
    nels::NTuple{dim,Int},
    sizes::NTuple{dim},
    E=1.0,
    ν=0.3,
    force=1.0;
    celltype::Symbol=:Linear,
    planestress::Bool=false,
) where {dim}
    return _HalfMBB(_celltype_tag(celltype), nels, sizes, E, ν, force, planestress)
end
function _HalfMBB(
    ::Val{CellType},
    nels::NTuple{dim,Int},
    sizes::NTuple{dim},
    E=1.0,
    ν=0.3,
    force=1.0,
    planestress::Bool=false,
) where {dim,CellType}
    CellType === :Quadratic &&
        dim !== 2 &&
        throw(
            ArgumentError(
                "Quadratic elements are only supported in 2D; got a $(dim)D problem."
            ),
        )
    T = float(promote_type(eltype(sizes), typeof(E), typeof(ν), typeof(force)))
    if CellType === :Linear
        rect_grid = RectilinearGrid(nels, T.(sizes); celltype=:Linear)
    else
        rect_grid = RectilinearGrid(nels, T.(sizes); celltype=:Quadratic)
    end

    if haskey(rect_grid.grid.facetsets, "fixed_u1")
        pop!(rect_grid.grid.facetsets, "fixed_u1")
    end
    #addfaceset!(rect_grid.grid, "fixed_u1", x -> left(rect_grid, x));
    addnodeset!(rect_grid.grid, "fixed_u1", x -> left(rect_grid, x))

    if haskey(rect_grid.grid.nodesets, "fixed_u2")
        pop!(rect_grid.grid.nodesets, "fixed_u2")
    end
    addnodeset!(
        rect_grid.grid, "fixed_u2", x -> bottom(rect_grid, x) && right(rect_grid, x)
    )

    if haskey(rect_grid.grid.nodesets, "down_force")
        pop!(rect_grid.grid.nodesets, "down_force")
    end
    if dim == 2
        addnodeset!(
            rect_grid.grid, "down_force", x -> top(rect_grid, x) && left(rect_grid, x)
        )
    else
        addnodeset!(
            rect_grid.grid,
            "down_force",
            x -> top(rect_grid, x) && left(rect_grid, x) && middlez(rect_grid, x),
        )
    end

    # Create displacement field u
    dh = DofHandler(rect_grid.grid)
    refshape = Ferrite.getrefshape(eltype(rect_grid.grid.cells))
    if CellType === :Linear
        ip = Lagrange{refshape,1}()
        add!(dh, :u, ip^dim)
    else
        ip = Lagrange{refshape,2}()
        add!(dh, :u, ip^dim)
    end
    close!(dh)

    ch = ConstraintHandler(T, dh)
    #dbc1 = Dirichlet(:u, getfacetset(rect_grid.grid, "fixed_u1"), (x,t)->T[0], [1])
    dbc1 = Dirichlet(:u, getnodeset(rect_grid.grid, "fixed_u1"), (x, t) -> T[0], [1])
    add!(ch, dbc1)
    dbc2 = Dirichlet(:u, getnodeset(rect_grid.grid, "fixed_u2"), (x, t) -> T[0], [2])
    add!(ch, dbc2)
    close!(ch)

    t = T(0)
    update!(ch, t)

    metadata = Metadata(dh)

    fnode = _single_nodeset_node(rect_grid.grid, "down_force")
    node_dofs = metadata.node_dofs
    force_dof = node_dofs[2, fnode]

    N = nnodespercell(rect_grid)
    M = nfacespercell(rect_grid)

    return HalfMBB(rect_grid, E, ν, ch, force, force_dof, metadata, planestress)
end

nnodespercell(p::Union{PointLoadCantilever,HalfMBB}) = nnodespercell(p.rect_grid)
function getcloaddict(p::Union{PointLoadCantilever{dim,T},HalfMBB{dim,T}}) where {dim,T}
    f = zeros(T, dim)
    f[2] = -p.force
    fnode = _single_nodeset_node(p.rect_grid.grid, "down_force")
    return Dict{Int,Vector{T}}(fnode => f)
end

"""
    LBeam{T, N, M} <: StiffnessTopOptProblem{2, T}

An L-shaped beam problem with a point load at the free end of the lower slab.
Always 2D.

```
////////////
............
.          .
.          .
.          . 
.          .                    
.          ......................
.                               .
.                               . 
.                               . |
................................. v
                                force

struct LBeam{T, N, M} <: StiffnessTopOptProblem{2, T}
    E::T
    ν::T
    ch::ConstraintHandler{<:DofHandler, T}
    force::T
    force_dof::Integer
    metadata::Metadata
end
```

- `T`: number type for computations and coordinates
- `N`: number of nodes in a cell of the grid
- `M`: number of faces in a cell of the grid
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the center right of the cantilever beam (positive is downward)
- `force_dof`: dof number at which the force is applied
- `ch`: a `Ferrite.ConstraintHandler` struct
- `metadata`: Metadata having various cell-node-dof relationships
"""
struct LBeam{T,N,M,Tc<:ConstraintHandler{<:DofHandler,T},Tf<:Integer,Tm<:Metadata} <:
       StiffnessTopOptProblem{2,T}
    E::T
    ν::T
    ch::Tc
    force::T
    force_dof::Tf
    metadata::Tm
    planestress::Bool
    mesh::Symbol
    rect_grid::Union{Nothing,RectilinearGrid}
    domain_mask::Union{Nothing,BitVector}
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::LBeam)
    return println(io, "TopOpt L-beam problem")
end
getplanestress(p::LBeam) = p.planestress

"""
    LBeam(::Type{T}=Float64; celltype=:Linear, length = 100, height = 100, upperslab = 50, lowerslab = 50, E = 1.0, ν = 0.3, force = 1.0, load_width = nothing) where {T}

- `T`: number type for computations and coordinates
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the center right of the cantilever beam (positive is downward)
- `load_width`: if an integer `w ≥ 1`, the force is distributed equally over
  `w` consecutive nodes of the right edge centered on the midpoint, instead of
  the default single midpoint node. Distributing the load removes the
  point-load stress singularity, which otherwise dominates stress-based
  optimization (a mesh-dependent artifact of load introduction, not of the
  topology).
- `length`, `height`, `upperslab` and `lowerslab` are explained in [`LGrid`](@ref).
- `celltype`: can be either `:Linear` or `:Quadratic` to determine the order of the geometric and field basis functions and element type. Only isoparametric elements are supported for now.
- `planestress`: use the plane-stress constitutive law (`true`) or plane strain (`false`, default) for 2D problems.
- `mesh`: `:lshape` (default) builds an L-shaped `LGrid` with the missing upper-right corner removed from the mesh. `:rectangle` builds a full `length × height` `RectilinearGrid` and marks the upper-right corner as excluded domain in `domain_mask`; both density-based and level-set representations can use the excluded cells via [`getdomainmask`](@ref). Supports and loads represent the same L-shaped domain in both modes.

Examples:
```
E = 1.0;
ν = 0.3;
force = 1.0;

# Linear elements and linear basis functions
celltype = :Linear

# Quadratic elements and quadratic basis functions
#celltype = :Quadratic

problem = LBeam(E = E, ν = ν, force = force)
problem_rect = LBeam(E = E, ν = ν, force = force, mesh = :rectangle)
```
"""
function LBeam(
    (::Type{T})=Float64;
    celltype::Symbol=:Linear,
    length=100,
    height=100,
    upperslab=50,
    lowerslab=50,
    E=1.0,
    ν=0.3,
    force=1.0,
    load_width=nothing,
    planestress::Bool=false,
    mesh::Symbol=:lshape,
) where {T}
    return _LBeam(
        _celltype_tag(celltype),
        T;
        length=length,
        height=height,
        upperslab=upperslab,
        lowerslab=lowerslab,
        E=E,
        ν=ν,
        force=force,
        load_width=load_width,
        planestress=planestress,
        mesh=mesh,
    )
end
function _LBeam(
    ::Val{CellType},
    ::Type{T};
    length=100,
    height=100,
    upperslab=50,
    lowerslab=50,
    E=1.0,
    ν=0.3,
    force=1.0,
    load_width=nothing,
    planestress::Bool=false,
    mesh::Symbol=:lshape,
) where {CellType,T}
    mesh in (:lshape, :rectangle) ||
        throw(ArgumentError("LBeam: mesh must be :lshape or :rectangle, got :$mesh."))
    if mesh === :rectangle
        return _rectangle_LBeam(
            Val(CellType),
            T;
            length=length,
            height=height,
            upperslab=upperslab,
            lowerslab=lowerslab,
            E=E,
            ν=ν,
            force=force,
            load_width=load_width,
            planestress=planestress,
        )
    end

    # Create displacement field u
    grid = LGrid(
        T;
        celltype=CellType,
        length=length,
        height=height,
        upperslab=upperslab,
        lowerslab=lowerslab,
        load_width=load_width,
    )

    dh = DofHandler(grid)
    refshape = Ferrite.getrefshape(eltype(grid.cells))
    if CellType === :Linear
        ip = Lagrange{refshape,1}()
        add!(dh, :u, ip^2)
    else
        ip = Lagrange{refshape,2}()
        add!(dh, :u, ip^2)
    end
    close!(dh)

    ch = ConstraintHandler(T, dh)
    dbc = Dirichlet(:u, getfacetset(grid, "top"), (x, t) -> T[0, 0], [1, 2])
    add!(ch, dbc)
    close!(ch)

    t = T(0)
    update!(ch, t)

    metadata = Metadata(dh)

    fnode = Tuple(getnodeset(grid, "load"))[1]
    node_dofs = metadata.node_dofs
    force_dof = node_dofs[2, fnode]

    N = nnodes(eltype(grid.cells))
    M = Ferrite.nfacets(Ferrite.getrefshape(eltype(grid.cells)))
    return LBeam{T,N,M,typeof(ch),typeof(force_dof),typeof(metadata)}(
        E, ν, ch, force, force_dof, metadata, planestress, :lshape, nothing, nothing
    )
end

function _rectangle_LBeam(
    ::Val{CellType},
    ::Type{T};
    length=100,
    height=100,
    upperslab=50,
    lowerslab=50,
    E=1.0,
    ν=0.3,
    force=1.0,
    load_width=nothing,
    planestress::Bool=false,
) where {CellType,T}
    isinteger(length) &&
    isinteger(height) &&
    isinteger(upperslab) &&
    isinteger(lowerslab) || throw(
        ArgumentError(
            "LBeam(mesh=:rectangle): length, height, upperslab, and lowerslab must be integers.",
        ),
    )
    nelx = Int(length)
    nely = Int(height)
    ux = Int(upperslab)
    ly = Int(lowerslab)
    nelx > ux > 0 && nely > ly > 0 || throw(
        ArgumentError(
            "LBeam(mesh=:rectangle): need length > upperslab > 0 and height > lowerslab > 0, got length=$length, height=$height, upperslab=$upperslab, lowerslab=$lowerslab.",
        ),
    )

    rect_grid = RectilinearGrid((nelx, nely), (one(T), one(T)); celltype=CellType)
    grid = rect_grid.grid
    xmax = T(nelx)
    ymax = T(nely)
    ux_t = T(ux)
    ly_t = T(ly)
    tol = T(1e-10)

    addnodeset!(grid, "support", x -> abs(x[2] - ymax) <= tol && x[1] <= ux_t + tol)
    right_nodes = Int[
        i for (i, node) in enumerate(grid.nodes) if
        abs(node.x[1] - xmax) <= tol && node.x[2] <= ly_t + tol
    ]
    sort!(right_nodes; by=i -> Float64(grid.nodes[i].x[2]))
    order = CellType === :Linear ? 1 : 2
    midpoint_row = order * round(Int, ly / 2) + 1
    1 <= midpoint_row <= Base.length(right_nodes) || throw(
        ArgumentError(
            "LBeam(mesh=:rectangle): load midpoint row $midpoint_row is outside the right edge of the lower slab.",
        ),
    )
    load_nodes = Int[]
    if load_width === nothing
        push!(load_nodes, right_nodes[midpoint_row])
    else
        load_width isa Integer && load_width >= 1 ||
            throw(ArgumentError("load_width must be a positive integer, got $load_width"))
        first_index = max(1, midpoint_row - load_width ÷ 2)
        last_index = min(Base.length(right_nodes), first_index + load_width - 1)
        append!(load_nodes, right_nodes[first_index:last_index])
    end
    haskey(grid.nodesets, "load") && pop!(grid.nodesets, "load")
    grid.nodesets["load"] = Set{Int}(load_nodes)

    dh = DofHandler(grid)
    refshape = Ferrite.getrefshape(eltype(grid.cells))
    ip = CellType === :Linear ? Lagrange{refshape,1}() : Lagrange{refshape,2}()
    add!(dh, :u, ip^2)
    close!(dh)

    ch = ConstraintHandler(T, dh)
    dbc = Dirichlet(:u, getnodeset(grid, "support"), (x, t) -> T[0, 0], [1, 2])
    add!(ch, dbc)
    close!(ch)
    update!(ch, zero(T))

    metadata = Metadata(dh)
    force_dof = metadata.node_dofs[2, first(load_nodes)]

    mask = BitVector(undef, Ferrite.getncells(grid))
    for (k, cell) in enumerate(grid.cells)
        cx = sum(Float64(grid.nodes[n].x[1]) for n in cell.nodes) / Base.length(cell.nodes)
        cy = sum(Float64(grid.nodes[n].x[2]) for n in cell.nodes) / Base.length(cell.nodes)
        mask[k] = !(cx > Float64(ux) && cy > Float64(ly))
    end

    N = nnodes(eltype(grid.cells))
    M = Ferrite.nfacets(Ferrite.getrefshape(eltype(grid.cells)))
    return LBeam{T,N,M,typeof(ch),typeof(force_dof),typeof(metadata)}(
        E, ν, ch, force, force_dof, metadata, planestress, :rectangle, rect_grid, mask
    )
end

function boundingbox(nodes::Vector{Node{dim,T}}) where {dim,T}
    xmin1 = minimum(n -> n.x[1], nodes)
    xmax1 = maximum(n -> n.x[1], nodes)
    xmin2 = minimum(n -> n.x[2], nodes)
    xmax2 = maximum(n -> n.x[2], nodes)
    if dim === 2
        return ((xmin1, xmin2), (xmax1, xmax2))
    else
        xmin3 = minimum(n -> n.x[3], nodes)
        xmax3 = maximum(n -> n.x[3], nodes)
        return ((xmin1, xmin2, xmin3), (xmax1, xmax2, xmax3))
    end
end

function boundingbox(grid::Ferrite.Grid{dim}) where {dim}
    return boundingbox(grid.nodes)
end

function _cluster_coordinates(values)
    vals = sort!(collect(values))
    isempty(vals) && return vals
    tol = 100 * eps(eltype(vals)) * max(one(eltype(vals)), maximum(abs, vals))
    clusters = similar(vals, 0)
    for value in vals
        if isempty(clusters) || abs(value - last(clusters)) > tol
            push!(clusters, value)
        end
    end
    return clusters
end

"""
    RectilinearTopology(problem, topology=ones(getncells(problem)))

Reshape a cell topology vector from a 2D rectilinear problem into a matrix
indexed as `(y, x)`. Linear and quadratic rectilinear grids are supported,
including grids with non-unit element sizes. Only 2D problems are supported.
"""
function RectilinearTopology(b)
    return RectilinearTopology(b, ones(floattype(b), getncells(getdh(b).grid)))
end

function _nearest_coord_index(coords::AbstractVector{<:Real}, value::Real)
    pos = searchsortedlast(coords, value)
    pos == 0 && return 1
    pos >= length(coords) && return length(coords)
    return abs(coords[pos] - value) <= abs(coords[pos + 1] - value) ? pos : pos + 1
end

function RectilinearTopology(b, topology)
    dim = getdim(b)
    dim == 2 || throw(
        ArgumentError(
            "RectilinearTopology only supports 2D problems; got a $(dim)D problem."
        ),
    )
    go = getgeomorder(b)
    go in (1, 2) || throw(ArgumentError("Unsupported geometry order $go."))

    grid = getdh(b).grid
    xcoords = _cluster_coordinates(node.x[1] for node in grid.nodes)
    ycoords = _cluster_coordinates(node.x[2] for node in grid.nodes)
    (length(xcoords) - 1) % go == 0 && (length(ycoords) - 1) % go == 0 ||
        throw(ArgumentError("Grid coordinates are not compatible with geometry order $go."))
    nels_x = (length(xcoords) - 1) ÷ go
    nels_y = (length(ycoords) - 1) ÷ go
    prod((nels_x, nels_y)) == getncells(grid) || throw(
        ArgumentError(
            "RectilinearTopology requires a rectilinear grid with uniform cells."
        ),
    )
    length(topology) == getncells(grid) || throw(
        ArgumentError(
            "topology has length $(length(topology)); expected $(getncells(grid))."
        ),
    )

    new_topology = zeros(eltype(topology), prod((nels_x, nels_y)))
    for (i, cell) in enumerate(grid.cells)
        x = minimum(grid.nodes[node].x[1] for node in cell.nodes)
        y = minimum(grid.nodes[node].x[2] for node in cell.nodes)
        ix = (_nearest_coord_index(xcoords, x) - 1) ÷ go + 1
        iy = (_nearest_coord_index(ycoords, y) - 1) ÷ go + 1
        new_topology[ix + (iy - 1) * nels_x] = topology[i]
    end
    return copy(reshape(new_topology, (nels_x, nels_y))')
end

nnodespercell(p::LBeam{T,N}) where {T,N} = N
getdim(::LBeam) = 2
function getcloaddict(p::LBeam{T}) where {T}
    load_nodes = getnodeset(getdh(p).grid, "load")
    # Equal split of the resultant force over the load node(s); one node
    # unless the grid was built with `load_width` (distributed load).
    f = T[0, -p.force / length(load_nodes)]
    return Dict{Int,Vector{T}}(n => copy(f) for n in load_nodes)
end

"""
    TieBeam{T, N, M} <: StiffnessTopOptProblem{2, T}

A tie-beam problem with distributed loading on specified elements. Always 2D.

```
                                                               1
                                                               
                                                              OOO
                                                              ...
                                                              . .
                                                           4  . . 
                                30                            . .   
/ . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . <-
/ .                                                                 . <- 2 f 
/ .    3                                                            . <- 
/ . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . <-
                                                              ^^^
                                                              |||
                                                              1 f

struct TieBeam{T, N, M} <: StiffnessTopOptProblem{2, T}
    E::T
    ν::T
    force::T
    ch::ConstraintHandler{<:DofHandler, T}
    metadata::Metadata
end
```

- `T`: number type for computations and coordinates
- `N`: number of nodes in a cell of the grid
- `M`: number of faces in a cell of the grid
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the center right of the cantilever beam (positive is downward)
- `ch`: a `Ferrite.ConstraintHandler` struct
- `metadata`: Metadata having various cell-node-dof relationships
"""
struct TieBeam{T,N,M,Tc<:ConstraintHandler{<:DofHandler,T},Tm<:Metadata} <:
       StiffnessTopOptProblem{2,T}
    E::T
    ν::T
    force::T
    ch::Tc
    metadata::Tm
    planestress::Bool
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::TieBeam)
    return println(io, "TopOpt tie-beam problem")
end
getplanestress(p::TieBeam) = p.planestress

"""
    TieBeam(::Type{T} = Float64; celltype=:Linear, refine = 1, force = T(1), E = T(1), ν = T(0.3)) where {T}

- `T`: number type for computations and coordinates
- `E`: Young's modulus
- `ν`: Poisson's ration
- `force`: force at the center right of the cantilever beam (positive is downward)
- `refine`: an integer value of 1 or greater that specifies the mesh refinement extent. A value of 1 gives the standard tie-beam problem in literature.
- `celltype`: can be either `:Linear` or `:Quadratic` to determine the order of the geometric and field basis functions and element type. Only isoparametric elements are supported for now.
- `planestress`: use the plane-stress constitutive law (`true`) or plane strain (`false`, default) for 2D problems.
"""
function TieBeam(
    (::Type{T})=Float64;
    celltype::Symbol=:Linear,
    refine=1,
    force=T(1),
    E=T(1),
    ν=T(0.3),
    planestress::Bool=false,
) where {T}
    return _TieBeam(
        _celltype_tag(celltype), T; refine=refine, force=force, E=E, ν=ν, planestress
    )
end
function _TieBeam(
    ::Val{CellType},
    ::Type{T};
    refine=1,
    force=T(1),
    E=T(1),
    ν=T(0.3),
    planestress::Bool=false,
) where {T,CellType}
    grid = TieBeamGrid(T; celltype=CellType, refine=refine)

    dh = DofHandler(grid)
    refshape = Ferrite.getrefshape(eltype(grid.cells))
    if CellType === :Linear
        ip = Lagrange{refshape,1}()
        add!(dh, :u, ip^2)
    else
        ip = Lagrange{refshape,2}()
        add!(dh, :u, ip^2)
    end
    close!(dh)

    ch = ConstraintHandler(T, dh)
    dbc1 = Dirichlet(:u, getfacetset(grid, "leftfixed"), (x, t) -> T[0, 0], [1, 2])
    add!(ch, dbc1)
    # Roller on top of the column (the "OOO" in the diagram): u_y = 0, u_x free.
    dbc2 = Dirichlet(:u, getfacetset(grid, "toproller"), (x, t) -> T[0], [2])
    add!(ch, dbc2)
    close!(ch)

    t = T(0)
    update!(ch, t)

    metadata = Metadata(dh)

    N = nnodes(eltype(grid.cells))
    M = Ferrite.nfacets(Ferrite.getrefshape(eltype(grid.cells)))
    return TieBeam{T,N,M,typeof(ch),typeof(metadata)}(
        E, ν, force, ch, metadata, planestress
    )
end

getdim(::TieBeam) = 2
nnodespercell(::TieBeam{T,N}) where {T,N} = N
function getpressuredict(p::TieBeam{T}) where {T}
    return Dict{String,T}("rightload" => 2 * p.force, "bottomload" => -p.force)
end
getfacesets(p::TieBeam) = getdh(p).grid.facetsets

# ============================================================================
# Heat Transfer Problem Types
# ============================================================================

"""
    abstract type HeatTransferTopOptProblem{dim, T} <: AbstractTopOptProblem end

An abstract heat transfer topology optimization problem for steady-state heat conduction.

Governing equation: -∇·(k(ρ)∇T) = q       in Ω
                   T = T_D               on Γ_D (Dirichlet BC)
                   k∇T·n = q_N           on Γ_N (Neumann BC)
                   -k∇T·n = h(T - T∞)    on Γ_c (optional Robin BC)

SIMP interpolation: k(ρ) = k_min + ρ^p (k_0 - k_min)
Heat source q and convective boundary terms are NOT penalized (external
inputs, not material properties).

Mathematical note: For thermal compliance J = Q^T T, the gradient is:
    dJ/dx_e = -T_e^T Ke T_e · dρ_e/dx_e
This is the same form as structural compliance because Q doesn't depend on x.

See [BendsoeSigmund2003](@cite) §1.3 and §4.1 for thermal topology
optimization, and [Iga2009](@cite) for SIMP-based heat conduction.

All subtypes must have:
- `ch`: ConstraintHandler with temperature DOFs (1 DOF per node)
- `metadata`: Metadata with cell-node-dof relationships
- `k`: thermal conductivity
- `heatfluxdict`: surface heat flux on boundaries (Dict{String,Float64})
- optional `convectiondict`: faceset => (h, T∞) Robin boundary data
"""
abstract type HeatTransferTopOptProblem{dim,T} <: AbstractTopOptProblem end

# Fallbacks for HeatTransferTopOptProblem
getdim(::HeatTransferTopOptProblem{dim,T}) where {dim,T} = dim
floattype(::HeatTransferTopOptProblem{dim,T}) where {dim,T} = T

"""
    getk(problem::HeatTransferTopOptProblem)

Return the thermal conductivity of a heat transfer problem.
"""
getk(p::HeatTransferTopOptProblem) = p.k
getmetadata(p::HeatTransferTopOptProblem) = p.metadata
getdh(p::HeatTransferTopOptProblem) = p.ch.dh
getpressuredict(p::HeatTransferTopOptProblem{dim,T}) where {dim,T} = Dict{String,T}()

"""
    getheatfluxdict(problem::HeatTransferTopOptProblem)

Return the surface heat-flux dictionary (faceset name => heat flux value).
"""
getheatfluxdict(p::HeatTransferTopOptProblem{dim,T}) where {dim,T} = Dict{String,T}()

"""
    getconvectiondict(problem::HeatTransferTopOptProblem)

Return the convection boundary-condition dictionary mapping faceset names to
`(h, T∞)` pairs, where `h` is the heat-transfer coefficient and `T∞` the
ambient temperature.
"""
function getconvectiondict(p::HeatTransferTopOptProblem{dim,T}) where {dim,T}
    return Dict{String,Tuple{T,T}}()
end
getfacesets(p::HeatTransferTopOptProblem) = getdh(p).grid.facetsets
function Ferrite.getncells(problem::HeatTransferTopOptProblem)
    return Ferrite.getncells(getdh(problem).grid)
end
getgeomorder(p::HeatTransferTopOptProblem) = nnodespercell(p) in (9, 27) ? 2 : 1
getdensity(::HeatTransferTopOptProblem{dim,T}) where {dim,T} = T(0)
getcloaddict(p::HeatTransferTopOptProblem{dim,T}) where {dim,T} = Dict{Int,Vector{T}}()
Ferrite.getnnodes(problem::AbstractTopOptProblem) = Ferrite.getnnodes(getdh(problem).grid)

"""
    struct HeatConductionProblem{dim, T, N, M} <: HeatTransferTopOptProblem{dim, T}

```
  T = T_left                         T = T_right
  ┌────────────────────────────────────────┐
  │                                        │
  │                                        │
  │          k(ρ)∇²T = 0                   │
  │         (heat conduction)              │
  │                                        │
  │                                        │
  └────────────────────────────────────────┘
            ▲ q (heat flux on boundary)
            │
  ┌────────────────────────────────────────┐
  │    ρ = design density (0 to 1)         │
  │    k(ρ) = penalized conductivity       │
  │    q = heat flux (NOT penalized)       │
  └────────────────────────────────────────┘
```

A steady-state heat conduction problem with:
- Temperature BCs: T = `T_left` on left boundary, T = `T_right` on right boundary
- Heat flux BCs: q on specified boundaries (facesets)
- Objective: minimize thermal compliance J = ∫ q·T dΓ


Constructor arguments:
- `nels`: tuple of number of elements in each dimension
- `sizes`: tuple of element sizes
- `k`: thermal conductivity (W/m·K)
- `Tleft`: temperature on left boundary
- `Tright`: temperature on right boundary
- `heatflux`: Dict mapping faceset names to heat flux values (W/m²)
  - Positive values = heat entering the domain (heat source on boundary)
  - Negative values = heat leaving the domain (heat sink on boundary)
- `cload`: Dict mapping a node index to a concentrated heat source value (W).
  Positive values inject heat at that node; negative values remove heat.
  This is the point-source analogue of the distributed `heatflux` and is the
  setup that produces the classic branching "conductivity tree" topology.
- `Tfix`: Dict mapping a node index to a prescribed temperature (K), applied
  as a point Dirichlet BC. Use it to pin the temperature at individual nodes
  (e.g. a point cold sink) instead of along a whole boundary face.

Note: Heat flux q and concentrated heat sources are NOT penalized in the
assembly. Only conductivity k(ρ) is penalized.
"""
struct HeatConductionProblem{
    dim,
    T,
    N,
    M,
    Tr<:RectilinearGrid{dim,T,N,M},
    Tc<:ConstraintHandler{<:DofHandler,T},
    Th<:AbstractDict{String,T},
    Tc2<:AbstractDict{Int,T},
    Tconv<:AbstractDict{String,Tuple{T,T}},
    Tm<:Metadata,
} <: HeatTransferTopOptProblem{dim,T}
    rect_grid::Tr
    k::T
    ch::Tc
    heatfluxdict::Th
    cloaddict::Tc2
    convectiondict::Tconv
    metadata::Tm
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::HeatConductionProblem)
    return println(io, "TopOpt heat conduction problem")
end

getheatfluxdict(p::HeatConductionProblem) = p.heatfluxdict
getconvectiondict(p::HeatConductionProblem) = p.convectiondict
# Wrap each scalar heat source in a 1-element vector to match the structural
# `Dict{node => [values...]}` convention used by `make_cload`.
getcloaddict(p::HeatConductionProblem) = Dict(node => [v] for (node, v) in p.cloaddict)

"""
    HeatConductionProblem(nels, sizes, k=1.0; celltype=:Linear, Tleft=0.0, Tright=0.0, Ttop=nothing, Tbottom=nothing, heatflux=Dict{String,Float64}(), cload=Dict{Int,Float64}(), Tfix=Dict{Int,Float64}(), convection=Dict{String,Tuple{Float64,Float64}}())

Create a 2D/3D heat conduction problem on a rectangular domain.

Temperature (Dirichlet) BCs default to `0.0` on the left and right
boundaries; pass `Tleft`/`Tright` to set them, or `nothing` to leave a
side free (no Dirichlet BC there). `Ttop` and `Tbottom` default to
`nothing` (free); set them to apply temperature BCs on the top/bottom.
`Tfix` applies point Dirichlet BCs at individual nodes.

Heat flux BCs can be applied on any faceset via the `heatflux` argument.
Point heat sources can be applied at nodes via the `cload` argument.
Convective (Robin) BCs `-k∇T·n = h(T - T∞)` can be applied via
`convection`, a dictionary mapping faceset names to `(h, T∞)` pairs.

`celltype` is either `:Linear` or `:Quadratic` to determine the order of the
geometric and field basis functions and element type. Quadratic elements are
supported for 2D grids only.

Example:
```julia
nels = (60, 20)
sizes = (1.0, 1.0)
k = 1.0
# Apply heat flux on top boundary (faceset "top")
heatflux = Dict("top" => 100.0)  # 100 W/m² into the domain
problem = HeatConductionProblem(nels, sizes, k; Tleft=0.0, Tright=0.0, heatflux=heatflux)

# Point heat source at the top-center node, cold bottom (classic tree setup):
nx, ny = nels
center_top_node = div(nx, 2) + 1 + ny * (nx + 1)
cload = Dict(center_top_node => 1.0)
problem = HeatConductionProblem(nels, sizes, k; Tleft=nothing, Tright=nothing, Tbottom=0.0, cload=cload)

# Point source top-center, point sink bottom-center (branching tree):
center_bottom_node = div(nx, 2) + 1
problem = HeatConductionProblem(nels, sizes, k;
    Tleft=nothing, Tright=nothing, Ttop=nothing, Tbottom=nothing,
    cload=Dict(center_top_node => 1.0),
    Tfix=Dict(center_bottom_node => 0.0),
)
```
"""
function HeatConductionProblem(
    nels::NTuple{dim,Int},
    sizes::NTuple{dim},
    k=1.0;
    celltype::Symbol=:Linear,
    Tleft=0,
    Tright=0,
    Ttop=nothing,
    Tbottom=nothing,
    heatflux=Dict{String,Float64}(),
    cload=Dict{Int,Float64}(),
    Tfix=Dict{Int,Float64}(),
    convection=Dict{String,Tuple{Float64,Float64}}(),
) where {dim}
    return _HeatConductionProblem(
        _celltype_tag(celltype),
        nels,
        sizes,
        k;
        Tleft=Tleft,
        Tright=Tright,
        Ttop=Ttop,
        Tbottom=Tbottom,
        heatflux=heatflux,
        cload=cload,
        Tfix=Tfix,
        convection=convection,
    )
end

function _validate_heat_inputs(
    nels::NTuple{dim,Int},
    sizes::NTuple{dim},
    k;
    Tleft,
    Tright,
    Ttop,
    Tbottom,
    heatflux,
    cload,
    Tfix,
    convection,
) where {dim}
    all(>(0), nels) ||
        throw(ArgumentError("nels must contain positive element counts; got $nels."))
    all(s -> isfinite(s) && s > 0, sizes) || throw(
        ArgumentError("sizes must contain positive finite element sizes; got $sizes.")
    )
    isfinite(k) && k > 0 ||
        throw(ArgumentError("Thermal conductivity k must be positive and finite; got $k."))

    for (name, value) in
        (("Tleft", Tleft), ("Tright", Tright), ("Ttop", Ttop), ("Tbottom", Tbottom))
        value === nothing && continue
        isfinite(value) || throw(ArgumentError("$name must be finite; got $value."))
    end
    for (key, value) in convection
        value isa Tuple && length(value) == 2 || throw(
            ArgumentError(
                "convection value for $(repr(key)) must be an (h, T∞) tuple; got $value.",
            ),
        )
        h, Tinf = value
        isfinite(h) && h >= 0 || throw(
            ArgumentError(
                "convection coefficient h for $(repr(key)) must be finite and nonnegative; got $h.",
            ),
        )
        isfinite(Tinf) || throw(
            ArgumentError(
                "convection ambient temperature T∞ for $(repr(key)) must be finite; got $Tinf.",
            ),
        )
    end
    has_convection = any(h > 0 for (h, _) in values(convection))
    has_dirichlet =
        Tleft !== nothing ||
        Tright !== nothing ||
        Ttop !== nothing ||
        Tbottom !== nothing ||
        !isempty(Tfix)
    (has_dirichlet || has_convection) || throw(
        ArgumentError(
            "At least one temperature constraint is required; set one of Tleft, Tright, Ttop, Tbottom, Tfix, or a convection boundary with h > 0.",
        ),
    )
    for (name, dict) in (("heatflux", heatflux), ("cload", cload), ("Tfix", Tfix))
        for (key, value) in dict
            isfinite(value) || throw(
                ArgumentError("$name value for $(repr(key)) must be finite; got $value."),
            )
        end
    end
    return nothing
end

function _HeatConductionProblem(
    ::Val{CellType},
    nels::NTuple{dim,Int},
    sizes::NTuple{dim},
    k=1.0;
    Tleft=0,
    Tright=0,
    Ttop=nothing,
    Tbottom=nothing,
    heatflux=Dict{String,Float64}(),
    cload=Dict{Int,Float64}(),
    Tfix=Dict{Int,Float64}(),
    convection=Dict{String,Tuple{Float64,Float64}}(),
) where {dim,CellType}
    _validate_heat_inputs(
        nels, sizes, k; Tleft, Tright, Ttop, Tbottom, heatflux, cload, Tfix, convection
    )

    # Promote the numeric inputs without forcing Float64; `float` turns
    # all-integer inputs into Float64 while preserving Float32 inputs.
    bc_vals = [v for v in (Tleft, Tright, Ttop, Tbottom) if v !== nothing]
    input_types = Any[eltype(sizes), typeof(k)]
    append!(input_types, map(typeof, bc_vals))
    append!(input_types, map(typeof, values(heatflux)))
    append!(input_types, map(typeof, values(cload)))
    append!(input_types, map(typeof, values(Tfix)))
    for (h, Tinf) in values(convection)
        push!(input_types, typeof(h), typeof(Tinf))
    end
    T = float(promote_type(input_types...))

    if CellType === :Linear
        rect_grid = RectilinearGrid(nels, T.(sizes); celltype=:Linear)
    else
        rect_grid = RectilinearGrid(nels, T.(sizes); celltype=:Quadratic)
    end

    for face in keys(heatflux)
        haskey(rect_grid.grid.facetsets, face) || throw(
            ArgumentError(
                "Unknown faceset $(repr(face)) in heatflux. Available facesets: $(collect(keys(rect_grid.grid.facetsets))).",
            ),
        )
    end
    for face in keys(convection)
        haskey(rect_grid.grid.facetsets, face) || throw(
            ArgumentError(
                "Unknown faceset $(repr(face)) in convection. Available facesets: $(collect(keys(rect_grid.grid.facetsets))).",
            ),
        )
    end
    n_nodes = Ferrite.getnnodes(rect_grid.grid)
    for node in keys(cload)
        node in 1:n_nodes || throw(
            ArgumentError(
                "cload node index $node is outside the grid node range 1:$n_nodes."
            ),
        )
    end
    for node in keys(Tfix)
        node in 1:n_nodes || throw(
            ArgumentError(
                "Tfix node index $node is outside the grid node range 1:$n_nodes."
            ),
        )
    end

    # Add boundary node sets
    if haskey(rect_grid.grid.nodesets, "left_boundary")
        pop!(rect_grid.grid.nodesets, "left_boundary")
    end
    addnodeset!(rect_grid.grid, "left_boundary", x -> left(rect_grid, x))

    if haskey(rect_grid.grid.nodesets, "right_boundary")
        pop!(rect_grid.grid.nodesets, "right_boundary")
    end
    addnodeset!(rect_grid.grid, "right_boundary", x -> right(rect_grid, x))

    if haskey(rect_grid.grid.nodesets, "top_boundary")
        pop!(rect_grid.grid.nodesets, "top_boundary")
    end
    addnodeset!(rect_grid.grid, "top_boundary", x -> top(rect_grid, x))

    if haskey(rect_grid.grid.nodesets, "bottom_boundary")
        pop!(rect_grid.grid.nodesets, "bottom_boundary")
    end
    addnodeset!(rect_grid.grid, "bottom_boundary", x -> bottom(rect_grid, x))

    # Create temperature field (scalar, 1 DOF per node)
    dh = DofHandler(rect_grid.grid)
    refshape = Ferrite.getrefshape(eltype(rect_grid.grid.cells))
    if CellType === :Linear
        ip = Lagrange{refshape,1}()
        add!(dh, :T, ip)  # Temperature is a scalar field
    else
        ip = Lagrange{refshape,2}()
        add!(dh, :T, ip)
    end
    close!(dh)

    # Apply temperature boundary conditions. A side left at `nothing` has no
    # Dirichlet BC (free boundary); a numeric value fixes the temperature there.
    ch = ConstraintHandler(T, dh)
    if Tleft !== nothing
        add!(
            ch,
            Dirichlet(:T, getnodeset(rect_grid.grid, "left_boundary"), (x, t) -> T(Tleft)),
        )
    end
    if Tright !== nothing
        add!(
            ch,
            Dirichlet(
                :T, getnodeset(rect_grid.grid, "right_boundary"), (x, t) -> T(Tright)
            ),
        )
    end
    if Ttop !== nothing
        add!(
            ch, Dirichlet(:T, getnodeset(rect_grid.grid, "top_boundary"), (x, t) -> T(Ttop))
        )
    end
    if Tbottom !== nothing
        add!(
            ch,
            Dirichlet(
                :T, getnodeset(rect_grid.grid, "bottom_boundary"), (x, t) -> T(Tbottom)
            ),
        )
    end
    if !isempty(Tfix)
        # Prescribe the temperature at individual nodes (point Dirichlet BCs).
        fix_nodes = collect(keys(Tfix))
        # Ferrite's Dirichlet applies a single value to a node set; since each
        # fixed node can carry a different temperature, add one Dirichlet per
        # distinct value.
        for val in unique(values(Tfix))
            nodes = [n for n in fix_nodes if Tfix[n] == val]
            add!(ch, Dirichlet(:T, Set(nodes), (x, t) -> T(val)))
        end
    end
    close!(ch)
    t = T(0)
    update!(ch, t)

    metadata = Metadata(dh)

    # Convert heatflux dict to proper type
    heatfluxdict = Dict{String,T}()
    for (key, val) in heatflux
        heatfluxdict[key] = T(val)
    end

    # Convert cload dict (node index => heat source value) to proper type.
    cloaddict = Dict{Int,T}()
    for (node, val) in cload
        cloaddict[node] = T(val)
    end

    convectiondict = Dict{String,Tuple{T,T}}()
    for (key, (h, Tinf)) in convection
        convectiondict[key] = (T(h), T(Tinf))
    end

    return HeatConductionProblem(
        rect_grid, T(k), ch, heatfluxdict, cloaddict, convectiondict, metadata
    )
end

nnodespercell(p::HeatConductionProblem) = nnodespercell(p.rect_grid)

"""
    HeatTree(nels, sizes, k=1.0; celltype=:Linear, q=1.0)

Convenience constructor for the classic heat-conduction topology-optimization
benchmark ([BendsoeSigmund2003](@cite) §1.3, Fig. 1.4):
distributed heat flux `q` enters through the full top edge, the full bottom
edge is held at `T = 0` (cold sink), and the left/right sides are insulated
(free). Minimizing thermal compliance with this setup produces the branching
"conductivity tree" — a root structure at the cold bottom that branches and
tapers toward the hot top.

Arguments:
- `nels`: tuple of number of elements per dimension
- `sizes`: tuple of element sizes
- `k`: thermal conductivity
- `q`: heat flux on the top boundary (W/m², positive = into the domain)
- `celltype`: either `:Linear` or `:Quadratic` (quadratic is supported for 2D
  grids only)
"""
function HeatTree(
    nels::NTuple{dim,Int}, sizes::NTuple{dim}, k=1.0; celltype::Symbol=:Linear, q=1.0
) where {dim}
    return HeatConductionProblem(
        nels,
        sizes,
        k;
        celltype=celltype,
        Tleft=nothing,
        Tright=nothing,
        Ttop=nothing,
        Tbottom=0,
        heatflux=Dict("top" => q),
    )
end

"""
    SideHeatFluxRectangle(nels, sizes, k=1.0; celltype=:Linear, flux=1.0)

Convenience constructor for the side-heated rectangle benchmark
([BendsoeSigmund2003](@cite) §1.5.2). Heat enters through the right edge with
flux `flux`, the left edge is held at `T = 0`, and the remaining edges are
insulated. Minimizing thermal compliance with this setup produces branching
conductivity paths from the heat input to the cold edge.

Arguments:
- `nels`: tuple of number of elements per dimension
- `sizes`: tuple of element sizes
- `k`: thermal conductivity
- `celltype`: either `:Linear` or `:Quadratic` (quadratic is supported for 2D
  grids only)
- `flux`: heat flux on the right boundary (W/m², positive = into the domain)

The returned `HeatConductionProblem` does not store a target volume fraction.
Pass the desired fraction to the optimization's `VolumeFun` constraint.
"""
function SideHeatFluxRectangle(
    nels::NTuple{dim,Int}, sizes::NTuple{dim}, k=1.0; celltype::Symbol=:Linear, flux=1.0
) where {dim}
    return HeatConductionProblem(
        nels,
        sizes,
        k;
        celltype=celltype,
        Tleft=0,
        Tright=nothing,
        heatflux=Dict("right" => flux),
    )
end
