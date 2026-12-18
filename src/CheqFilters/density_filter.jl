"""
    DensityFilterFun(solver; rmin)

Density chequerboard filter with radius `rmin`. Produces a filtered design
where each element's density is a weighted average of neighboring densities
within `rmin`, using the BESO filter weighting scheme
`w = max(rmin - dist, 0)` from [HuangXie2010](@cite). Implemented as a
differentiable linear operator (sparse Jacobian). Call as
`y = flt(PseudoDensities(x))`.

See also [BendsoeSigmund2003](@cite) §3.4 for general background on density
filtering.
"""
struct DensityFilterFun{T,TM<:FilterMetadata,TJ<:AbstractMatrix{T}} <: AbstractDensityFilter
    metadata::TM
    rmin::T
    jacobian::TJ
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::DensityFilterFun)
    return println(io, "TopOpt density filter")
end
Nonconvex.NonconvexCore.getdim(f::DensityFilterFun) = size(f.jacobian, 1)

DensityFilterFun(solver; rmin) = DensityFilterFun(solver, rmin)
function DensityFilterFun(
    solver::TS, rmin::Real, (::Type{TI})=Int
) where {TI<:Integer,TS<:AbstractFEASolver}
    T = eltype(solver.elementinfo.cellvolumes)
    rmin_t = convert(T, rmin)
    rmin_t > 0 ||
        throw(ArgumentError("DensityFilterFun: rmin must be positive, got $rmin."))
    metadata = FilterMetadata(solver, rmin_t, TI)
    TM = typeof(metadata)

    jacobian = getJacobian(solver, metadata)
    return DensityFilterFun(metadata, rmin_t, jacobian)
end

function (cf::DensityFilterFun)(x::PseudoDensities{I,P}) where {I,P}
    @unpack jacobian = cf
    out = similar(x.x)
    mul!(out, jacobian, x.x)
    return PseudoDensities{I,P,true}(out)
end
function ChainRulesCore.rrule(f::DensityFilterFun, x::PseudoDensities)
    y = f(x)
    return y,
    Δ -> begin
        _Δ = ChainRulesCore.unthunk(Δ)
        _Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        _Δ = hasproperty(_Δ, :x) ? _Δ.x : _Δ
        return (NoTangent(), Tangent{typeof(x)}(; x=f.jacobian' * _Δ))
    end
end

function getJacobian(solver, metadata::FilterMetadata)
    @unpack elementinfo, problem = solver
    @unpack cellvolumes = elementinfo
    @unpack cell_neighbouring_nodes, cell_node_weights = metadata
    node_cells = elementinfo.metadata.node_cells

    T = eltype(cellvolumes)
    grid = problem.ch.dh.grid
    nnodes = getnnodes(grid)
    nel = length(cellvolumes)
    I = Int[]
    J = Int[]
    V = T[]
    for n in 1:nnodes
        r = node_cells.offsets[n]:(node_cells.offsets[n + 1] - 1)
        for i in r
            c = node_cells.values[i][1]
            w = cellvolumes[c]
            push!(I, n)
            push!(J, c)
            push!(V, w)
        end
    end
    mat1_transpose = sparse(J, I, V, nel, nnodes)
    scalecols!(mat1_transpose)
    norm(V) == 0 && throw(
        ArgumentError(
            "DensityFilterFun: the node→cell adjacency is empty, so no filter " *
            "can be built. This indicates a problem with the mesh connectivity.",
        ),
    )

    I = Int[]
    J = Int[]
    V = T[]
    for i in 1:nel
        nodes = cell_neighbouring_nodes[i]
        if length(nodes) == 0
            continue
        end
        weights = cell_node_weights[i]
        weights_sum = sum(weights)
        for (j, n) in enumerate(nodes)
            push!(I, i)
            push!(J, n)
            push!(V, weights[j] / weights_sum)
        end
    end
    mat2_transpose = sparse(J, I, V, nnodes, nel)
    norm(V) == 0 && throw(
        ArgumentError(
            "DensityFilterFun: no neighbouring nodes were found within the " *
            "filter radius `rmin` for any element. `rmin` is likely smaller " *
            "than the mesh element size; increase `rmin` (it must be expressed " *
            "in the same units as the mesh coordinates).",
        ),
    )
    mat_transpose = mat1_transpose * mat2_transpose
    # Elements with no neighbouring nodes within `rmin` have an all-zero
    # (empty) row above, which would force their filtered density to zero.
    # Patch such rows with an identity mapping so the raw density is kept.
    for i in 1:nel
        if length(cell_neighbouring_nodes[i]) == 0
            mat_transpose[i, i] = T(1)
        end
    end
    return mat_transpose'
end

function scalecols!(A::SparseMatrixCSC)
    @unpack colptr, nzval = A
    T = eltype(A)
    for col in 1:(length(colptr) - 1)
        inds = colptr[col]:(colptr[col + 1] - 1)
        s = sum(nzval[inds])
        if s != 0
            nzval[inds] .= nzval[inds] ./ s
        end
    end
    return A
end

"""
    ProjectedDensityFilterFun

Density filter followed by a projection (e.g. Heaviside) to push the design
toward 0/1. Useful for producing near-binary designs. See
[BendsoeSigmund2003](@cite) §3.5 for projection-based filtering.
"""
struct ProjectedDensityFilterFun{TF<:DensityFilterFun,TP1,TP2} <: AbstractDensityFilter
    filter::TF
    preproj::TP1
    postproj::TP2
end
function Nonconvex.NonconvexCore.getdim(f::ProjectedDensityFilterFun)
    return Nonconvex.NonconvexCore.getdim(f.filter)
end
function (cf::ProjectedDensityFilterFun)(x::PseudoDensities{I,P}) where {I,P}
    if cf.preproj isa Nothing
        fx = x.x
    else
        fx = cf.preproj.(x.x)
    end
    fx = cf.filter(PseudoDensities{I,P,true}(fx)).x
    if cf.postproj isa Nothing
        out = fx
    else
        out = cf.postproj.(fx)
    end
    return PseudoDensities{I,P,true}(out)
end

"""
    ProjectedDensityFilterFun(solver; rmin, projection=HeavisideProjectionFun(10.0))

Convenience constructor: a [`DensityFilterFun`](@ref) followed by a projection
(applied *after* filtering). The default projection is a
[`HeavisideProjectionFun`](@ref) with `β = 10`; pass any
[`AbstractProjection`](@ref) (e.g. [`SigmoidProjectionFun`](@ref)) to change
the projection, or `nothing` for a plain filter. Use the 3-argument form
`ProjectedDensityFilterFun(filter, preproj, postproj)` to place a projection
*before* the filter instead.
"""
function ProjectedDensityFilterFun(
    solver::AbstractFEASolver; rmin, projection=HeavisideProjectionFun(10.0)
)
    filter = DensityFilterFun(solver, rmin)
    return ProjectedDensityFilterFun(filter, nothing, projection)
end
