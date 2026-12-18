"""
    SensFilterFun(solver; rmin)

Sensitivity chequerboard filter with radius `rmin`. Smooths the objective
gradient by weighting each element's sensitivity with the sensitivities of
neighboring elements within `rmin`, using the filter scheme from
[HuangXie2010](@cite) (BESO): the weight is `max(rmin - dist, 0)` where
`dist` is the distance from the element centroid to the neighboring node.

Call as `y = flt(x)`. See also [BendsoeSigmund2003](@cite) §3.4 for general
background on sensitivity filtering.

The filter is a fixed linear operator: the design-independent weights and
sparse smoothing operator are built once at construction. Pass
`metadata=FilterMetadata(solver, rmin, TI)` to reuse metadata (and its cached
operator) with a [`DensityFilterFun`](@ref) on the same solver.
"""
struct SensFilterFun{
    T,TV<:AbstractVector{T},TE<:ElementFEAInfo,TM<:FilterMetadata,TJ<:AbstractMatrix{T}
} <: AbstractSensFilter
    elementinfo::TE
    metadata::TM
    rmin::T
    nodal_grad::TV
    cell_weights::TV
    operator::TJ
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::SensFilterFun)
    return println(io, "TopOpt sensitivity filter")
end
Nonconvex.NonconvexCore.getdim(cf::SensFilterFun) = length(cf.elementinfo.cellvolumes)

function SensFilterFun(solver::AbstractFEASolver; rmin, metadata=nothing)
    return SensFilterFun(solver, rmin; metadata)
end
function SensFilterFun(
    solver::TS, rmin::Real, (::Type{TI})=Int; metadata=nothing
) where {TI<:Integer,TS<:AbstractFEASolver}
    T = eltype(solver.elementinfo.cellvolumes)
    rmin_t = convert(T, rmin)
    rmin_t > 0 || throw(ArgumentError("SensFilterFun: rmin must be positive, got $rmin."))
    metadata_t = if metadata === nothing
        FilterMetadata(solver, rmin_t, TI)
    else
        _validate_filter_metadata(solver, metadata, rmin_t)
    end
    elementinfo = solver.elementinfo
    grid = solver.problem.ch.dh.grid
    nnodes = getnnodes(grid)
    nodal_grad = zeros(T, nnodes)
    cell_weights = if length(metadata_t.node_cell_weights) == nnodes
        copy(metadata_t.node_cell_weights)
    else
        _node_cell_weights(elementinfo, elementinfo.metadata.node_cells)
    end
    operator = if metadata_t.operator === nothing
        _build_filter_matrix(elementinfo, metadata_t)
    else
        metadata_t.operator
    end
    return SensFilterFun(
        elementinfo, metadata_t, rmin_t, nodal_grad, cell_weights, operator
    )
end

function (cf::SensFilterFun)(x::PseudoDensities{I,P}) where {I,P}
    return PseudoDensities{I,P,true}(x.x)
end

function gradient!(out::AbstractVecOrMat, cf::SensFilterFun, dy::AbstractVecOrMat)
    ndims(out) == ndims(dy) || throw(
        DimensionMismatch(
            "SensFilterFun gradient!: out and dy must have the same number of dimensions.",
        ),
    )
    size(out, 1) == size(cf.operator, 1) || throw(
        DimensionMismatch(
            "SensFilterFun gradient!: out has first dimension $(size(out, 1)), expected $(size(cf.operator, 1)).",
        ),
    )
    size(dy, 1) == size(cf.operator, 2) || throw(
        DimensionMismatch(
            "SensFilterFun gradient!: dy has first dimension $(size(dy, 1)), expected $(size(cf.operator, 2)).",
        ),
    )
    for d in 2:ndims(out)
        size(out, d) == size(dy, d) || throw(
            DimensionMismatch(
                "SensFilterFun gradient!: trailing dimensions of out $(size(out)[2:end]) and dy $(size(dy)[2:end]) must match.",
            ),
        )
    end
    mul!(out, cf.operator, dy)
    return out
end

function ChainRulesCore.rrule(cf::SensFilterFun, x::PseudoDensities)
    y = cf(x)
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        Δx = hasproperty(Δ, :x) ? Δ.x : Δ
        Tout = promote_type(eltype(x.x), eltype(Δx), eltype(cf.operator))
        newΔ = similar(x.x, Tout)
        gradient!(newΔ, cf, Δx)
        return (NoTangent(), Tangent{typeof(x)}(; x=newΔ))
    end
end

function update_nodal_grad!(
    nodal_grad::AbstractVector, node_cells, cell_weights, cells, cellvolumes, grad
)
    T = eltype(nodal_grad)
    for n in eachindex(nodal_grad)
        nodal_grad[n] = zero(T)
        cell_weights[n] = zero(T)
        r = node_cells.offsets[n]:(node_cells.offsets[n + 1] - 1)
        for i in r
            c = node_cells.values[i][1]
            w = cellvolumes[c]
            cell_weights[n] += w
            nodal_grad[n] += w * grad[c]
        end
    end
    return nodal_grad
end

function normalize_grad!(nodal_grad::AbstractVector, cell_weights)
    for n in eachindex(nodal_grad)
        if cell_weights[n] > 0
            nodal_grad[n] /= cell_weights[n]
        end
    end
    return nodal_grad
end

function update_grad!(
    grad::AbstractVector, cell_neighbouring_nodes, cell_node_weights, nodal_grad
)
    for i in 1:(length(cell_neighbouring_nodes.offsets) - 1)
        nodes = cell_neighbouring_nodes[i]
        if length(nodes) == 0
            continue
        end
        weights = cell_node_weights[i]
        grad[i] = dot(view(nodal_grad, nodes), weights) / sum(weights)
    end

    return nothing
end
