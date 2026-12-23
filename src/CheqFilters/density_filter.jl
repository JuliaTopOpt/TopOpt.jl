"""
    DensityFilterFun(solver; rmin)

Density chequerboard filter with radius `rmin`. Produces a filtered design
where each element's density is a weighted average of neighboring densities
within `rmin`, using the BESO filter weighting scheme
`w = max(rmin - dist, 0)` from [HuangXie2010](@cite). Implemented as a
differentiable linear operator (sparse Jacobian). Call as
`y = flt(PseudoDensities(x))`.

Pass `metadata=FilterMetadata(solver, rmin, TI)` to reuse filter metadata (and
its cached sparse operator) with a [`SensFilterFun`](@ref) on the same solver.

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

function DensityFilterFun(solver; rmin, metadata=nothing)
    return DensityFilterFun(solver, rmin; metadata)
end
function DensityFilterFun(
    solver::TS, rmin::Real, (::Type{TI})=Int; metadata=nothing
) where {TI<:Integer,TS<:AbstractFEASolver}
    T = eltype(solver.elementinfo.cellvolumes)
    rmin_t = convert(T, rmin)
    rmin_t > 0 ||
        throw(ArgumentError("DensityFilterFun: rmin must be positive, got $rmin."))
    metadata_t = if metadata === nothing
        FilterMetadata(solver, rmin_t, TI)
    else
        _validate_filter_metadata(solver, metadata, rmin_t)
    end
    jacobian = if metadata_t.operator === nothing
        _build_filter_matrix(solver.elementinfo, metadata_t)
    else
        metadata_t.operator
    end
    return DensityFilterFun(metadata_t, rmin_t, jacobian)
end

function (cf::DensityFilterFun)(x::PseudoDensities{I,P}) where {I,P}
    @unpack jacobian = cf
    out = similar(x.x)
    mul!(out, jacobian, x.x)
    return PseudoDensities{I,P,true}(out)
end

function gradient!(out::AbstractVecOrMat, f::DensityFilterFun, dy::AbstractVecOrMat)
    ndims(out) == ndims(dy) || throw(
        DimensionMismatch(
            "DensityFilterFun gradient!: out and dy must have the same number of dimensions.",
        ),
    )
    size(out, 1) == size(f.jacobian, 2) || throw(
        DimensionMismatch(
            "DensityFilterFun gradient!: out has first dimension $(size(out, 1)), expected $(size(f.jacobian, 2)).",
        ),
    )
    size(dy, 1) == size(f.jacobian, 1) || throw(
        DimensionMismatch(
            "DensityFilterFun gradient!: dy has first dimension $(size(dy, 1)), expected $(size(f.jacobian, 1)).",
        ),
    )
    for d in 2:ndims(out)
        size(out, d) == size(dy, d) || throw(
            DimensionMismatch(
                "DensityFilterFun gradient!: trailing dimensions of out $(size(out)[2:end]) and dy $(size(dy)[2:end]) must match.",
            ),
        )
    end
    mul!(out, adjoint(f.jacobian), dy)
    return out
end

function ChainRulesCore.rrule(f::DensityFilterFun, x::PseudoDensities)
    y = f(x)
    return y,
    Δ -> begin
        _Δ = ChainRulesCore.unthunk(Δ)
        _Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        _Δ = hasproperty(_Δ, :x) ? _Δ.x : _Δ
        Tout = promote_type(eltype(x.x), eltype(_Δ), eltype(f.jacobian))
        out = similar(x.x, Tout)
        gradient!(out, f, _Δ)
        return (NoTangent(), Tangent{typeof(x)}(; x=out))
    end
end

function getJacobian(solver, metadata::FilterMetadata)
    if metadata.operator !== nothing &&
        size(metadata.operator, 1) == length(solver.elementinfo.cellvolumes)
        return metadata.operator
    end
    return _build_filter_matrix(solver.elementinfo, metadata)
end

function scalecols!(A::SparseMatrixCSC)
    @unpack colptr, nzval = A
    T = eltype(A)
    for col in 1:(length(colptr) - 1)
        start = colptr[col]
        stop = colptr[col + 1] - 1
        s = zero(T)
        for idx in start:stop
            s += nzval[idx]
        end
        if s != zero(T)
            inv_s = inv(s)
            for idx in start:stop
                nzval[idx] *= inv_s
            end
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
