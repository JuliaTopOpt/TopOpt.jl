"""
    DensityFilterFun(solver; rmin, kernel=:two_stage)

Linear density filter with radius `rmin`: the filtered (physical) density is
`ρ̃ = P ρ`, a weighted average of the design variables near each element
[BrunsTortorelli2001](@cite), [Bourdin2001](@cite). Call as
`y = flt(PseudoDensities(x))`; the filter is differentiable (its pullback is
`Pᵀ`) and its operator is `flt.jacobian`.

`kernel` selects the weighting (see [`AbstractFilterKernel`](@ref)):

- `:two_stage` ([`TwoStageKernel`](@ref), default): the element → node →
  element BESO filter of [HuangXie2010](@cite);
- `:cone` ([`ConeKernel`](@ref)): `ρ̃_e = Σ w_ei v_i ρ_i / Σ w_ei v_i` with
  `w_ei = R − ‖x_i − x_e‖` on element centroids, the classic density filter
  and the one of the 88-line code [Andreassen2011](@cite);
- `:gaussian` ([`GaussianKernel`](@ref)): the same average with Gaussian
  weights [BrunsTortorelli2003](@cite), [WangWang2005](@cite);
- `:constant` ([`ConstantKernel`](@ref)): a moving average over the
  neighbourhood [Sigmund2007](@cite);
- `:helmholtz` ([`HelmholtzKernel`](@ref)): the PDE filter of
  [LazarovSigmund2011](@cite), `−r²∇²ρ̃ + ρ̃ = ρ` with `r = rmin/(2√3)`.

All are volume weighted and reproduce a uniform field exactly. For the same
`rmin` the two-stage filter has a wider footprint than the cone filter.

Pass `metadata=FilterMetadata(solver, rmin, TI)` to reuse filter metadata (and
its cached sparse operator) with a [`SensFilterFun`](@ref) on the same solver;
this applies to the two-stage kernel only.

See [Sigmund2007](@cite) for a comparison of the weightings and
[BendsoeSigmund2003](@cite) §3.4 for background on density filtering.
"""
struct DensityFilterFun{
    T,TM<:FilterMetadata,TJ<:AbstractMatrix{T},TK<:AbstractFilterKernel
} <: AbstractDensityFilter
    metadata::TM
    rmin::T
    jacobian::TJ
    kernel::TK
end
function DensityFilterFun(metadata::FilterMetadata, rmin::Real, jacobian::AbstractMatrix)
    return DensityFilterFun(metadata, rmin, jacobian, TwoStageKernel())
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, f::DensityFilterFun)
    return println(io, "TopOpt density filter ($(nameof(typeof(f.kernel))))")
end
Nonconvex.NonconvexCore.getdim(f::DensityFilterFun) = size(f.jacobian, 1)

function DensityFilterFun(solver; rmin, metadata=nothing, kernel=:two_stage)
    return DensityFilterFun(solver, rmin; metadata, kernel)
end
function DensityFilterFun(
    solver::TS, rmin::Real, (::Type{TI})=Int; metadata=nothing, kernel=:two_stage
) where {TI<:Integer,TS<:AbstractFEASolver}
    T = eltype(solver.elementinfo.cellvolumes)
    rmin_t = convert(T, rmin)
    rmin_t > 0 ||
        throw(ArgumentError("DensityFilterFun: rmin must be positive, got $rmin."))
    k = filter_kernel(kernel)
    if !(k isa TwoStageKernel)
        metadata === nothing || throw(
            ArgumentError(
                "DensityFilterFun: `metadata` applies only to kernel=:two_stage."
            ),
        )
        jacobian = _kernel_operator(solver, rmin_t, k)
        meta = FilterMetadata(T, TI)
        meta = FilterMetadata(
            meta.cell_neighbouring_nodes,
            meta.cell_node_weights,
            meta.node_cell_weights,
            rmin_t,
            jacobian,
        )
        return DensityFilterFun(meta, rmin_t, jacobian, k)
    end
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
    return DensityFilterFun(metadata_t, rmin_t, jacobian, k)
end

# The linear operator P (ρ̃ = P ρ) of a non-two-stage kernel.
function _kernel_operator(solver, rmin, k::AbstractFilterKernel)
    problem = solver.problem
    k isa HelmholtzKernel && return HelmholtzFilterOperator(problem, rmin)
    W = element_weight_matrix(problem, rmin, k)
    return _density_filter_matrix(W, solver.elementinfo.cellvolumes)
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

# The pullback of a linear density filter does not depend on the design.
function gradient!(out::AbstractVecOrMat, f::DensityFilterFun, dy::AbstractVecOrMat, x)
    return gradient!(out, f, dy)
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
    ProjectedDensityFilterFun(solver; rmin, projection=HeavisideProjectionFun(10.0), kernel=:two_stage)

Convenience constructor: a [`DensityFilterFun`](@ref) (with the given
`kernel`) followed by a projection
(applied *after* filtering). The default projection is a
[`HeavisideProjectionFun`](@ref) with `β = 10`; pass any
[`AbstractProjection`](@ref) (e.g. [`SigmoidProjectionFun`](@ref)) to change
the projection, or `nothing` for a plain filter. Use the 3-argument form
`ProjectedDensityFilterFun(filter, preproj, postproj)` to place a projection
*before* the filter instead.
"""
function ProjectedDensityFilterFun(
    solver::AbstractFEASolver;
    rmin,
    projection=HeavisideProjectionFun(10.0),
    kernel=:two_stage,
)
    filter = DensityFilterFun(solver, rmin; kernel)
    return ProjectedDensityFilterFun(filter, nothing, projection)
end
