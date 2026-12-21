"""
    VolumeFun(solver::AbstractFEASolver; fraction=true)

Differentiable volume (or volume fraction) function. When `fraction=true`
(default) returns `V/total_volume`; otherwise returns the absolute volume
`V = Σ x_e * cellvolume_e`.

Construct with `VolumeFun(solver)`. Call as `vol(PseudoDensities(x))`.

The volume constraint is the standard resource constraint in SIMP topology
optimization; see [BendsoeSigmund2003](@cite) §2.1.
"""
mutable struct VolumeFun{
    T,Ts<:AbstractFEASolver,Tc<:AbstractVector{T},Tg<:AbstractVector{T}
} <: AbstractFunction{T}
    solver::Ts
    cellvolumes::Tc
    grad::Tg
    total_volume::T
    fraction::Bool
    grad_fraction::Bool
    grad_total::T
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::VolumeFun)
    return println(io, "TopOpt volume (fraction) function")
end
Nonconvex.NonconvexCore.getdim(::VolumeFun) = 1

function project(f::VolumeFun, V, x)
    isfinite(V) ||
        throw(ArgumentError("VolumeFun project: target volume must be finite, got $V."))
    all(isfinite, x) || throw(
        ArgumentError("VolumeFun project: design vector must contain only finite values."),
    )
    cellvolumes = f.cellvolumes
    if f.fraction
        V = V * f.total_volume
    end
    # Non-positive target volume: the projection is the all-void design.
    V <= zero(V) && return zeros(eltype(x), length(x))
    inds = sortperm(x; rev=true)
    total = zero(V)
    i = 0
    while i < length(inds)
        i += 1
        ind = inds[i]
        _total = total + cellvolumes[ind]
        _total >= V && break
        total = _total
    end
    # If the cumulative volume never reaches V, `i` ends at `length(inds)` and
    # the projection is the all-solid design.
    x = zeros(eltype(x), length(x))
    x[inds[1:i]] .= 1
    return x
end

function VolumeFun(solver::AbstractFEASolver; fraction=true)
    T = eltype(solver.vars)
    domain_mask = TopOptProblems.getdomainmask(solver.problem)
    cellvolumes = if domain_mask === nothing
        solver.elementinfo.cellvolumes
    else
        solver.elementinfo.cellvolumes .* domain_mask
    end
    grad = copy(cellvolumes)
    total_volume = sum(cellvolumes)
    if fraction
        grad ./= total_volume
    end
    return VolumeFun(
        solver, cellvolumes, grad, total_volume, fraction, fraction, total_volume
    )
end

function _refresh_volume_grad!(v::VolumeFun)
    if v.grad_fraction != v.fraction || v.grad_total != v.total_volume
        if v.fraction
            v.total_volume > zero(v.total_volume) || throw(
                ArgumentError(
                    "VolumeFun: total_volume must be positive for volume fraction, got $(v.total_volume).",
                ),
            )
            inv_total = inv(v.total_volume)
            for i in eachindex(v.grad, v.cellvolumes)
                v.grad[i] = v.cellvolumes[i] * inv_total
            end
        else
            copyto!(v.grad, v.cellvolumes)
        end
        v.grad_fraction = v.fraction
        v.grad_total = v.total_volume
    end
    return v.grad
end

function (v::VolumeFun{T})(x::PseudoDensities) where {T}
    vol = compute_volume(v.cellvolumes, x.x)
    if v.fraction
        v.total_volume > zero(v.total_volume) || throw(
            ArgumentError(
                "VolumeFun: total_volume must be positive for volume fraction, got $(v.total_volume).",
            ),
        )
        _refresh_volume_grad!(v)
        return vol / v.total_volume
    else
        _refresh_volume_grad!(v)
        return vol
    end
end

function ChainRulesCore.rrule(vol::VolumeFun, x::PseudoDensities)
    y = vol(x)
    cellvolumes = vol.cellvolumes
    total_volume = vol.total_volume
    fraction = vol.fraction
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        if fraction
            total_volume > zero(total_volume) || throw(
                ArgumentError(
                    "VolumeFun: total_volume must be positive for volume fraction, got $(total_volume).",
                ),
            )
            scale = Δ / total_volume
            grad = scale .* cellvolumes
        else
            grad = Δ .* cellvolumes
        end
        return (NoTangent(), Tangent{typeof(x)}(; x=grad))
    end
end

"""
    compute_volume(cellvolumes::AbstractVector, x::AbstractVector)

Compute volume: V = Σ x_e * V_e where x_e is density and V_e is element volume.

Note: x is the full density vector (after projection if using FixedElementProjectorFun).
Black/white elements are handled by the projector - this function receives the
already-projected densities.
"""
function compute_volume(cellvolumes::AbstractVector, x::AbstractVector)
    length(cellvolumes) == length(x) || throw(
        DimensionMismatch(
            "compute_volume: cellvolumes has length $(length(cellvolumes)), x has length $(length(x)).",
        ),
    )
    T = promote_type(eltype(cellvolumes), eltype(x))
    total = zero(T)
    for (xi, vi) in zip(x, cellvolumes)
        total += xi * vi
    end
    return total
end
