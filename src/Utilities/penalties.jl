import ..TopOpt: PseudoDensities, PENALTY_BEFORE_INTERPOLATION

"""
    AbstractPenalty{T}

Abstract type for SIMP-style penalties applied to density variables. `T` is the
numeric type. Concrete subtypes: `PowerPenaltyFun`, `RationalPenaltyFun`,
`SinhPenaltyFun`, `ProjectedPenaltyFun`.
"""
abstract type AbstractPenalty{T} end
abstract type AbstractCPUPenalty{T} <: AbstractPenalty{T} end
"""
    AbstractProjection

Abstract type for projection functions that push densities toward 0/1.
Subtypes: `HeavisideProjectionFun`, `SigmoidProjectionFun`.
"""
abstract type AbstractProjection end

function (P::AbstractCPUPenalty)(x::PseudoDensities{I,<:Any,F}) where {I,F}
    return PseudoDensities{I,true,F}(map(P, x.x))
end

"""
    PowerPenaltyFun(p)

Classic SIMP power penalty: `ρ^p`. `p > 1` penalises intermediate densities.
The most common choice in topology optimization.
"""
mutable struct PowerPenaltyFun{T} <: AbstractCPUPenalty{T}
    p::T
end
(P::PowerPenaltyFun)(x::Real) = x^(P.p)

"""
    RationalPenaltyFun(p)

Rational SIMP penalty: `x / (1 + p * (1 - x))`. Produces a smoother penalty
than `PowerPenaltyFun` for the same exponent.
"""
mutable struct RationalPenaltyFun{T} <: AbstractCPUPenalty{T}
    p::T
end
(R::RationalPenaltyFun)(x::Real) = x / (1 + R.p * (1 - x))

"""
    LinearPenaltyFun{T}()

Linear material interpolation `ρ -> ρ` without SIMP penalization. Used for
ersatz-material formulations where element stiffness is proportional to a
material area or volume fraction.
"""
struct LinearPenaltyFun{T} <: AbstractCPUPenalty{T} end
LinearPenaltyFun() = LinearPenaltyFun{Float64}()
function LinearPenaltyFun(::Type{T}) where {T}
    return LinearPenaltyFun{T}()
end
(P::LinearPenaltyFun)(x::Real) = x

"""
    SinhPenaltyFun(p)

Hyperbolic-sine penalty: `sinh(p*x) / sinh(p)`. An alternative smooth penalty.
The constant `1 / sinh(p)` is cached and updated whenever `p` is assigned.
"""
mutable struct SinhPenaltyFun{T} <: AbstractCPUPenalty{T}
    p::T
    inv_sinh_p::T
    function SinhPenaltyFun{T}(p) where {T}
        pt = convert(T, p)
        iszero(pt) && throw(ArgumentError("SinhPenaltyFun: p must be nonzero, got $p."))
        return new{T}(pt, inv(sinh(pt)))
    end
end
SinhPenaltyFun(p::Real) = SinhPenaltyFun{typeof(float(p))}(p)
function Base.setproperty!(R::SinhPenaltyFun{T}, f::Symbol, v) where {T}
    if f === :p
        pt = convert(T, v)
        iszero(pt) && throw(ArgumentError("SinhPenaltyFun: p must be nonzero, got $v."))
        setfield!(R, :p, pt)
        setfield!(R, :inv_sinh_p, inv(sinh(pt)))
    elseif f === :inv_sinh_p
        setfield!(R, :inv_sinh_p, convert(T, v))
    else
        throw(ArgumentError("SinhPenaltyFun has no settable field $f."))
    end
    return v
end
(R::SinhPenaltyFun)(x::Real) = sinh(R.p * x) * R.inv_sinh_p

"""
    ProjectedPenaltyFun(penalty, proj)

Composite penalty that applies a projection (default `HeavisideProjectionFun(10)`)
before the penalty. Pushes the design toward 0/1 and then penalises.
"""
struct ProjectedPenaltyFun{T,Tpen<:AbstractPenalty{T},Tproj} <: AbstractCPUPenalty{T}
    penalty::Tpen
    proj::Tproj
end
function ProjectedPenaltyFun(penalty::AbstractPenalty{T}) where {T}
    return ProjectedPenaltyFun(penalty, HeavisideProjectionFun(10 * one(T)))
end
@inline (P::ProjectedPenaltyFun)(x::Real) = P.penalty(P.proj(x))
@forward_property ProjectedPenaltyFun penalty

function (P::AbstractProjection)(x::PseudoDensities{I,T,F}) where {I,T,F}
    return PseudoDensities{I,T,F}(P(x.x))
end
(P::AbstractProjection)(x::AbstractArray) = map(P, x)

"""
    HeavisideProjectionFun(β)

Heaviside projection with steepness `β`. Larger `β` produces sharper 0/1
transitions. `y = 1 - exp(-β*x) + x*exp(-β)`. The constant `exp(-β)` is cached
and updated whenever `β` is assigned.
"""
mutable struct HeavisideProjectionFun{T} <: AbstractProjection
    β::T
    e::T
    function HeavisideProjectionFun{T}(β) where {T}
        bt = convert(T, β)
        return new{T}(bt, exp(-bt))
    end
end
HeavisideProjectionFun(β::Real) = HeavisideProjectionFun{typeof(float(β))}(β)
function Base.setproperty!(P::HeavisideProjectionFun{T}, f::Symbol, v) where {T}
    if f === :β
        bt = convert(T, v)
        setfield!(P, :β, bt)
        setfield!(P, :e, exp(-bt))
    elseif f === :e
        setfield!(P, :e, convert(T, v))
    else
        throw(ArgumentError("HeavisideProjectionFun has no settable field $f."))
    end
    return v
end
@inline (P::HeavisideProjectionFun)(x::Real) = 1 - exp(-P.β * x) + x * P.e

"""
    ModifiedHeavisideProjectionFun(β)

Modified Heaviside projection of [Sigmund2007](@cite), eq. (29):
`y = exp(−β (1 − x)) − (1 − x) exp(−β)`. It maps `0 ↦ 0` and `1 ↦ 1`, and
for large `β` it gives density one only where the filtered density is one: a
min-operator counterpart of the max-like [`HeavisideProjectionFun`](@ref) of
[Guest2004](@cite). Applied after a density filter it acts as an erosion
(minimum hole size). The constant `exp(-β)` is cached and updated whenever
`β` is assigned.
"""
mutable struct ModifiedHeavisideProjectionFun{T} <: AbstractProjection
    β::T
    e::T
    function ModifiedHeavisideProjectionFun{T}(β) where {T}
        bt = convert(T, β)
        return new{T}(bt, exp(-bt))
    end
end
function ModifiedHeavisideProjectionFun(β::Real)
    return ModifiedHeavisideProjectionFun{typeof(float(β))}(β)
end
function Base.setproperty!(P::ModifiedHeavisideProjectionFun{T}, f::Symbol, v) where {T}
    if f === :β
        bt = convert(T, v)
        setfield!(P, :β, bt)
        setfield!(P, :e, exp(-bt))
    elseif f === :e
        setfield!(P, :e, convert(T, v))
    else
        throw(ArgumentError("ModifiedHeavisideProjectionFun has no settable field $f."))
    end
    return v
end
@inline function (P::ModifiedHeavisideProjectionFun)(x::Real)
    return exp(-P.β * (1 - x)) - (1 - x) * P.e
end

"""
    SigmoidProjectionFun(β)

Sigmoid projection with steepness `β`. `y = 1 / (1 + exp((β+1)*(-x+0.5)))`.
The slope `β + 1` is cached and updated whenever `β` is assigned.
"""
mutable struct SigmoidProjectionFun{T} <: AbstractProjection
    β::T
    slope::T
    function SigmoidProjectionFun{T}(β) where {T}
        bt = convert(T, β)
        return new{T}(bt, bt + one(T))
    end
end
SigmoidProjectionFun(β::Real) = SigmoidProjectionFun{typeof(float(β))}(β)
function Base.setproperty!(P::SigmoidProjectionFun{T}, f::Symbol, v) where {T}
    if f === :β
        bt = convert(T, v)
        setfield!(P, :β, bt)
        setfield!(P, :slope, bt + one(T))
    elseif f === :slope
        setfield!(P, :slope, convert(T, v))
    else
        throw(ArgumentError("SigmoidProjectionFun has no settable field $f."))
    end
    return v
end
@inline (P::SigmoidProjectionFun)(x::Real) = 1 / (1 + exp(P.slope * (-x + 0.5)))

"""
    ThresholdProjectionFun(β, η=0.5)

Normalized tanh threshold projection of Wang, Lazarov and Sigmund (2011),

    T_{β,η}(x) = (tanh(β η) + tanh(β (x - η))) /
                 (tanh(β η) + tanh(β (1 - η))).

It maps `0` to `0` and `1` to `1` and has threshold parameter `η` in `(0, 1)`
(its transition midpoint is `η` in the sharp-projection limit). Both `β` and
`η` are mutable fields for continuation workflows. The default `η = 0.5`
gives a symmetric projection; smaller `η` dilates solid regions and larger
`η` erodes them.
"""
mutable struct ThresholdProjectionFun{T<:Real} <: AbstractProjection
    β::T
    η::T
    tanh_η::T
    denom::T
    function ThresholdProjectionFun{T}(β, η) where {T}
        bt = convert(T, β)
        etat = convert(T, η)
        th = tanh(bt * etat)
        den = th + tanh(bt * (one(T) - etat))
        return new{T}(bt, etat, th, den)
    end
end

function ThresholdProjectionFun(β::Real, η::Real=0.5)
    isfinite(β) && β > zero(β) || throw(
        ArgumentError("ThresholdProjectionFun: β must be positive and finite; got $β.")
    )
    isfinite(η) && zero(η) < η < one(η) || throw(
        ArgumentError(
            "ThresholdProjectionFun: η must lie strictly between 0 and 1; got $η."
        ),
    )
    T = promote_type(typeof(float(β)), typeof(float(η)))
    return ThresholdProjectionFun{T}(β, η)
end

function ThresholdProjectionFun(; beta::Real=2.0, eta::Real=0.5)
    return ThresholdProjectionFun(beta, eta)
end

function Base.setproperty!(P::ThresholdProjectionFun{T}, f::Symbol, v) where {T}
    if f === :β
        bt = convert(T, v)
        isfinite(bt) && bt > zero(T) || throw(
            ArgumentError("ThresholdProjectionFun: β must be positive and finite; got $v."),
        )
        setfield!(P, :β, bt)
        th = tanh(bt * P.η)
        setfield!(P, :tanh_η, th)
        setfield!(P, :denom, th + tanh(bt * (one(T) - P.η)))
    elseif f === :η
        etat = convert(T, v)
        isfinite(etat) && zero(T) < etat < one(T) || throw(
            ArgumentError(
                "ThresholdProjectionFun: η must lie strictly between 0 and 1; got $v."
            ),
        )
        setfield!(P, :η, etat)
        th = tanh(P.β * etat)
        setfield!(P, :tanh_η, th)
        setfield!(P, :denom, th + tanh(P.β * (one(T) - etat)))
    elseif f === :tanh_η
        setfield!(P, :tanh_η, convert(T, v))
    elseif f === :denom
        setfield!(P, :denom, convert(T, v))
    else
        throw(ArgumentError("ThresholdProjectionFun has no settable field $f."))
    end
    return v
end

@inline function (P::ThresholdProjectionFun)(x::Real)
    return (P.tanh_η + tanh(P.β * (x - P.η))) / P.denom
end

import Base: copy
copy(p::TP) where {TP<:AbstractPenalty} = TP(p.p)
copy(::LinearPenaltyFun{T}) where {T} = LinearPenaltyFun{T}()
copy(p::HeavisideProjectionFun) = HeavisideProjectionFun(p.β)
copy(p::SigmoidProjectionFun) = SigmoidProjectionFun(p.β)
copy(p::ThresholdProjectionFun) = ThresholdProjectionFun(copy(p.β), copy(p.η))
copy(p::ProjectedPenaltyFun) = ProjectedPenaltyFun(copy(p.penalty), copy(p.proj))

function Utilities.setpenalty!(P::AbstractPenalty, p)
    p isa Number || throw(ArgumentError("Unsupported penalty value $p; expected a number."))
    P.p = p
    return P
end
function Utilities.setpenalty!(P::ProjectedPenaltyFun, p)
    p isa Number || throw(ArgumentError("Unsupported penalty value $p; expected a number."))
    Utilities.setpenalty!(P.penalty, p)
    return P
end
function Utilities.setpenalty!(::LinearPenaltyFun, p)
    return throw(
        ArgumentError(
            "LinearPenaltyFun has no penalty exponent; replacing it with p=$p is not supported.",
        ),
    )
end

_penalty_scalar_type(::AbstractPenalty{T}) where {T} = T

function _penalty_value_and_derivative(P::PowerPenaltyFun, x::Real)
    T = promote_type(typeof(float(x)), _penalty_scalar_type(P))
    xt = convert(T, x)
    pt = convert(T, P.p)
    val = xt^pt
    deriv = pt * xt^(pt - one(T))
    return val, deriv
end

function _penalty_value_and_derivative(P::RationalPenaltyFun, x::Real)
    T = promote_type(typeof(float(x)), _penalty_scalar_type(P))
    xt = convert(T, x)
    pt = convert(T, P.p)
    d = one(T) + pt * (one(T) - xt)
    return xt / d, (one(T) + pt) / (d * d)
end

function _penalty_value_and_derivative(::LinearPenaltyFun, x::Real)
    T = typeof(float(x))
    xt = convert(T, x)
    return xt, one(T)
end

function _penalty_value_and_derivative(P::SinhPenaltyFun, x::Real)
    T = promote_type(typeof(float(x)), _penalty_scalar_type(P))
    xt = convert(T, x)
    pt = convert(T, P.p)
    inv_sinh = convert(T, P.inv_sinh_p)
    return sinh(pt * xt) * inv_sinh, pt * cosh(pt * xt) * inv_sinh
end

function _projection_value_and_derivative(P::HeavisideProjectionFun, x::Real)
    T = promote_type(typeof(float(x)), typeof(P.β), typeof(P.e))
    xt = convert(T, x)
    bt = convert(T, P.β)
    e = convert(T, P.e)
    emx = exp(-bt * xt)
    return one(T) - emx + xt * e, bt * emx + e
end

function _projection_value_and_derivative(P::SigmoidProjectionFun, x::Real)
    T = promote_type(typeof(float(x)), typeof(P.β), typeof(P.slope))
    xt = convert(T, x)
    s = convert(T, P.slope)
    z = one(T) / (one(T) + exp(s * (convert(T, 0.5) - xt)))
    return z, s * z * (one(T) - z)
end

function _projection_value_and_derivative(P::ThresholdProjectionFun, x::Real)
    T = promote_type(
        typeof(float(x)), typeof(P.β), typeof(P.η), typeof(P.tanh_η), typeof(P.denom)
    )
    xt = convert(T, x)
    b = convert(T, P.β)
    eta = convert(T, P.η)
    th_eta = convert(T, P.tanh_η)
    denom = convert(T, P.denom)
    th = tanh(b * (xt - eta))
    return (th_eta + th) / denom, b * (one(T) - th * th) / denom
end

function _penalty_value_and_derivative(P::ProjectedPenaltyFun, x::Real)
    y, dy = _projection_value_and_derivative(P.proj, x)
    v, dv = _penalty_value_and_derivative(P.penalty, y)
    return v, dv * dy
end

function _penalty_value_and_derivative(P::AbstractPenalty, x::Real)
    T = promote_type(typeof(float(x)), _penalty_scalar_type(P))
    xt = convert(T, x)
    d = ForwardDiff.Dual{T}(xt, one(T))
    y = P(d)
    if y isa ForwardDiff.Dual
        return y.value, y.partials[1]
    end
    return convert(T, y), zero(T)
end

function _projection_value_and_derivative(P::AbstractProjection, x::Real)
    T = typeof(float(x))
    xt = convert(T, x)
    d = ForwardDiff.Dual{T}(xt, one(T))
    y = P(d)
    if y isa ForwardDiff.Dual
        return y.value, y.partials[1]
    end
    return convert(T, y), zero(T)
end

function get_ρ(x_e::Real, penalty::AbstractPenalty, xmin::Real)
    T = promote_type(typeof(float(x_e)), typeof(float(xmin)), _penalty_scalar_type(penalty))
    xe = convert(T, x_e)
    xm = convert(T, xmin)
    val = if PENALTY_BEFORE_INTERPOLATION
        density(penalty(xe), xm)
    else
        penalty(density(xe, xm))
    end
    return convert(T, val)
end

function get_ρ_dρ(x_e::Real, penalty::AbstractPenalty, xmin::Real)
    T = promote_type(typeof(float(x_e)), typeof(float(xmin)), _penalty_scalar_type(penalty))
    xe = convert(T, x_e)
    xm = convert(T, xmin)
    if PENALTY_BEFORE_INTERPOLATION
        val, dval = _penalty_value_and_derivative(penalty, xe)
        ρ = density(val, xm)
        dρ = (one(T) - xm) * dval
        return convert(T, ρ), convert(T, dρ)
    else
        d = density(xe, xm)
        val, dval = _penalty_value_and_derivative(penalty, d)
        dρ = (one(T) - xm) * dval
        return convert(T, val), convert(T, dρ)
    end
end

"""
    _restore_penalty!(dst, src)

Restore `dst` to the state of `src` in place. Used by pullbacks that must
return the solver to a forward evaluation's penalty state without replacing the
solver's penalty object identity.
"""
function _restore_fields!(dst, src)
    typeof(dst) === typeof(src) || throw(
        ArgumentError(
            "Cannot restore penalty state of type $(typeof(dst)) from $(typeof(src))."
        ),
    )
    if dst isa ProjectedPenaltyFun
        _restore_fields!(dst.penalty, src.penalty)
        _restore_fields!(dst.proj, src.proj)
    elseif ismutabletype(typeof(dst))
        for f in fieldnames(typeof(dst))
            setfield!(dst, f, getfield(src, f))
        end
    elseif !isequal(dst, src)
        throw(
            ArgumentError(
                "Cannot restore immutable $(typeof(dst)) state from a different value."
            ),
        )
    end
    return dst
end

function _restore_penalty!(dst::AbstractPenalty, src::AbstractPenalty)
    return _restore_fields!(dst, src)
end
