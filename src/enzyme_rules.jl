module _EnzymeRules

using ChainRulesCore: ChainRulesCore, AbstractZero, Tangent, unthunk
using EnzymeCore: EnzymeCore, Active, Annotation, Const, make_zero
using EnzymeCore.EnzymeRules:
    EnzymeRules, AugmentedReturn, RevConfigWidth, needs_primal, needs_shadow
using LinearAlgebra: Symmetric
using SparseArrays: SparseMatrixCSC
using ..TopOpt: PseudoDensities
using ..CheqFilters: DensityFilterFun, SensFilterFun
using ..Functions:
    AssembleKFun,
    AssembleResidualFun,
    AssembleTangentFun,
    BlockComplianceFun,
    ComplianceFun,
    ContinuumElementKσFun,
    DisplacementFun,
    DisplacementResult,
    EigenfrequencyFun,
    ElementKFun,
    ElementResidualFun,
    ElementTangentFun,
    MeanComplianceFun,
    NonlinearComplianceFun,
    NonlinearCriticalLoadFun,
    NonlinearDisplacementFun,
    NonlinearResidualFun,
    NonlinearStabilityFun,
    NonlinearStressPNormFun,
    NonlinearStressTensorFun,
    NonlinearTangentFun,
    NonlinearTrussStressFun,
    NonlinearVonMisesStressFun,
    OutputDisplacementFun,
    SANDStabilityFun,
    StressPNormFun,
    TangentStabilityFun,
    TemperatureFun,
    TemperatureResult,
    ThermalComplianceFun,
    TrussElementKσFun,
    TrussMemberBucklingFun,
    TrussStressFun

# Concrete tape wrappers prevent abstract UnionAll ChainRules pullback closures
# (such as those capturing union-typed solver factorizations) from appearing in
# the compiled reverse-rule signature.
struct _CRTape
    pb::Any
end

struct _CRArrayTape{S}
    pb::Any
    shadow::S
end

# Enzyme stores the full cotangent for a `Symmetric` matrix in the stored
# triangle of `shadow.data`; passing the `Symmetric` wrapper directly to a
# ChainRules pullback that indexes both `(i, j)` and `(j, i)` would double-count
# off-diagonal entries.
_to_cr_cotangent(shadow) = shadow
_to_cr_cotangent(shadow::Symmetric) = shadow.data

_unwrap_tangent_dst(x) = x
_unwrap_tangent_dst(x::PseudoDensities) = x.x
_unwrap_tangent_dst(x::DisplacementResult) = x.u
_unwrap_tangent_dst(x::TemperatureResult) = x.data

function _unwrap_cr_tangent(cr::Tangent)
    if hasproperty(cr, :x)
        return unthunk(cr.x)
    elseif hasproperty(cr, :u)
        return unthunk(cr.u)
    elseif hasproperty(cr, :data)
        return unthunk(cr.data)
    end
    return throw(
        ArgumentError("TopOpt Enzyme rules: cannot unwrap tangent of type $(typeof(cr)).")
    )
end

_accum_tangent!(dst, ::AbstractZero) = nothing
_accum_tangent!(dst, ::Nothing) = nothing
function _accum_tangent!(dst, cr::Tangent)
    return _accum_tangent!(dst, _unwrap_cr_tangent(cr))
end
function _accum_tangent!(dst, cr::AbstractArray)
    arr = _unwrap_tangent_dst(dst)
    if eltype(arr) <: AbstractArray
        for i in eachindex(arr, cr)
            ci = unthunk(cr[i])
            (ci isa AbstractZero || ci === nothing) && continue
            if ismutable(arr[i])
                _accum_tangent!(arr[i], ci)
            else
                arr[i] += ci
            end
        end
    else
        arr .+= cr
    end
    return nothing
end

_zero_shadow!(::Nothing) = nothing
_zero_shadow!(s::PseudoDensities) = _zero_shadow!(s.x)
_zero_shadow!(s::DisplacementResult) = _zero_shadow!(s.u)
_zero_shadow!(s::TemperatureResult) = _zero_shadow!(s.data)
_zero_shadow!(s::Symmetric) = _zero_shadow!(s.data)
function _zero_shadow!(s::SparseMatrixCSC)
    nz = s.nzval
    for i in eachindex(nz)
        nz[i] = zero(nz[i])
    end
    return nothing
end
function _zero_shadow!(s::AbstractArray)
    if eltype(s) <: AbstractArray
        for i in eachindex(s)
            si = s[i]
            if ismutable(si)
                _zero_shadow!(si)
            else
                s[i] = zero(si)
            end
        end
    else
        for i in eachindex(s)
            s[i] = zero(s[i])
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 1-argument solver, adjoint, heuristic, and PDE-filter functors
# ---------------------------------------------------------------------------
# Pure-Julia nonlinear filters, projections, geometry maps, and level-set maps
# (VolumeFun, MorphologyFilterFun, BilateralDensityFilterFun,
# HeavisideProjectionFun, PerimeterFun, BSplineDensityMap, CapsuleDensityMap,
# MorphableComponentDensityMap, LevelSetAreaFractionsFun, etc.) are
# differentiated natively by Enzyme without custom rules. Linear
# `DensityFilterFun` uses its analytic transpose pullback so Enzyme does not
# compile `SparseArrays.mul!` into LLVM IR.

const _ScalarPseudoDensityFuns = Union{
    ComplianceFun,
    MeanComplianceFun,
    ThermalComplianceFun,
    EigenfrequencyFun,
    StressPNormFun,
    NonlinearComplianceFun,
    OutputDisplacementFun,
    NonlinearStressPNormFun,
    NonlinearStabilityFun,
    NonlinearCriticalLoadFun,
    TrussMemberBucklingFun,
}

const _ArrayPseudoDensityFuns = Union{
    DisplacementFun,
    NonlinearDisplacementFun,
    TemperatureFun,
    BlockComplianceFun,
    TrussStressFun,
    NonlinearTrussStressFun,
    NonlinearStressTensorFun,
    NonlinearVonMisesStressFun,
    ElementKFun,
    TangentStabilityFun,
    SensFilterFun,
    DensityFilterFun,
}

const _ArrayAssemblyFuns = Union{AssembleKFun,AssembleResidualFun,AssembleTangentFun}

@noinline function EnzymeRules.augmented_primal(
    config::RevConfigWidth{1},
    func::Const{<:_ScalarPseudoDensityFuns},
    ::Type{RT},
    x::Annotation{<:PseudoDensities},
) where {RT<:Active}
    val, pb = ChainRulesCore.rrule(func.val, x.val)
    primal = needs_primal(config) ? val : nothing
    return AugmentedReturn(primal, nothing, _CRTape(pb))
end

@noinline function EnzymeRules.reverse(
    config::RevConfigWidth{1},
    func::Const{<:_ScalarPseudoDensityFuns},
    dret::Active,
    tape::_CRTape,
    x::Annotation{<:PseudoDensities},
)
    if !(x isa Const)
        _, dx_cr = tape.pb(dret.val)
        _accum_tangent!(x.dval, unthunk(dx_cr))
    end
    return (nothing,)
end

@noinline function EnzymeRules.augmented_primal(
    config::RevConfigWidth{1},
    func::Const{<:_ArrayPseudoDensityFuns},
    ::Type{RT},
    x::Annotation{<:PseudoDensities},
) where {RT}
    val, pb = ChainRulesCore.rrule(func.val, x.val)
    primal = needs_primal(config) ? val : nothing
    shadow = needs_shadow(config) ? make_zero(val) : nothing
    return AugmentedReturn(primal, shadow, _CRArrayTape(pb, shadow))
end

@noinline function EnzymeRules.reverse(
    config::RevConfigWidth{1},
    func::Const{<:_ArrayPseudoDensityFuns},
    ::Type{RT},
    tape::_CRArrayTape,
    x::Annotation{<:PseudoDensities},
) where {RT}
    shadow = tape.shadow
    if shadow !== nothing
        if !(x isa Const)
            _, dx_cr = tape.pb(_to_cr_cotangent(shadow))
            _accum_tangent!(x.dval, unthunk(dx_cr))
        end
        _zero_shadow!(shadow)
    end
    return (nothing,)
end

@noinline function EnzymeRules.augmented_primal(
    config::RevConfigWidth{1},
    func::Const{<:_ArrayAssemblyFuns},
    ::Type{RT},
    x::Annotation{<:AbstractVector},
) where {RT}
    val, pb = ChainRulesCore.rrule(func.val, x.val)
    primal = needs_primal(config) ? val : nothing
    shadow = needs_shadow(config) ? make_zero(val) : nothing
    return AugmentedReturn(primal, shadow, _CRArrayTape(pb, shadow))
end

@noinline function EnzymeRules.reverse(
    config::RevConfigWidth{1},
    func::Const{<:_ArrayAssemblyFuns},
    ::Type{RT},
    tape::_CRArrayTape,
    x::Annotation{<:AbstractVector},
) where {RT}
    shadow = tape.shadow
    if shadow !== nothing
        if !(x isa Const)
            _, dx_cr = tape.pb(_to_cr_cotangent(shadow))
            _accum_tangent!(x.dval, unthunk(dx_cr))
        end
        _zero_shadow!(shadow)
    end
    return (nothing,)
end

# ---------------------------------------------------------------------------
# 2-argument SAND and geometric-stiffness functors: f(u, x::PseudoDensities)
# ---------------------------------------------------------------------------

const _TwoArgScalarFuns = SANDStabilityFun

const _TwoArgArrayFuns = Union{
    TrussElementKσFun,
    ContinuumElementKσFun,
    ElementResidualFun,
    ElementTangentFun,
    NonlinearResidualFun,
    NonlinearTangentFun,
    TangentStabilityFun,
}

@noinline function EnzymeRules.augmented_primal(
    config::RevConfigWidth{1},
    func::Const{<:_TwoArgScalarFuns},
    ::Type{RT},
    u::Annotation,
    x::Annotation{<:PseudoDensities},
) where {RT<:Active}
    val, pb = ChainRulesCore.rrule(func.val, u.val, x.val)
    primal = needs_primal(config) ? val : nothing
    return AugmentedReturn(primal, nothing, _CRTape(pb))
end

@noinline function EnzymeRules.reverse(
    config::RevConfigWidth{1},
    func::Const{<:_TwoArgScalarFuns},
    dret::Active,
    tape::_CRTape,
    u::Annotation,
    x::Annotation{<:PseudoDensities},
)
    if !(u isa Const) || !(x isa Const)
        _, du_cr, dx_cr = tape.pb(dret.val)
        !(u isa Const) && _accum_tangent!(u.dval, unthunk(du_cr))
        !(x isa Const) && _accum_tangent!(x.dval, unthunk(dx_cr))
    end
    return (nothing, nothing)
end

@noinline function EnzymeRules.augmented_primal(
    config::RevConfigWidth{1},
    func::Const{<:_TwoArgArrayFuns},
    ::Type{RT},
    u::Annotation,
    x::Annotation{<:PseudoDensities},
) where {RT}
    val, pb = ChainRulesCore.rrule(func.val, u.val, x.val)
    primal = needs_primal(config) ? val : nothing
    shadow = needs_shadow(config) ? make_zero(val) : nothing
    return AugmentedReturn(primal, shadow, _CRArrayTape(pb, shadow))
end

@noinline function EnzymeRules.reverse(
    config::RevConfigWidth{1},
    func::Const{<:_TwoArgArrayFuns},
    ::Type{RT},
    tape::_CRArrayTape,
    u::Annotation,
    x::Annotation{<:PseudoDensities},
) where {RT}
    shadow = tape.shadow
    if shadow !== nothing
        if !(u isa Const) || !(x isa Const)
            _, du_cr, dx_cr = tape.pb(_to_cr_cotangent(shadow))
            !(u isa Const) && _accum_tangent!(u.dval, unthunk(du_cr))
            !(x isa Const) && _accum_tangent!(x.dval, unthunk(dx_cr))
        end
        _zero_shadow!(shadow)
    end
    return (nothing, nothing)
end

end
