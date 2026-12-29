module TopOptEnzymeCoreExt

using ChainRulesCore: ChainRulesCore, AbstractZero, Tangent, unthunk
using EnzymeCore: EnzymeCore, Active, Annotation, Const, make_zero, make_zero!
using EnzymeCore.EnzymeRules:
    EnzymeRules, AugmentedReturn, RevConfigWidth, needs_primal, needs_shadow
using LinearAlgebra: Symmetric
using TopOpt: PseudoDensities
using TopOpt.CheqFilters: DensityFilterFun, HelmholtzKernel, SensFilterFun
using TopOpt.Functions:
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

_accum_tangent!(dst, ::AbstractZero) = nothing
_accum_tangent!(dst, ::Nothing) = nothing
_accum_tangent!(dst::AbstractArray, cr::AbstractArray) = (dst .+= cr; nothing)
function _accum_tangent!(
    dst::AbstractVector{A}, cr::AbstractVector
) where {A<:AbstractArray}
    for i in eachindex(dst, cr)
        ci = unthunk(cr[i])
        (ci isa AbstractZero || ci === nothing) && continue
        if ismutabletype(A)
            _accum_tangent!(dst[i], ci)
        else
            dst[i] += ci
        end
    end
    return nothing
end
_accum_tangent!(dst::PseudoDensities, cr::Tangent) = _accum_tangent!(dst.x, unthunk(cr.x))
_accum_tangent!(dst::PseudoDensities, cr::AbstractArray) = _accum_tangent!(dst.x, cr)
function _accum_tangent!(dst::DisplacementResult, cr::Tangent)
    return _accum_tangent!(dst.u, unthunk(cr.u))
end
_accum_tangent!(dst::DisplacementResult, cr::AbstractArray) = _accum_tangent!(dst.u, cr)
function _accum_tangent!(dst::TemperatureResult, cr::Tangent)
    return _accum_tangent!(dst.data, unthunk(cr.data))
end
function _accum_tangent!(dst::TemperatureResult, cr::AbstractArray)
    return _accum_tangent!(dst.data, cr)
end
function _accum_tangent!(dst::AbstractArray, cr::Tangent)
    if hasproperty(cr, :x)
        return _accum_tangent!(dst, unthunk(cr.x))
    elseif hasproperty(cr, :u)
        return _accum_tangent!(dst, unthunk(cr.u))
    elseif hasproperty(cr, :data)
        return _accum_tangent!(dst, unthunk(cr.data))
    end
    return throw(
        ArgumentError(
            "TopOptEnzymeCoreExt: cannot accumulate tangent of type $(typeof(cr)) into $(typeof(dst)).",
        ),
    )
end

# ---------------------------------------------------------------------------
# 1-argument solver, adjoint, heuristic, and PDE-filter functors
# ---------------------------------------------------------------------------
# Pure-Julia filters, projections, geometry maps, and level-set maps
# (DensityFilterFun with non-Helmholtz kernels, VolumeFun, MorphologyFilterFun,
# BilateralDensityFilterFun, HeavisideProjectionFun, PerimeterFun,
# BSplineDensityMap, CapsuleDensityMap, MorphableComponentDensityMap,
# LevelSetAreaFractionsFun, etc.) are differentiated natively by Enzyme without
# custom rules.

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
    DensityFilterFun{<:Any,<:Any,<:Any,<:HelmholtzKernel},
}

const _ArrayAssemblyFuns = Union{AssembleKFun,AssembleResidualFun,AssembleTangentFun}

function EnzymeRules.augmented_primal(
    config::RevConfigWidth{1},
    func::Const{<:_ScalarPseudoDensityFuns},
    ::Type{RT},
    x::Annotation{<:PseudoDensities},
) where {RT<:Active}
    val, pb = ChainRulesCore.rrule(func.val, x.val)
    primal = needs_primal(config) ? val : nothing
    return AugmentedReturn(primal, nothing, _CRTape(pb))
end

function EnzymeRules.reverse(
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

function EnzymeRules.augmented_primal(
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

function EnzymeRules.reverse(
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
        make_zero!(shadow)
    end
    return (nothing,)
end

function EnzymeRules.augmented_primal(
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

function EnzymeRules.reverse(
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
        make_zero!(shadow)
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

function EnzymeRules.augmented_primal(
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

function EnzymeRules.reverse(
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

function EnzymeRules.augmented_primal(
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

function EnzymeRules.reverse(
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
        make_zero!(shadow)
    end
    return (nothing, nothing)
end

end
