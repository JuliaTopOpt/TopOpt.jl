module Algorithms

using Nonconvex, ..Functions, Parameters
using DifferentiationInterface: DifferentiationInterface
using ..TopOpt: PseudoDensities
using ..TopOptProblems: getdomainmask
using ..CheqFilters:
    AbstractCheqFilter, DensityFilterFun, SensFilterFun, gradient!, design_dependent
using Parameters: @unpack, @pack!
using ..Utilities
using LinearAlgebra: dot, rmul!
using Random: rand, seed!
using Ferrite: getncells
using StaticArrays: MVector
using Ferrite
using Random

export BESO, GESO, TopOptAlgorithm

"""
    TopOptAlgorithm

Abstract base type for topology-optimization-specific algorithms
(`BESO`, `GESO`). General-purpose nonlinear optimizers (MMA, IPOPT, TOBS) are
provided through `Nonconvex.jl` and are not subtypes of this abstract type.
"""
abstract type TopOptAlgorithm end

# Evaluate compliance on the filtered design and fill `sens` with the gradient
# with respect to the unfiltered design variables. Linear density/sensitivity
# filters propagate the gradient through their cached operators directly;
# `DifferentiationInterface.value_and_gradient` handles general nonlinear
# filters using the active `NonconvexCore` AD backend with stateless multi-arg
# `Constant` contexts.
# BESO and GESO work on binary 0/1 designs. The density-weighted sensitivity
# schemes (Sigmund 1997, Borrvall 2001) divide by max(ρ_e, ε) or by the local
# density, which multiplies the sensitivity numbers of void elements by up to
# 1/ε and breaks the add/remove ranking; they are meant for continuous designs.
function _check_binary_sens_filter(filter, name)
    filter isa SensFilterFun &&
        design_dependent(filter) &&
        throw(
            ArgumentError(
                "$name works on binary designs and needs a design-independent sensitivity filter " *
                "(scheme=:plain or :bilateral), got scheme=:$(filter.scheme). The density-weighted " *
                "schemes divide void-element sensitivities by ε; use them with OC or SIMP updates.",
            ),
        )
    return nothing
end

function _filtered_compliance_sensitivity!(sens, comp::ComplianceFun, filter, x)
    return _filtered_compliance_sensitivity!(sens, comp, filter, x, nothing)
end

function _evaluate_representation(comp::ComplianceFun, filter, representation, x)
    filtered = filter(PseudoDensities(x))
    return representation === nothing ? comp(filtered) : comp(representation(filtered.x))
end

function _eval_filtered_compliance(z, comp, filter, ::Nothing)
    return comp(filter(PseudoDensities(z)))
end
function _eval_filtered_compliance(z, comp, filter, mask::AbstractVector)
    return comp(PseudoDensities(filter(PseudoDensities(z)).x .* mask))
end
function _eval_filtered_compliance(z, comp, filter, representation)
    return comp(representation(filter(PseudoDensities(z)).x))
end

function _filtered_compliance_sensitivity!(
    sens, comp::ComplianceFun, filter, x, representation
)
    if filter isa DensityFilterFun || filter isa SensFilterFun
        filtered = filter(PseudoDensities(x))
        if representation === nothing
            val = comp(filtered)
            gradient!(sens, filter, comp.grad, x)
            return val
        elseif representation isa DensityRepresentation
            val = comp(representation(filtered.x))
            if representation.mask === nothing
                gradient!(sens, filter, comp.grad, x)
            else
                gradient!(sens, filter, comp.grad .* representation.mask, x)
            end
            return val
        end
    end
    ctx = representation isa DensityRepresentation ? representation.mask : representation
    backend = Nonconvex.NonconvexCore.get_ad_backend()
    val, g = DifferentiationInterface.value_and_gradient(
        _eval_filtered_compliance,
        backend,
        x,
        DifferentiationInterface.Constant(comp),
        DifferentiationInterface.Constant(filter),
        DifferentiationInterface.Constant(ctx),
    )
    copyto!(sens, g)
    return val
end

function _effective_white(problem, white, black, nel)
    mask = getdomainmask(problem)
    if !isempty(black) && mask !== nothing && any(i -> black[i] && !mask[i], 1:nel)
        throw(
            ArgumentError(
                "black elements must lie inside the active design domain (domain_mask is false on a black element).",
            ),
        )
    end
    mask === nothing && return white
    length(white) == 0 && return BitVector(.!mask)
    length(white) == nel ||
        throw(DimensionMismatch("white must have length $nel (got $(length(white)))"))
    white_eff = BitVector(white)
    white_eff .|= .!mask
    return white_eff
end

# Set black elements to solid (`1`) and white elements to void (`0`) in both
# the design vector `vars` and its rounded `topology`, leaving all other
# elements untouched. Shared by `BESO` and `GESO`.
function initialize_black_white!(topology, vars, black, white)
    T = eltype(topology)
    @inbounds for i in eachindex(topology)
        if !isempty(black) && black[i]
            topology[i] = T(1)
            vars[i] = T(1)
        elseif !isempty(white) && white[i]
            topology[i] = T(0)
            vars[i] = T(0)
        end
    end
    return nothing
end

# Bidirectional evolutionary strctural optimisation
include("beso.jl")

# Genetic evolutionary structural optimisation
include("geso.jl")

end
