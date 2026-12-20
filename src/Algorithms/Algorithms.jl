module Algorithms

using Nonconvex, ..Functions, Parameters
using ..TopOpt: PseudoDensities
using ..TopOptProblems: getdomainmask
using ..CheqFilters: AbstractCheqFilter, DensityFilterFun, SensFilterFun, gradient!
using Parameters: @unpack, @pack!
using ..Utilities
using LinearAlgebra: dot, rmul!
using Random: rand, seed!
using Zygote: pullback
using Ferrite: getncells
using StaticArrays: MVector
using Ferrite
using Zygote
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
# filters propagate the gradient through their cached operators directly; the
# Zygote pullback remains a fallback for general nonlinear filters.
function _filtered_compliance_sensitivity!(sens, comp::ComplianceFun, filter, x)
    return _filtered_compliance_sensitivity!(sens, comp, filter, x, nothing)
end

function _evaluate_representation(comp::ComplianceFun, filter, representation, x)
    filtered = filter(PseudoDensities(x))
    return representation === nothing ? comp(filtered) : comp(representation(filtered.x))
end

function _filtered_compliance_sensitivity!(
    sens, comp::ComplianceFun, filter, x, representation
)
    if filter isa DensityFilterFun || filter isa SensFilterFun
        filtered = filter(PseudoDensities(x))
        if representation === nothing
            val = comp(filtered)
            gradient!(sens, filter, comp.grad)
            return val
        elseif representation isa DensityRepresentation
            val = comp(representation(filtered.x))
            if representation.mask === nothing
                gradient!(sens, filter, comp.grad)
            else
                gradient!(sens, filter, comp.grad .* representation.mask)
            end
            return val
        end
    end
    f =
        z -> begin
            filtered = filter(PseudoDensities(z))
            if representation === nothing
                comp(filtered)
            else
                comp(representation(filtered.x))
            end
        end
    val, pb = Zygote.pullback(f, x)
    g = pb(one(val))[1]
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
