"""
    AbstractDesignRepresentation

Abstract supertype for design-variable parameterizations that map a design
vector to a full element density/area-fraction field (`PseudoDensities` in
Ferrite cell order). A design representation is independent of the objective,
constraints, and optimizer, so density-based and level-set representations can
use the same problem, FEA solver, `ComplianceFun`, `VolumeFun`, and
`StressPNormFun` composition.
"""
abstract type AbstractDesignRepresentation end

"""
    design_dimension(rep::AbstractDesignRepresentation)

Return the number of design variables in `rep`.
"""
function design_dimension end

"""
    DensityRepresentation(problem::StiffnessTopOptProblem; mask=getdomainmask(problem))

Element-density design representation: the design vector has one entry per
Ferrite cell and maps directly to `PseudoDensities`. When `mask` is present,
cells with `mask[e] == false` are forced to density zero and receive zero
gradient, so excluded domain cells do not contribute to objectives or volume.
"""
struct DensityRepresentation{TProb,TM} <: AbstractDesignRepresentation
    problem::TProb
    mask::TM
end

function DensityRepresentation(
    problem::StiffnessTopOptProblem; mask=TopOptProblems.getdomainmask(problem)
)
    ncells = Ferrite.getncells(TopOptProblems.getdh(problem).grid)
    mask_t = if mask === nothing
        nothing
    else
        length(mask) == ncells || throw(
            DimensionMismatch(
                "DensityRepresentation: mask has length $(length(mask)); expected $ncells.",
            ),
        )
        BitVector(mask)
    end
    return DensityRepresentation(problem, mask_t)
end

"""
    DensityRepresentation(rep::AbstractDesignRepresentation)

Return an element-density representation equivalent to `rep`. A
`DensityRepresentation` is returned unchanged; other representations convert
using their problem and mask so element-based algorithms can accept them without
recomputing the underlying parameterization.

```julia
density_rep = DensityRepresentation(levelset_rep)
```
"""
DensityRepresentation(rep::DensityRepresentation) = rep
function DensityRepresentation(rep::AbstractDesignRepresentation)
    return throw(
        ArgumentError(
            "DensityRepresentation: no element-density conversion is defined for $(typeof(rep)); define DensityRepresentation(rep).",
        ),
    )
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::DensityRepresentation)
    return println(io, "TopOpt element-density design representation")
end

function design_dimension(r::DensityRepresentation)
    return Ferrite.getncells(TopOptProblems.getdh(r.problem).grid)
end

function (r::DensityRepresentation)(x::AbstractVector)
    n = design_dimension(r)
    length(x) == n || throw(
        DimensionMismatch(
            "DensityRepresentation: expected $n design variables, got $(length(x))."
        ),
    )
    if r.mask === nothing
        return PseudoDensities(x)
    end
    return PseudoDensities(x .* r.mask)
end

function ChainRulesCore.rrule(r::DensityRepresentation, x::AbstractVector)
    y = r(x)
    function pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Δx = hasproperty(Δ, :x) ? Δ.x : Δ
        if r.mask === nothing
            return NoTangent(), Δx
        end
        return NoTangent(), Δx .* r.mask
    end
    return y, pullback
end
