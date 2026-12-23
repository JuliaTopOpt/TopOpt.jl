"""
    SignedDistanceDensityMap(problem::StiffnessTopOptProblem; interface_width=nothing,
        mask=getdomainmask(problem), phi_bound=nothing)

Differentiable map from nodal signed-distance design variables to
`PseudoDensities` of element area fractions for a problem on a
`RectilinearGrid`. Design variables are in level-set node order (x-fastest);
outputs are in Ferrite cell order and are computed by
[`LevelSetAreaFractionsFun`](@ref). If the problem has a domain mask, excluded
cells are forced to zero density and receive zero gradient. `phi_bound` is the
half-width of the signed-distance box used by optimization drivers; it defaults
to four interface widths.
"""
struct SignedDistanceDensityMap{T,TProb,TAF,TM} <: AbstractDesignRepresentation
    problem::TProb
    area_fractions::TAF
    mask::TM
    phi_bound::T
end

function SignedDistanceDensityMap(
    problem::StiffnessTopOptProblem;
    interface_width=nothing,
    mask=TopOptProblems.getdomainmask(problem),
    phi_bound=nothing,
)
    _require_rect_grid(problem)
    T = TopOptProblems.floattype(problem)
    af = LevelSetAreaFractionsFun(problem; interface_width)
    mask_t = if mask === nothing
        nothing
    else
        length(mask) == af.n_cells || throw(
            DimensionMismatch(
                "SignedDistanceDensityMap: mask has length $(length(mask)); expected $(af.n_cells).",
            ),
        )
        BitVector(mask)
    end
    phi_bound_t = T(phi_bound === nothing ? 4 * af.interface_width : phi_bound)
    phi_bound_t > 0 || throw(
        ArgumentError(
            "SignedDistanceDensityMap: phi_bound must be positive, got $phi_bound."
        ),
    )
    return SignedDistanceDensityMap{T,typeof(problem),typeof(af),typeof(mask_t)}(
        problem, af, mask_t, phi_bound_t
    )
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::SignedDistanceDensityMap)
    return println(io, "TopOpt signed-distance-to-density map")
end

function initial_signed_distance(rep::SignedDistanceDensityMap, holes=())
    return initial_signed_distance(rep.problem, holes)
end

function DensityRepresentation(rep::SignedDistanceDensityMap)
    return DensityRepresentation(rep.problem; mask=rep.mask)
end

function design_dimension(r::SignedDistanceDensityMap)
    return r.area_fractions.n_nodes
end

function (r::SignedDistanceDensityMap)(x::AbstractVector)
    n = design_dimension(r)
    length(x) == n || throw(
        DimensionMismatch(
            "SignedDistanceDensityMap: expected $n design variables, got $(length(x))."
        ),
    )
    α = r.area_fractions(x)
    r.mask === nothing && return α
    return PseudoDensities(α.x .* r.mask)
end

function ChainRulesCore.rrule(r::SignedDistanceDensityMap, x::AbstractVector)
    n = design_dimension(r)
    length(x) == n || throw(
        DimensionMismatch(
            "SignedDistanceDensityMap rrule: expected $n design variables, got $(length(x)).",
        ),
    )
    α, area_pullback = ChainRulesCore.rrule(r.area_fractions, x)
    y = r.mask === nothing ? α : PseudoDensities(α.x .* r.mask)
    function pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), zero(x)
        Δx = hasproperty(Δ, :x) ? Δ.x : Δ
        if r.mask !== nothing
            Δx = Δx .* r.mask
        end
        grad = area_pullback(Δx)[2]
        return NoTangent(), grad
    end
    return y, pullback
end
