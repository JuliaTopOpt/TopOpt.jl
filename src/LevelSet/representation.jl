"""
    LevelSetRepresentation(problem::StiffnessTopOptProblem; bandwidth=nothing,
        mask=getdomainmask(problem), phi_bound=nothing)

Level-set design representation for a problem on a `RectilinearGrid`. Design
variables are nodal signed-distance values in level-set node order (x-fastest);
the representation maps them to `PseudoDensities` of element area fractions in
Ferrite cell order using [`LevelSetAreaFractionsFun`](@ref). If the problem has
a domain mask, excluded cells are forced to zero density and receive zero
gradient. `phi_bound` is the half-width of the signed-distance box used by
optimization drivers; it defaults to four interface bandwidths.
"""
struct LevelSetRepresentation{T,TProb,TAF,TM} <: AbstractDesignRepresentation
    problem::TProb
    area_fractions::TAF
    mask::TM
    phi_bound::T
end

function LevelSetRepresentation(
    problem::StiffnessTopOptProblem;
    bandwidth=nothing,
    mask=TopOptProblems.getdomainmask(problem),
    phi_bound=nothing,
)
    _require_rect_grid(problem)
    T = TopOptProblems.floattype(problem)
    af = LevelSetAreaFractionsFun(problem; bandwidth)
    mask_t = if mask === nothing
        nothing
    else
        length(mask) == af.n_cells || throw(
            DimensionMismatch(
                "LevelSetRepresentation: mask has length $(length(mask)); expected $(af.n_cells).",
            ),
        )
        BitVector(mask)
    end
    phi_bound_t = T(phi_bound === nothing ? 4 * af.bandwidth : phi_bound)
    phi_bound_t > 0 || throw(
        ArgumentError(
            "LevelSetRepresentation: phi_bound must be positive, got $phi_bound."
        ),
    )
    return LevelSetRepresentation{T,typeof(problem),typeof(af),typeof(mask_t)}(
        problem, af, mask_t, phi_bound_t
    )
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::LevelSetRepresentation)
    return println(io, "TopOpt level-set design representation")
end

function design_dimension(r::LevelSetRepresentation)
    return r.area_fractions.n_nodes
end

function (r::LevelSetRepresentation)(x::AbstractVector)
    n = design_dimension(r)
    length(x) == n || throw(
        DimensionMismatch(
            "LevelSetRepresentation: expected $n design variables, got $(length(x))."
        ),
    )
    α = r.area_fractions(x)
    r.mask === nothing && return α
    return PseudoDensities(α.x .* r.mask)
end

function ChainRulesCore.rrule(r::LevelSetRepresentation, x::AbstractVector)
    n = design_dimension(r)
    length(x) == n || throw(
        DimensionMismatch(
            "LevelSetRepresentation rrule: expected $n design variables, got $(length(x)).",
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
