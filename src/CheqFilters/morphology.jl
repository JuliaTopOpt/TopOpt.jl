# Nonlinear density filters: the morphology-based filters of Sigmund (2007),
# Sect. 4, with the operation orders of Schevenels & Sigmund (2016), and the
# bilateral density filter of Wang & Wang (2005) (Sigmund 2007, eqs. 26–27).

const MORPHOLOGY_OPERATIONS = (
    :dilate, :erode, :open, :close, :close_open, :open_close, :open_close_mean
)

"""
    MorphologyFilterFun(solver; rmin, operation=:dilate, β=1.0, kernel=:constant)

Morphology-based black-and-white density filter of [Sigmund2007](@cite). The
dilation is the Kreisselmeier–Steinhauser smooth maximum over the
neighbourhood (eq. 18) and the erosion the corresponding smooth minimum
(eq. 19):

    dilate(ρ)_e = log(Σ_i ŵ_ei exp(β ρ_i)) / β,
    erode(ρ)_e  = 1 − log(Σ_i ŵ_ei exp(β (1 − ρ_i))) / β,

with `ŵ_ei = w_ei / Σ_k w_ek` the normalized kernel weights (constant weights
in the paper; any element kernel `:constant`, `:cone`, `:gaussian` is
accepted, as in [SchevenelsSigmund2016](@cite)). For `β → 0` both reduce to the
plain average; for `β → ∞` to the max and min operators. `operation`:

| `operation` | filter | effect |
|---|---|---|
| `:dilate` | dilation (eq. 18) | minimum member size (a deposition tool of radius `rmin`) |
| `:erode` | erosion (eq. 19) | minimum hole size ("machining" tool) |
| `:close` | erode ∘ dilate (eq. 20) | fills holes smaller than the filter, volume preserving |
| `:open` | dilate ∘ erode (eq. 21) | removes members smaller than the filter, volume preserving |
| `:close_open` | close ∘ open: opening followed by closing | |
| `:open_close` | open ∘ close: closing followed by opening | |
| `:open_close_mean` | `(open + close)/2` (eq. 24) | the cheaper average of [Sigmund2007](@cite) |

The names of the two four-step filters follow [SchevenelsSigmund2016](@cite)
and image processing; the text of [Sigmund2007](@cite) has them swapped.
[SchevenelsSigmund2016](@cite) also show that they do not guarantee length
scales in both phases.

`β` is a mutable field: raise it by continuation (the paper starts at 0.2 and
ends at 200). The filter is differentiable through Zygote. Plot the filtered
field, not the design variables.
"""
mutable struct MorphologyFilterFun{T,TW<:AbstractMatrix{T},TK<:AbstractFilterKernel} <:
               AbstractDensityFilter
    weights::TW
    rmin::T
    operation::Symbol
    β::T
    kernel::TK
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, f::MorphologyFilterFun)
    return println(io, "TopOpt morphology filter (:$(f.operation), β = $(f.β))")
end
Nonconvex.NonconvexCore.getdim(f::MorphologyFilterFun) = size(f.weights, 1)

function MorphologyFilterFun(
    solver::AbstractFEASolver; rmin, operation::Symbol=:dilate, β=1.0, kernel=:constant
)
    operation in MORPHOLOGY_OPERATIONS || throw(
        ArgumentError(
            "MorphologyFilterFun: unknown operation :$operation. Use one of $(join(":" .* string.(MORPHOLOGY_OPERATIONS), ", ")).",
        ),
    )
    T = eltype(solver.elementinfo.cellvolumes)
    rmin_t = convert(T, rmin)
    rmin_t > 0 ||
        throw(ArgumentError("MorphologyFilterFun: rmin must be positive, got $rmin."))
    isfinite(β) && β > 0 ||
        throw(ArgumentError("MorphologyFilterFun: β must be positive, got $β."))
    k = filter_kernel(kernel)
    k isa Union{ConeKernel,GaussianKernel,ConstantKernel} || throw(
        ArgumentError(
            "MorphologyFilterFun: kernel must be :constant, :cone or :gaussian, got $k."
        ),
    )
    W = element_weight_matrix(solver.problem, rmin_t, k)
    Ŵ = Diagonal(inv.(vec(sum(W; dims=2)))) * W
    return MorphologyFilterFun(Ŵ, rmin_t, operation, convert(T, β), k)
end

# Smooth maximum over each neighbourhood, Sigmund (2007) eq. (18), shifted by
# max(x) so that exp does not overflow for large β.
function morph_dilate(Ŵ::AbstractMatrix, x::AbstractVector, β::Real)
    m = maximum(x)
    return log.(Ŵ * exp.(β .* (x .- m))) ./ β .+ m
end
function ChainRulesCore.rrule(::typeof(morph_dilate), Ŵ, x::AbstractVector, β::Real)
    m = maximum(x)
    ex = exp.(β .* (x .- m))
    S = Ŵ * ex
    y = log.(S) ./ β .+ m
    function morph_dilate_pullback(Δ)
        Δy = ChainRulesCore.unthunk(Δ)
        Δy isa ChainRulesCore.AbstractZero &&
            return (NoTangent(), NoTangent(), ZeroTangent(), NoTangent())
        # ∂y_e/∂x_i = Ŵ_ei exp(β x_i) / Σ_k Ŵ_ek exp(β x_k)
        return (NoTangent(), NoTangent(), ex .* (Ŵ' * (Δy ./ S)), NoTangent())
    end
    return y, morph_dilate_pullback
end
morph_erode(Ŵ, x, β) = 1 .- morph_dilate(Ŵ, 1 .- x, β)

function _morphology(f::MorphologyFilterFun, x::AbstractVector)
    Ŵ, β, op = f.weights, f.β, f.operation
    D(z) = morph_dilate(Ŵ, z, β)
    E(z) = morph_erode(Ŵ, z, β)
    op === :dilate && return D(x)
    op === :erode && return E(x)
    op === :close && return E(D(x))
    op === :open && return D(E(x))
    op === :close_open && return E(D(D(E(x))))
    op === :open_close && return D(E(E(D(x))))
    return (E(D(x)) .+ D(E(x))) ./ 2 # :open_close_mean
end

function (f::MorphologyFilterFun)(x::PseudoDensities{I,P}) where {I,P}
    return PseudoDensities{I,P,true}(_morphology(f, x.x))
end

"""
    BilateralDensityFilterFun(solver; rmin, σr=1.0, kernel=GaussianKernel(0.5))

Bilateral density filter of [WangWang2005](@cite) in the form of
[Sigmund2007](@cite), eqs. (26)–(27): besides the distance weight `w_ei`, each
neighbour is weighted by how close its density is to that of the element,

    ρ̃_e = Σ_i w_ei w̃_ei v_i ρ_i / Σ_i w_ei w̃_ei v_i,
    w̃_ei = exp(−½ ((ρ_i − ρ_e)/σr)²),   σr ∈ (0, 1].

For `σr → ∞` it is the plain density filter with the same kernel; small `σr`
preserves edges but weakens the regularization ([Sigmund2007](@cite) reports
checkerboards and mesh dependence for `σr < 1`). The default kernel is the
Gaussian with `σ = rmin/2` of [WangWang2005](@cite). The filter is nonlinear
and differentiable (a hand-written pullback).
"""
struct BilateralDensityFilterFun{T,TW<:SparseMatrixCSC{T},TV<:AbstractVector{T},TK} <:
       AbstractDensityFilter
    weights::TW      # Wt[i, e] = w_ei v_i: column e holds the neighbours of e
    cellvolumes::TV
    rmin::T
    σr::T
    kernel::TK
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, f::BilateralDensityFilterFun)
    return println(io, "TopOpt bilateral density filter (σr = $(f.σr))")
end
Nonconvex.NonconvexCore.getdim(f::BilateralDensityFilterFun) = size(f.weights, 2)

function BilateralDensityFilterFun(
    solver::AbstractFEASolver; rmin, σr=1.0, kernel=GaussianKernel(0.5)
)
    T = eltype(solver.elementinfo.cellvolumes)
    rmin_t = convert(T, rmin)
    rmin_t > 0 ||
        throw(ArgumentError("BilateralDensityFilterFun: rmin must be positive, got $rmin."))
    isfinite(σr) && σr > 0 ||
        throw(ArgumentError("BilateralDensityFilterFun: σr must be positive, got $σr."))
    k = filter_kernel(kernel)
    k isa Union{ConeKernel,GaussianKernel,ConstantKernel} || throw(
        ArgumentError(
            "BilateralDensityFilterFun: kernel must be :gaussian, :cone or :constant, got $k.",
        ),
    )
    v = solver.elementinfo.cellvolumes
    W = element_weight_matrix(solver.problem, rmin_t, k)
    Wt = sparse((W * Diagonal(collect(v)))')
    return BilateralDensityFilterFun(Wt, collect(v), rmin_t, convert(T, σr), k)
end

function _bilateral(Wt::SparseMatrixCSC, x::AbstractVector, σr)
    rows, vals = rowvals(Wt), nonzeros(Wt)
    Tout = promote_type(eltype(Wt), eltype(x))
    y = zeros(Tout, size(Wt, 2))
    for e in axes(Wt, 2)
        num = zero(Tout)
        den = zero(Tout)
        for k in nzrange(Wt, e)
            i = rows[k]
            a = vals[k] * exp(-((x[i] - x[e]) / σr)^2 / 2)
            num += a * x[i]
            den += a
        end
        y[e] = num / den
    end
    return y
end

function ChainRulesCore.rrule(
    ::typeof(_bilateral), Wt::SparseMatrixCSC, x::AbstractVector, σr
)
    y = _bilateral(Wt, x, σr)
    function bilateral_pullback(Δ)
        Δy = ChainRulesCore.unthunk(Δ)
        Δy isa ChainRulesCore.AbstractZero &&
            return (NoTangent(), NoTangent(), ZeroTangent(), NoTangent())
        rows, vals = rowvals(Wt), nonzeros(Wt)
        Δx = zeros(promote_type(eltype(Δy), eltype(y)), length(x))
        for e in axes(Wt, 2)
            den = zero(eltype(Δx))
            for k in nzrange(Wt, e)
                i = rows[k]
                den += vals[k] * exp(-((x[i] - x[e]) / σr)^2 / 2)
            end
            c = Δy[e] / den
            for k in nzrange(Wt, e)
                i = rows[k]
                t = x[i] - x[e]
                a = vals[k] * exp(-(t / σr)^2 / 2)
                # y_e = Σ a_ei x_i / Σ a_ei with a_ei = w v g(x_i − x_e), g' = −t/σr² g:
                # ∂y_e/∂x_i = (a_ei + (x_i − y_e) ∂a_ei/∂x_i) / D,  ∂a_ei/∂x_e = −∂a_ei/∂x_i
                da = -a * t / σr^2
                Δx[i] += c * (a + (x[i] - y[e]) * da)
                Δx[e] -= c * (x[i] - y[e]) * da
            end
        end
        return (NoTangent(), NoTangent(), Δx, NoTangent())
    end
    return y, bilateral_pullback
end

function (f::BilateralDensityFilterFun)(x::PseudoDensities{I,P}) where {I,P}
    return PseudoDensities{I,P,true}(_bilateral(f.weights, x.x, f.σr))
end
