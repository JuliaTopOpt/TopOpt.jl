assert_eq(x1, x2) = x1 == x2 || throw(DimensionMismatch("assert_eq failed: $x1 != $x2"))

logistic(x) = one(x) / (one(x) + exp(-x))

function ChainRulesCore.rrule(::typeof(assert_eq), x1, x2)
    y = assert_eq(x1, x2)
    return y, _ -> (NoTangent(), NoTangent(), NoTangent())
end

"""
    MultiMaterialVariablesFun(y, nmats)

Wraps the raw per-cell, per-material decision variables `y` (length
`ncells * (nmats - 1)`) for use with `MaterialInterpolationFun`. `nmats` must
be at least 2 (including void/material 1 and the remaining materials).
"""
struct MultiMaterialVariablesFun{M<:AbstractMatrix}
    x::M
end
function MultiMaterialVariablesFun(x::AbstractVector, nmats::Int)
    nmats >= 2 || throw(
        ArgumentError("MultiMaterialVariablesFun: nmats must be at least 2, got $nmats."),
    )
    d, r = divrem(length(x), nmats - 1)
    assert_eq(r, 0)
    return MultiMaterialVariablesFun(reshape(x, d, nmats - 1))
end
"""
    element_densities(x::PseudoDensities, densities::AbstractVector)

Compute per-element physical densities from unit-sum material fractions `x`
(rows cells, columns materials) and the material `densities` vector:
`x.x * densities`.
"""
function element_densities(x::PseudoDensities, densities::AbstractVector)
    length(densities) == size(x.x, 2) || throw(
        DimensionMismatch(
            "element_densities: densities has length $(length(densities)), expected $(size(x.x, 2)) (number of materials).",
        ),
    )
    return x.x * densities
end

function Base.sum(x::MultiMaterialVariablesFun; dims=:)
    return sum(x.x; dims)
end

"""
    MaterialInterpolationFun(values, penalty)

Maps per-material decision variables through the stick-breaking logistic
transform (`tounit`) to unit-sum material fractions, then applies `penalty` and
combines them with the material property `values` (length `nmats`, including
void as the first entry). Note that `tounit` is a sequential stick-breaking
logistic transform (with log-bias so equal decision variables give uniform
fractions), not a multinomial softmax. The stored penalty object is mutated in
place by `setpenalty!`, preserving its state and type tracking.
"""
struct MaterialInterpolationFun{T,P}
    Es::Vector{T}
    penalty::P
end
function (f::MaterialInterpolationFun)(x::PseudoDensities)
    assert_eq(size(x.x, 2), length(f.Es))
    y = map(f.penalty, x.x) * f.Es
    return PseudoDensities(y)
end
function (f::MaterialInterpolationFun)(x::MultiMaterialVariablesFun)
    assert_eq(size(x.x, 2), length(f.Es) - 1)
    return f(tounit(x))
end

function Utilities.setpenalty!(interp::MaterialInterpolationFun, p::Real)
    return Utilities.setpenalty!(interp.penalty, p)
end

"""
    tounit(mv::MultiMaterialVariablesFun)

Convert `MultiMaterialVariablesFun` to unit-sum material fractions using the
stick-breaking logistic transform (rows sum to 1), so the per-cell fractions
can be passed to `MaterialInterpolationFun`.
"""
tounit(x::MultiMaterialVariablesFun) = PseudoDensities(tounit(x.x))

function tounit(x::AbstractVector)
    n = length(x) + 1
    T = eltype(x)
    stick = one(T)
    y = Vector{T}(undef, n)
    for (i, xi) in enumerate(x)
        z = logistic(xi - log(n - i))
        y[i] = z * stick
        stick *= 1 - z
    end
    y[end] = stick
    return y
end
function tounit(x::AbstractMatrix)
    m, r = size(x)
    T = eltype(x)
    y = Matrix{T}(undef, m, r + 1)
    for (row, i) in enumerate(axes(x, 1))
        y[row, :] .= tounit(view(x, i, :))
    end
    return y
end
function ChainRulesCore.rrule(::typeof(tounit), x::AbstractVector)
    y = tounit(x)
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        xv = collect(x)
        return (NoTangent(), ForwardDiff.jacobian(tounit, xv)' * collect(Δ))
    end
end
function ChainRulesCore.rrule(::typeof(tounit), x::AbstractMatrix)
    y = tounit(x)
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        T = promote_type(eltype(x), eltype(Δ))
        grad = Matrix{T}(undef, size(x))
        for (row, i) in enumerate(axes(x, 1))
            xrow = collect(view(x, i, :))
            J = ForwardDiff.jacobian(tounit, xrow)
            grad[row, :] .= J' * collect(view(Δ, i, :))
        end
        return (NoTangent(), grad)
    end
end
