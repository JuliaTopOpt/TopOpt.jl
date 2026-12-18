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
    vals = map(axes(x.x, 1)) do i
        return sum(f.penalty(x.x[i, j]) * f.Es[j] for j in axes(x.x, 2))
    end
    return PseudoDensities(vals)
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

function _tounit_row!(y, yrow, x, xrow, n::Int, ::Type{T}) where {T}
    stick = one(T)
    col_axes = axes(x, 2)
    for (j, col) in enumerate(col_axes)
        z = logistic(x[xrow, col] - log(convert(T, n - j)))
        y[yrow, j] = convert(T, z * stick)
        stick *= one(T) - z
    end
    y[yrow, n] = convert(T, stick)
    return y
end

function tounit(x::AbstractVector)
    n = length(x) + 1
    T = float(eltype(x))
    stick = one(T)
    y = Vector{T}(undef, n)
    for (i, xi) in enumerate(x)
        z = logistic(xi - log(convert(T, n - i)))
        y[i] = convert(T, z * stick)
        stick *= one(T) - z
    end
    y[end] = convert(T, stick)
    return y
end
function tounit(x::AbstractMatrix)
    m, r = size(x)
    T = float(eltype(x))
    n = r + 1
    y = similar(x, T, (axes(x, 1), Base.OneTo(n)))
    for row in axes(x, 1)
        _tounit_row!(y, row, x, row, n, T)
    end
    return y
end

function _tounit_cached!(x, z, s, n::Int, ::Type{T}) where {T}
    m = n - 1
    stick = one(T)
    s[1] = stick
    for i in 1:m
        zi = logistic(x[i] - log(convert(T, n - i)))
        z[i] = convert(T, zi)
        stick *= one(T) - zi
        s[i + 1] = convert(T, stick)
    end
    return z, s
end

function _tounit_backward!(g, Δ, z, s)
    m = length(z)
    T = promote_type(eltype(g), eltype(Δ), eltype(z), eltype(s))
    λ_s_next = convert(T, Δ[m + 1])
    for i in m:-1:1
        zi = convert(T, z[i])
        Δi = convert(T, Δ[i])
        λ_s_i = Δi * zi + λ_s_next * (one(T) - zi)
        λ_z_i = convert(T, s[i]) * (Δi - λ_s_next)
        q = zi * (one(T) - zi)
        g[i] = q * λ_z_i
        λ_s_next = λ_s_i
    end
    return g
end

function ChainRulesCore.rrule(::typeof(tounit), x::AbstractVector)
    y = tounit(x)
    n = length(y)
    T = eltype(y)
    m = n - 1
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        z = Vector{T}(undef, m)
        s = Vector{T}(undef, m + 1)
        _tounit_cached!(x, z, s, n, T)
        Tout = promote_type(T, eltype(Δ))
        g = Vector{Tout}(undef, m)
        _tounit_backward!(g, Δ, z, s)
        return (NoTangent(), g)
    end
end
function ChainRulesCore.rrule(::typeof(tounit), x::AbstractMatrix)
    y = tounit(x)
    m, r = size(x)
    n = r + 1
    T = eltype(y)
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        Tout = promote_type(T, eltype(Δ))
        grad = similar(x, Tout)
        z = Vector{T}(undef, r)
        s = Vector{T}(undef, n)
        x_cols = axes(x, 2)
        Δ_cols = axes(Δ, 2)
        for row in axes(x, 1)
            stick = one(T)
            s[1] = stick
            for (i, col) in enumerate(x_cols)
                zi = logistic(x[row, col] - log(convert(T, n - i)))
                z[i] = convert(T, zi)
                stick *= one(T) - zi
                s[i + 1] = convert(T, stick)
            end
            λ_s_next = convert(Tout, Δ[row, Δ_cols[n]])
            for i in r:-1:1
                zi = convert(Tout, z[i])
                Δi = convert(Tout, Δ[row, Δ_cols[i]])
                λ_s_i = Δi * zi + λ_s_next * (one(Tout) - zi)
                λ_z_i = convert(Tout, s[i]) * (Δi - λ_s_next)
                q = zi * (one(Tout) - zi)
                grad[row, x_cols[i]] = q * λ_z_i
                λ_s_next = λ_s_i
            end
        end
        return (NoTangent(), grad)
    end
end
