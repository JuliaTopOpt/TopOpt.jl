"""
    RaggedArray(vv::Vector{Vector{T}})

Store a vector of variable-length vectors in a single flat `values` array with
an `offsets` array marking where each row begins. Used to pack the per-cell
DOF and cell connectivity tables of the FEA metadata.
"""
struct RaggedArray{TO,TV}
    offsets::TO
    values::TV
end

function RaggedArray(vv::Vector{Vector{T}}) where {T}
    nrows = length(vv)
    offsets = Vector{Int}(undef, nrows + 1)
    offsets[1] = 1
    for i in 1:nrows
        offsets[i + 1] = offsets[i] + length(vv[i])
    end
    values = Vector{T}(undef, offsets[end] - 1)
    for i in 1:nrows
        src = vv[i]
        base = offsets[i] - 1
        for (k, v) in enumerate(src)
            values[base + k] = v
        end
    end
    return RaggedArray(offsets, values)
end

function Base.getindex(ra::RaggedArray, i)
    1 <= i < length(ra.offsets) || throw(BoundsError(ra, i))
    r = ra.offsets[i]:(ra.offsets[i + 1] - 1)
    1 <= r.start && r.stop <= length(ra.values) || throw(BoundsError(ra, (i, r)))
    return @view ra.values[r]
end
function Base.getindex(ra::RaggedArray, i, j)
    1 <= j < length(ra.offsets) || throw(BoundsError(ra, j))
    r = ra.offsets[j]:(ra.offsets[j + 1] - 1)
    1 <= i <= length(r) || throw(BoundsError(ra, (i, j)))
    return ra.values[r[i]]
end
function Base.setindex!(ra::RaggedArray, v, i, j)
    1 <= j < length(ra.offsets) || throw(BoundsError(ra, j))
    r = ra.offsets[j]:(ra.offsets[j + 1] - 1)
    1 <= i <= length(r) || throw(BoundsError(ra, (i, j)))
    return ra.values[r[i]] = v
end

"""
    compliance(Ke, u, dofs)

Compute the local compliance `uᵀ Ke u` over the degrees of freedom `dofs`.
"""
function compliance(Ke, u, dofs)
    size(Ke, 1) == length(dofs) && size(Ke, 2) == length(dofs) || throw(
        DimensionMismatch(
            "compliance: Ke has size $(size(Ke)), expected ($(length(dofs)), $(length(dofs))) to match dofs.",
        ),
    )
    comp = zero(eltype(u))
    row_axes = axes(Ke, 1)
    col_axes = axes(Ke, 2)
    dof_axes = axes(dofs, 1)
    for (i, di) in zip(row_axes, dof_axes)
        ui = u[dofs[di]]
        for (j, dj) in zip(col_axes, dof_axes)
            comp += ui * Ke[i, j] * u[dofs[dj]]
        end
    end
    return comp
end

"""
    meandiag(K::AbstractMatrix)

Compute the mean of the absolute diagonal entries of `K`.
"""
function meandiag(K::AbstractMatrix)
    stored = _stored_meandiag(K)
    stored === nothing || return convert(eltype(K), abs(stored)) / size(K, 1)
    z = zero(eltype(K))
    for i in axes(K, 1)
        z += abs(K[i, i])
    end
    return z / size(K, 1)
end

_stored_meandiag(K::Symmetric) = _stored_meandiag(parent(K))
function _stored_meandiag(K::AbstractMatrix)
    if hasfield(typeof(K), :meandiag)
        return getfield(K, :meandiag)
    end
    return nothing
end

"""
    density(var, xmin)

Map a design variable `var` ∈ [0, 1] to a physical density in `[xmin, 1]`:
`ρ = var * (1 - xmin) + xmin`. This is the interpolation step that gives void
(`xmin`) a small but nonzero stiffness to keep the system non-singular.
"""
density(var, xmin) = var * (1 - xmin) + xmin

_debug_enabled() = getfield(parentmodule(@__MODULE__), :DEBUG)[]

"""
    @debug expr

Evaluate `expr` only when the package-level `DEBUG` flag is enabled.
"""
macro debug(expr)
    return quote
        if _debug_enabled()
            $(esc(expr))
        end
    end
end

@generated function _getproperty(c::T, ::Val{fallback}, ::Val{f}) where {T,fallback,f}
    f ∈ fieldnames(T) && return :(getfield(c, $(QuoteNode(f))))
    return :(getproperty(getfield(c, $(QuoteNode(fallback))), $(QuoteNode(f))))
end
@generated function _setproperty!(c::T, ::Val{fallback}, ::Val{f}, val) where {T,fallback,f}
    f ∈ fieldnames(T) && return :(setfield!(c, $(QuoteNode(f)), val))
    return :(setproperty!(getfield(c, $(QuoteNode(fallback))), $(QuoteNode(f)), val))
end
"""
    @forward_property T field

Forward any `getproperty`/`setproperty!` access on `T` to its `field`, so
`T` transparently exposes that field's properties.
"""
macro forward_property(T, field)
    quote
        function Base.getproperty(c::$(esc(T)), f::Symbol)
            return _getproperty(c, Val($(QuoteNode(field))), Val(f))
        end
        function Base.setproperty!(c::$(esc(T)), f::Symbol, val)
            return _setproperty!(c, Val($(QuoteNode(field))), Val(f), val)
        end
    end
end

for TM in (:(StaticMatrix{m,m,T}), :(Symmetric{T,<:StaticMatrix{m,m,T}}))
    @eval begin
        @generated function sumdiag(K::$TM) where {m,T}
            return reduce((ex1, ex2) -> :($ex1 + $ex2), [:(K[$j, $j]) for j in 1:m])
        end
    end
end
function sumdiag(K::AbstractMatrix)
    stored = _stored_meandiag(K)
    stored === nothing || return convert(eltype(K), stored)
    s = zero(eltype(K))
    for i in axes(K, 1)
        s += K[i, i]
    end
    return s
end
@doc """
sumdiag(K::AbstractMatrix)

Computes the sum of the diagonal of the matrix `K` (static or dynamic).
""" sumdiag
