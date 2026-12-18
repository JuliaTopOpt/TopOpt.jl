"""
    FixedElementProjectorFun

Callable struct that maps free design variables to a full density vector.
Implements the projection with ChainRulesCore.rrule for automatic differentiation.

# Fields
- `nel::Int`: Total number of elements
- `black::BitVector`: Fixed solid elements (density = 1)
- `white::BitVector`: Fixed void elements (density = 0)
- `free::BitVector`: Free design elements
"""
struct FixedElementProjectorFun
    nel::Int
    black::BitVector
    white::BitVector
    free::BitVector

    function FixedElementProjectorFun(
        nel::Int, black::AbstractVector{Bool}, white::AbstractVector{Bool}
    )
        length(black) == nel || throw(ArgumentError("black must have length $nel"))
        length(white) == nel || throw(ArgumentError("white must have length $nel"))
        any(black .& white) &&
            throw(ArgumentError("an element cannot be both black and white"))
        # Copy mutable inputs so later external mutation cannot invalidate the
        # cached free mask or projection.
        b = BitVector(black)
        w = BitVector(white)
        free = .!b .& .!w
        return new(nel, b, w, free)
    end
end

"""
    (p::FixedElementProjectorFun)(x_free::AbstractVector{T}) -> Vector{T}

Project free design variables to full density vector by direct copying.

- Fixed black elements → density = 1.0
- Fixed white elements → density = 0.0  
- Free elements → copy x_free values directly

# Arguments
- `x_free::AbstractVector{T}`: Free design variables (typically in [0, 1])

# Returns
- `ρ::Vector{T}`: Full density vector of length p.nel
"""
function _project_fixed(p::FixedElementProjectorFun, x_free::AbstractVector{T}) where {T}
    nfree = count(p.free)
    length(x_free) == nfree || throw(
        ArgumentError(
            "x_free length ($(length(x_free))) must match number of free elements ($nfree)",
        ),
    )

    ρ = Vector{T}(undef, p.nel)
    ρ[p.black] .= T(1.0)
    ρ[p.white] .= T(0.0)
    for (idx, val) in zip(findall(p.free), x_free)
        ρ[idx] = val
    end
    return ρ
end
function (p::FixedElementProjectorFun)(x_free::PseudoDensities{I,P,F}) where {I,P,F}
    return PseudoDensities{I,P,F}(_project_fixed(p, x_free.x))
end
function (p::FixedElementProjectorFun)(x_free::AbstractVector{T}) where {T}
    return _project_fixed(p, x_free)
end

"""
    ChainRulesCore.rrule(p::FixedElementProjectorFun, x_free)

Reverse-mode AD rule for `FixedElementProjectorFun`.

The pullback propagates gradients only through free elements, with zero
gradient through fixed (black/white) elements.
"""
function _copy_vector_like(template::AbstractVector, values)
    out = similar(template, eltype(values))
    if length(out) != length(values)
        throw(
            DimensionMismatch(
                "Cannot copy $(length(values)) values into vector of length $(length(out))."
            ),
        )
    end
    for (i, v) in zip(eachindex(out), values)
        out[i] = v
    end
    return out
end

function ChainRulesCore.rrule(
    p::FixedElementProjectorFun, x_free::AbstractVector{T}
) where {T}
    y = p(x_free)

    function projector_pullback(Δy)
        Δy = ChainRulesCore.unthunk(Δy)
        Δy isa ChainRulesCore.AbstractZero &&
            return (ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent())
        vals = Δy isa PseudoDensities ? Δy.x : Δy
        # Only free elements contribute to gradient
        ∂x_free = vals[p.free]
        if x_free isa PseudoDensities
            ∂raw = _copy_vector_like(x_free.x, ∂x_free)
            return (ChainRulesCore.NoTangent(), Tangent{typeof(x_free)}(; x=∂raw))
        end
        ∂x_free = _copy_vector_like(x_free, ∂x_free)
        return (ChainRulesCore.NoTangent(), ∂x_free)
    end

    return y, projector_pullback
end

"""
    get_free_variables(p::FixedElementProjectorFun) -> BitVector

Return a copy of the BitVector indicating which elements are free design
variables.
"""
get_free_variables(p::FixedElementProjectorFun) = copy(p.free)

"""
    get_free_variable_count(p::FixedElementProjectorFun) -> Int

Return the number of free design variables.
"""
get_free_variable_count(p::FixedElementProjectorFun) = count(p.free)

"""
    get_fixed_element_projector(problem, black_cells, white_cells) -> FixedElementProjectorFun

Create a projector that maps free design variables to a full density vector.

# Arguments
- `problem`: A TopOpt problem (e.g., `PointLoadCantilever`, `HalfMBB`, etc.)
- `black_cells`: Indices of elements fixed to solid (density = 1)
- `white_cells`: Indices of elements fixed to void (density = 0)

# Returns
- `FixedElementProjectorFun`: A callable struct that maps `x_free -> ρ_full`

# Example
```julia
problem = PointLoadCantilever((60, 20), (1.0, 1.0), 1.0, 0.3, 1.0)
nel = prod(problem.nels)

# Fix first row solid and last row void
black = 1:problem.nels[1]  # First row
white = (nel - problem.nels[1] + 1):nel  # Last row

# Create projector
projector = get_fixed_element_projector(problem, black, white)

# Use in optimization
x_free = fill(0.5, count(projector.free))  # Initialize free variables
ρ = projector(x_free)  # Full density vector
```
"""
function get_fixed_element_projector(
    problem, black_cells::AbstractVector{<:Integer}, white_cells::AbstractVector{<:Integer}
)
    nel = getncells(problem.ch.dh.grid)  # Number of elements
    black = falses(nel)
    white = falses(nel)
    black[black_cells] .= true
    white[white_cells] .= true
    return FixedElementProjectorFun(nel, black, white)
end

"""
    get_fixed_element_projector(nel::Int, black_cells, white_cells) -> FixedElementProjectorFun

Create a projector given the total number of elements.

# Arguments
- `nel::Int`: Total number of elements
- `black_cells`: Indices of elements fixed to solid (density = 1)
- `white_cells`: Indices of elements fixed to void (density = 0)

# Returns
- `FixedElementProjectorFun`: A callable struct that maps `x_free -> ρ_full`
"""
function get_fixed_element_projector(
    nel::Int, black_cells::AbstractVector{<:Integer}, white_cells::AbstractVector{<:Integer}
)
    black = falses(nel)
    white = falses(nel)
    black[black_cells] .= true
    white[white_cells] .= true
    return FixedElementProjectorFun(nel, black, white)
end

export FixedElementProjectorFun,
    get_fixed_element_projector, get_free_variables, get_free_variable_count
