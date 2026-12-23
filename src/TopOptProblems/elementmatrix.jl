"""
    struct ElementMatrix{T, TM <: AbstractMatrix{T}} <: AbstractMatrix{T}
        matrix::TM
        mask
        meandiag::T
    end

An element stiffness matrix. `matrix` is the unconstrained element stiffness matrix. `mask` is an indexable collection of booleans (`SVector` for static storage or `BitVector` for dynamic storage) where `mask[i]` is `true` iff the local degree of freedom `i` is not constrained by a Dirichlet boundary condition. `meandiag` is the sum of the diagonal of the unconstrained element stiffness matrix.
"""
struct ElementMatrix{T,Tm1<:AbstractMatrix{T},Tm2} <: AbstractMatrix{T}
    matrix::Tm1
    mask::Tm2
    meandiag::T
end
ElementMatrix(matrix, mask) = ElementMatrix(matrix, mask, sumdiag(matrix))
_stored_meandiag(m::ElementMatrix) = m.meandiag
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::ElementMatrix)
    return println(io, "TopOpt element matrix")
end

"""
    rawmatrix(m::ElementMatrix)

Returns the unconstrained element stiffness matrix `m.matrix`.
"""
rawmatrix(m::ElementMatrix) = m.matrix
rawmatrix(m::Symmetric{T,<:ElementMatrix{T}}) where {T} = Symmetric(m.data.matrix)

"""
    bcmatrix(m::ElementMatrix{T, TM}) where {dim, T, TM <: StaticMatrix{dim, dim, T}}

Returns the constrained element stiffness matrix where the elements in the rows and columns corresponding to any local degree of freedom with a Dirichlet boundary condition are replaced by 0.
"""
@generated function bcmatrix(
    m::ElementMatrix{T,TM}
) where {dim,T,TM<:StaticMatrix{dim,dim,T}}
    expr = Expr(:tuple)
    for j in 1:dim, i in 1:dim
        push!(expr.args, :(ifelse(m.mask[$i] && m.mask[$j], m.matrix[$i, $j], zero(T))))
    end
    return :($(Expr(:meta, :inline)); $TM($expr))
end
@generated function bcmatrix(
    m::Symmetric{T,<:ElementMatrix{T,TM}}
) where {dim,T,TM<:StaticMatrix{dim,dim,T}}
    expr = Expr(:tuple)
    for j in 1:dim, i in 1:dim
        push!(
            expr.args,
            :(ifelse(m.data.mask[$i] && m.data.mask[$j], m.data.matrix[$i, $j], zero(T))),
        )
    end
    return :($(Expr(:meta, :inline)); Symmetric($TM($expr)))
end
function bcmatrix(m::ElementMatrix{T,TM}) where {T,TM<:AbstractMatrix{T}}
    out = similar(m.matrix)
    for j in axes(out, 2), i in axes(out, 1)
        out[i, j] = (m.mask[i] && m.mask[j]) ? m.matrix[i, j] : zero(T)
    end
    return out
end
function bcmatrix(m::Symmetric{T,<:ElementMatrix{T}}) where {T}
    return Symmetric(bcmatrix(m.data))
end

Base.size(m::ElementMatrix) = size(m.matrix)
Base.getindex(m::ElementMatrix, i::Integer...) = m.matrix[i...]
Base.getindex(m::ElementMatrix, i::CartesianIndex) = m.matrix[i]

function _element_mask_matrix(N::Int, n_cells::Int, bc_dofs, dof_cells)
    masks = trues(N, n_cells)
    for dof in bc_dofs
        for (cellid, localdof) in dof_cells[dof]
            1 <= cellid <= n_cells || throw(BoundsError(masks, (localdof, cellid)))
            1 <= localdof <= N || throw(BoundsError(masks, (localdof, cellid)))
            masks[localdof, cellid] = false
        end
    end
    return masks
end

"""
    convert(::Type{Vector{<:ElementMatrix}}, Kes::Vector{<:AbstractMatrix})

Converts the element stiffness matrices `Kes` from an abstract vector of matrices to a vector of instances of the type `ElementMatrix`.
"""
function Base.convert(
    ::Type{Vector{<:ElementMatrix}}, Kes::Vector{TM}; bc_dofs, dof_cells
) where {N,T,TM<:StaticMatrix{N,N,T}}
    masks = _element_mask_matrix(N, length(Kes), bc_dofs, dof_cells)
    element_Kes = Vector{ElementMatrix{T,TM,SVector{N,Bool}}}(undef, length(Kes))
    for e in eachindex(Kes)
        mask = SVector{N,Bool}(ntuple(j -> masks[j, e], Val(N)))
        element_Kes[e] = ElementMatrix(Kes[e], mask)
    end
    return element_Kes
end
function Base.convert(
    ::Type{Vector{<:ElementMatrix}}, Kes::Vector{Symmetric{T,TM}}; bc_dofs, dof_cells
) where {N,T,TM<:StaticMatrix{N,N,T}}
    masks = _element_mask_matrix(N, length(Kes), bc_dofs, dof_cells)
    EM = ElementMatrix{T,TM,SVector{N,Bool}}
    element_Kes = Vector{Symmetric{T,EM}}(undef, length(Kes))
    for e in eachindex(Kes)
        mask = SVector{N,Bool}(ntuple(j -> masks[j, e], Val(N)))
        element_Kes[e] = Symmetric(ElementMatrix(Kes[e].data, mask))
    end
    return element_Kes
end
function Base.convert(
    ::Type{Vector{<:ElementMatrix}}, Kes::Vector{Matrix{T}}; bc_dofs, dof_cells
) where {T}
    isempty(Kes) && return ElementMatrix{T,Matrix{T},BitVector}[]
    N = size(first(Kes), 1)
    size(first(Kes), 2) == N || throw(
        DimensionMismatch(
            "Element stiffness matrices must be square; got $(size(first(Kes)))."
        ),
    )
    masks = _element_mask_matrix(N, length(Kes), bc_dofs, dof_cells)
    element_Kes = Vector{ElementMatrix{T,Matrix{T},BitVector}}(undef, length(Kes))
    for e in eachindex(Kes)
        element_Kes[e] = ElementMatrix(Kes[e], masks[:, e])
    end
    return element_Kes
end
function Base.convert(
    ::Type{Vector{<:ElementMatrix}}, Kes::Vector{Symmetric{T,Matrix{T}}}; bc_dofs, dof_cells
) where {T}
    isempty(Kes) && return Symmetric{ElementMatrix{T,Matrix{T},BitVector}}[]
    N = size(first(Kes), 1)
    masks = _element_mask_matrix(N, length(Kes), bc_dofs, dof_cells)
    EM = ElementMatrix{T,Matrix{T},BitVector}
    element_Kes = Vector{Symmetric{T,EM}}(undef, length(Kes))
    for e in eachindex(Kes)
        element_Kes[e] = Symmetric(ElementMatrix(Kes[e].data, masks[:, e]))
    end
    return element_Kes
end
