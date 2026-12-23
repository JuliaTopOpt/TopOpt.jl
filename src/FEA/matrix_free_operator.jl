abstract type AbstractMatrixOperator{Tconv} end

"""
    MatrixOperator

Linear operator wrapping an assembled matrix for use with IterativeSolvers' `cg!`.
"""
struct MatrixOperator{Tconv,TK,Tf} <: AbstractMatrixOperator{Tconv}
    K::TK
    f::Tf
    conv::Tconv
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::MatrixOperator)
    return println(io, "TopOpt matrix linear operator")
end
function LinearAlgebra.mul!(c::AbstractVector, op::MatrixOperator, b::AbstractVector)
    return mul!(c, op.K, b)
end
function LinearAlgebra.mul!(
    c::AbstractVector, op::MatrixOperator, b::AbstractVector, α::Number, β::Number
)
    return mul!(c, op.K, b, α, β)
end
Base.size(op::MatrixOperator) = (size(op.K, 1), size(op, 2))
Base.size(op::MatrixOperator, i) = size(op.K, i)
Base.eltype(op::MatrixOperator) = eltype(op.K)
function LinearAlgebra.:*(op::MatrixOperator, b::AbstractVector)
    T = promote_type(eltype(op), eltype(b))
    return mul!(similar(b, T), op, b)
end

"""
    MatrixFreeOperator

Linear operator that applies the global stiffness matrix without assembling
it, by looping over element matrices. Used by `CGMatrixFreeSolver`.

The operator caches the per-element penalized constrained matrices (`Abar`)
and element density factors (`px`) from a `MatrixFreeElementCache`, so a
matrix-vector product performs only element gathers, dense matrix-vector
products, and scatters after the cache has been built.
"""
struct MatrixFreeOperator{
    Tconv,
    T,
    dim,
    Tf<:AbstractVector{T},
    Te<:ElementFEAInfo{dim,T},
    Tv<:AbstractVector{T},
    Tx,
    Tf1,
    Tf2,
    Tp,
} <: AbstractMatrixOperator{Tconv}
    f::Tf
    elementinfo::Te
    meandiag::T
    vars::Tv
    xes::Tx
    fixed_dofs::Tf1
    free_dofs::Tf2
    xmin::T
    penalty::Tp
    conv::Tconv
    function MatrixFreeOperator{Tconv,T,dim,Tf,Te,Tv,Tx,Tf1,Tf2,Tp}(
        f::Tf,
        elementinfo::Te,
        meandiag::T,
        vars::Tv,
        xes::Tx,
        fixed_dofs::Tf1,
        free_dofs::Tf2,
        xmin::T,
        penalty::Tp,
        conv::Tconv,
    ) where {Tconv,T,dim,Tf,Te,Tv,Tx,Tf1,Tf2,Tp}
        return new{Tconv,T,dim,Tf,Te,Tv,Tx,Tf1,Tf2,Tp}(
            f, elementinfo, meandiag, vars, xes, fixed_dofs, free_dofs, xmin, penalty, conv
        )
    end
end
function _ensure_operator_cache!(
    cache::MatrixFreeElementCache,
    elementinfo::ElementFEAInfo{dim,T},
    vars,
    penalty,
    xmin,
    fixed_dofs,
) where {dim,T}
    penalty_t = _convert_penalty(T, penalty)
    if !_matrix_free_cache_matches(cache, elementinfo, vars, penalty_t, T(xmin))
        _update_matrix_free_cache!(cache, elementinfo, vars, penalty_t, xmin, fixed_dofs)
    end
    return cache
end
function _make_matrix_free_operator(
    f,
    elementinfo::ElementFEAInfo{dim,T},
    meandiag,
    vars,
    xes,
    fixed_dofs,
    free_dofs,
    xmin,
    penalty,
    conv,
) where {dim,T}
    penalty isa AbstractPenalty || throw(
        ArgumentError(
            "MatrixFreeOperator: penalty must be an AbstractPenalty, got $(typeof(penalty)).",
        ),
    )
    penalty_t = _convert_penalty(T, penalty)
    cache = if xes isa MatrixFreeElementCache
        _ensure_operator_cache!(xes, elementinfo, vars, penalty_t, xmin, fixed_dofs)
    else
        _build_matrix_free_cache(elementinfo, vars, penalty_t, xmin, fixed_dofs)
    end
    return MatrixFreeOperator{
        typeof(conv),
        T,
        dim,
        typeof(f),
        typeof(elementinfo),
        typeof(vars),
        typeof(cache),
        typeof(fixed_dofs),
        typeof(free_dofs),
        typeof(penalty_t),
    }(
        f,
        elementinfo,
        convert(T, meandiag),
        vars,
        cache,
        fixed_dofs,
        free_dofs,
        convert(T, xmin),
        penalty_t,
        conv,
    )
end
function MatrixFreeOperator(
    f, elementinfo, meandiag, vars, xes, fixed_dofs, free_dofs, xmin, penalty, conv
)
    return _make_matrix_free_operator(
        f, elementinfo, meandiag, vars, xes, fixed_dofs, free_dofs, xmin, penalty, conv
    )
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::MatrixFreeOperator)
    return println(io, "TopOpt matrix-free linear operator")
end
Base.size(op::MatrixFreeOperator) = (size(op, 1), size(op, 2))
Base.size(op::MatrixFreeOperator, i) = 1 <= i <= 2 ? length(op.elementinfo.fixedload) : 1
Base.eltype(op::MatrixFreeOperator{<:Any,T}) where {T} = T

import LinearAlgebra: *, mul!

function *(A::MatrixFreeOperator, x::AbstractVector)
    T = promote_type(eltype(A), eltype(x))
    y = similar(x, T)
    mul!(y, A, x)
    return y
end

function _check_operator_dimensions(A::MatrixFreeOperator, y, x)
    Base.require_one_based_indexing(y, x)
    n = size(A, 1)
    length(y) == n || throw(
        DimensionMismatch(
            "mul!: output has length $(length(y)); expected $n (number of DOFs)."
        ),
    )
    length(x) == n || throw(
        DimensionMismatch(
            "mul!: input has length $(length(x)); expected $n (number of DOFs)."
        ),
    )
    return nothing
end

function _matrix_free_mul!(
    y::AbstractVector, A::MatrixFreeOperator, x::AbstractVector, α::Number, β::Number
)
    _check_operator_dimensions(A, y, x)
    T = eltype(A)
    cache = A.xes
    if !_matrix_free_cache_matches(cache, A.elementinfo, A.vars, A.penalty, A.xmin)
        _update_matrix_free_cache!(
            cache, A.elementinfo, A.vars, A.penalty, A.xmin, A.fixed_dofs
        )
    end
    Tcalc = promote_type(T, eltype(x), eltype(y))
    if Tcalc === T
        xe = cache.workx
        ye = cache.worky
    else
        m = size(A.elementinfo.metadata.cell_dofs, 1)
        xe = Vector{Tcalc}(undef, m)
        ye = Vector{Tcalc}(undef, m)
    end
    if iszero(α)
        if iszero(β)
            fill!(y, zero(eltype(y)))
        elseif !isone(β)
            for i in eachindex(y)
                y[i] *= β
            end
        end
        return y
    end
    if iszero(β)
        fill!(y, zero(eltype(y)))
    elseif !isone(β)
        for i in eachindex(y)
            y[i] *= β
        end
    end
    Abar = cache.abar
    cell_dofs = A.elementinfo.metadata.cell_dofs
    m = size(cell_dofs, 1)
    for e in axes(cell_dofs, 2)
        A_e = Abar[e]
        for j in 1:m
            xe[j] = x[cell_dofs[j, e]]
        end
        for i in 1:m
            s = zero(Tcalc)
            for j in 1:m
                s += A_e[i, j] * xe[j]
            end
            ye[i] = s
        end
        for i in 1:m
            dof = cell_dofs[i, e]
            y[dof] += α * ye[i]
        end
    end
    R_bc = A.elementinfo.convectionmatrix_bc
    if nnz(R_bc) > 0
        size(R_bc) == (length(y), length(x)) || throw(
            DimensionMismatch(
                "MatrixFreeOperator: convection matrix has size $(size(R_bc)); expected ($(length(y)), $(length(x))).",
            ),
        )
        rows = rowvals(R_bc)
        vals = nonzeros(R_bc)
        for col in axes(R_bc, 2)
            xcol = x[col]
            iszero(xcol) && continue
            for ptr in nzrange(R_bc, col)
                y[rows[ptr]] += α * vals[ptr] * xcol
            end
        end
    end
    meandiag = cache.meandiag
    for i in eachindex(A.fixed_dofs)
        dof = A.fixed_dofs[i]
        y[dof] += α * meandiag * x[dof]
    end
    return y
end

function mul!(y::AbstractVector, A::MatrixFreeOperator, x::AbstractVector)
    T = promote_type(eltype(A), eltype(x), eltype(y))
    return _matrix_free_mul!(y, A, x, one(T), zero(T))
end
function mul!(
    y::AbstractVector, A::MatrixFreeOperator, x::AbstractVector, α::Number, β::Number
)
    return _matrix_free_mul!(y, A, x, α, β)
end
