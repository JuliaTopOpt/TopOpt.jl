# PDE (Helmholtz-type) filter of Lazarov & Sigmund (2011), "Filters in
# topology optimization based on Helmholtz-type differential equations",
# Int. J. Numer. Meth. Engng 86:765–781: the filtered field solves
#     −r² ∇²ρ̃ + ρ̃ = ρ   in Ω,     ∂ρ̃/∂n = 0   on ∂Ω,
# with r = R/(2√3) for a cone-filter radius R (Andreassen et al. 2011, eq. 17).
# In weak form with nodal shape functions N:
#     K_F ρ̃_n = T ρ,   K_F = ∫ (r² ∇N·∇Nᵀ + N Nᵀ) dΩ,   T[n, e] = ∫_{Ω_e} N_n dΩ,
# and the element value is the element average ρ̃_e = (Tᵀ ρ̃_n)_e / v_e, so the
# filter is the linear map P = V⁻¹ Tᵀ K_F⁻¹ T (V = diag of element volumes).

"""
    HelmholtzFilterOperator

The linear operator `P = V⁻¹ Tᵀ K_F⁻¹ T` of the PDE filter
([`HelmholtzKernel`](@ref)). It behaves as an `nel × nel` matrix for
multiplication (`P * x`, `P' * y`, `mul!`) but is never formed: each product
costs one solve with the cached factorization of `K_F`. Indexing computes a
column and is meant for inspection only.
"""
struct HelmholtzFilterOperator{T,TF} <: AbstractMatrix{T}
    Tmat::SparseMatrixCSC{T,Int}
    factor::TF
    invvol::Vector{T}
    r::T
end
Base.size(P::HelmholtzFilterOperator) = (size(P.Tmat, 2), size(P.Tmat, 2))
function Base.show(io::IO, ::MIME"text/plain", P::HelmholtzFilterOperator)
    n = size(P, 1)
    return print(io, "$n×$n Helmholtz (PDE) filter operator, r = $(P.r)")
end
Base.show(io::IO, P::HelmholtzFilterOperator) = show(io, MIME"text/plain"(), P)
function Base.getindex(P::HelmholtzFilterOperator{T}, i::Int, j::Int) where {T}
    e = zeros(T, size(P, 2))
    e[j] = one(T)
    return (P * e)[i]
end

function LinearAlgebra.mul!(
    y::AbstractVecOrMat, P::HelmholtzFilterOperator, x::AbstractVecOrMat
)
    y .= P.invvol .* (P.Tmat' * (P.factor \ (P.Tmat * x)))
    return y
end
function LinearAlgebra.mul!(
    y::AbstractVecOrMat, A::Adjoint{<:Any,<:HelmholtzFilterOperator}, x::AbstractVecOrMat
)
    P = parent(A)
    y .= P.Tmat' * (P.factor \ (P.Tmat * (P.invvol .* x)))
    return y
end
for TX in (AbstractVector, AbstractMatrix)
    @eval function Base.:*(P::HelmholtzFilterOperator, x::$TX)
        y = similar(x, promote_type(eltype(P), eltype(x)), size(P, 1), size(x)[2:end]...)
        return mul!(y, P, x)
    end
    @eval function Base.:*(A::Adjoint{<:Any,<:HelmholtzFilterOperator}, x::$TX)
        P = parent(A)
        y = similar(x, promote_type(eltype(P), eltype(x)), size(P, 2), size(x)[2:end]...)
        return mul!(y, A, x)
    end
end

"""
    HelmholtzFilterOperator(problem, rmin)

Assemble the PDE filter of [LazarovSigmund2011](@cite) on the mesh of
`problem` with Lagrange shape functions of the mesh's geometric order and
length parameter `r = rmin/(2√3)` ([Andreassen2011](@cite), eq. 17).
"""
function HelmholtzFilterOperator(problem, rmin::Real)
    grid = problem.ch.dh.grid
    celltype = eltype(grid.cells)
    refshape = Ferrite.getrefshape(celltype)
    geo_ip = Ferrite.geometric_interpolation(celltype)
    ip = Lagrange{refshape,Ferrite.getorder(geo_ip)}()
    dh = DofHandler(grid)
    add!(dh, :ρ, ip)
    close!(dh)
    Tf = promote_type(typeof(float(rmin)), eltype(first(grid.nodes).x))
    R = convert(Tf, rmin)
    R > 0 || throw(ArgumentError("Filter radius rmin must be positive, got $rmin."))
    r = R / (2 * sqrt(Tf(3)))
    cv = CellValues(QuadratureRule{refshape}(2), ip, geo_ip)
    nb = getnbasefunctions(cv)
    Ke = zeros(Tf, nb, nb)
    te = zeros(Tf, nb)
    nel = getncells(grid)
    KI, KJ, KV = Int[], Int[], Tf[]
    TI, TJ, TV = Int[], Int[], Tf[]
    for cell in CellIterator(dh)
        e = cellid(cell)
        reinit!(cv, cell)
        fill!(Ke, 0)
        fill!(te, 0)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            for i in 1:nb
                Ni = shape_value(cv, q, i)
                ∇Ni = shape_gradient(cv, q, i)
                te[i] += Ni * dΩ
                for j in 1:nb
                    Ke[i, j] +=
                        (
                            r^2 * (∇Ni ⋅ shape_gradient(cv, q, j)) +
                            Ni * shape_value(cv, q, j)
                        ) * dΩ
                end
            end
        end
        dofs = celldofs(cell)
        for i in 1:nb
            push!(TI, dofs[i])
            push!(TJ, e)
            push!(TV, te[i])
            for j in 1:nb
                push!(KI, dofs[i])
                push!(KJ, dofs[j])
                push!(KV, Ke[i, j])
            end
        end
    end
    ndofs_ = ndofs(dh)
    K = sparse(KI, KJ, KV, ndofs_, ndofs_)
    K = (K + K') / 2
    Tm = sparse(TI, TJ, TV, ndofs_, nel)
    vol = vec(sum(Tm; dims=1))
    factor = try
        cholesky(Symmetric(K))
    catch
        lu(K)
    end
    return HelmholtzFilterOperator{Tf,typeof(factor)}(Tm, factor, inv.(vol), r)
end
