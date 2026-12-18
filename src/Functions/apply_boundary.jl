"""
    apply_boundary_with_zerodiag!(Kσ, ch)

Apply boundary condition to a matrix. Zero-out the corresponding [i,:] and [:,j] with
i, j ∈ ch.prescribed_dofs.

This function is typically used with the stress stiffness matrix `Kσ`. More info about this can be found at: 
https://github.com/JuliaTopOpt/TopOpt.jl/wiki/Applying-boundary-conditions-to-the-stress-stiffness-matrix
"""
function _base_matrix(K::Symmetric)
    return K.data
end
_base_matrix(K) = K

function _zero_sparse_diagonal_entry!(K::SparseMatrixCSC, d::Integer)
    col_start = K.colptr[d]
    col_stop = K.colptr[d + 1] - 1
    lo = col_start
    hi = col_stop
    while lo <= hi
        mid = (lo + hi) >>> 1
        r = K.rowval[mid]
        if r == d
            K.nzval[mid] = zero(eltype(K))
            return true
        elseif r < d
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return false
end

function _zero_diagonal!(K, ch)
    base = _base_matrix(K)
    T = eltype(base)
    if base isa SparseMatrixCSC
        for d in ch.prescribed_dofs
            _zero_sparse_diagonal_entry!(base, d)
        end
    else
        for d in ch.prescribed_dofs
            base[d, d] = zero(T)
        end
    end
    return K
end

function apply_boundary_with_zerodiag!(Kσ, ch)
    Ferrite.apply!(Kσ, ch)
    return _zero_diagonal!(Kσ, ch)
end

function ChainRulesCore.rrule(::typeof(apply_boundary_with_zerodiag!), Kσ, ch)
    project_to = ChainRulesCore.ProjectTo(Kσ)
    function pullback_fn(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent(), NoTangent()
        ΔK = copy(project_to(Δ))
        apply_boundary_with_zerodiag!(ΔK, ch)
        return NoTangent(), ΔK, NoTangent()
    end
    return apply_boundary_with_zerodiag!(Kσ, ch), pullback_fn
end

#=
Derivations for `rrule` of `apply_boundary_with_zerodiag!`

g(F(K)), F: K1 -> K2

dg/dK1_ij = dg/dK2_i'j' * dK2_i'j'/dK1_ij
          = Delta[i',j'] * dK2_i'j'/dK1_ij

dK2_i'j'/dK1_ij = 0, if i' or j' in ch.prescribed_dofs
                = 1, otherwise

dg/dK1_ij = 0, if i or j in ch.prescribed_dofs
          = Delta[i,j], otherwise
=#

########################################

"""
    apply_boundary_with_meandiag!(K, ch)

Apply boundary condition to a matrix. Zero-out the corresponding [i,:] and [:,j] with
i, j ∈ ch.prescribed_dofs, then fill in K[i,i] for i ∈ ch.prescribed_dofs with the
mean diagonal of the original matrix.
"""
function apply_boundary_with_meandiag!(
    K::Union{SparseMatrixCSC,Symmetric}, ch::ConstraintHandler
)
    # Ferrite.apply!(K, ch) is equivalent to the four-argument form with an
    # empty vector and `applyzero=true`, without allocating the empty vector.
    Ferrite.apply!(K, ch)
    return K
end

#=
Derivations for `rrule` of `apply_boundary_with_meandiag!`
g(F(K)), F: K1 -> K2

dg/dK1_ij = sum_i'j' dg/dK2_i'j' * dK2_i'j'/dK1_ij
          = sum_i'j' Delta[i',j'] * dK2_i'j'/dK1_ij

If i' != j' and (i' or j' in ch.prescribed_dofs)
    dK2_i'j'/dK1_ij = 0
If i' != j' and !(i' or j' in ch.prescribed_dofs)
    If i' == i and j' == j
        dK2_i'j'/dK1_ij = 1
    If i' != i or j' != j
        dK2_i'j'/dK1_ij = 0
If i' == j' and !(i' or j' in ch.prescribed_dofs)
    If i' == i and j' == j (# and i == j)
        # includes the case i == j and !(i in ch.prescribed_dofs)
        dK2_i'j'/dK1_ij = 1
    If i' != i or j' != j
        dK2_i'j'/dK1_ij = 0
If i' == j' and (i' or j' in ch.prescribed_dofs)
    If i == j
        # includes the case i == j and !(i in ch.prescribed_dofs)
        dK2_i'j'/dK1_ij = d(meandiag(K1))/dK1_ii
    If i != j
        dK2_i'j'/dK1_ij = 0

We have to compute d(meandiag(K1))/dK1_ii, i in ch.prescribed_dofs.
    d(meandiag(K1))/dK1_ii = sign(K1_ii) / size(K1, 1)

If i != j and i or j in ch.prescribed_dofs
    dg/dK1_ij = 0
If i != j and !(i or j in ch.prescribed_dofs)
    dg/dK1_ij = Delta[i, j]
If i == j and i in prescribed_dofs
    dg/dK1_ii = 
        sum_{i' in prescribed_dofs} Delta[i',i'] * d(meandiag(K1))/dK1_ii
If i == j and !(i in prescribed_dofs)
    dg/dK1_ii = Delta[i, i] + 
        sum_{i' in prescribed_dofs} Delta[i',i'] * d(meandiag(K1))/dK1_ii
=#
function _add_sparse_diagonal_entry!(K::SparseMatrixCSC, d::Integer, val)
    col_start = K.colptr[d]
    col_stop = K.colptr[d + 1] - 1
    lo = col_start
    hi = col_stop
    while lo <= hi
        mid = (lo + hi) >>> 1
        r = K.rowval[mid]
        if r == d
            K.nzval[mid] += val
            return nothing
        elseif r < d
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    K[d, d] = val
    return nothing
end

function _add_scaled_diagonal!(K, jac_diag, c)
    base = _base_matrix(K)
    if base isa SparseMatrixCSC
        for i in axes(base, 1)
            val = c * jac_diag[i]
            iszero(val) || _add_sparse_diagonal_entry!(base, i, val)
        end
    else
        for i in axes(base, 1)
            base[i, i] += c * jac_diag[i]
        end
    end
    return K
end

function ChainRulesCore.rrule(::typeof(apply_boundary_with_meandiag!), K, ch)
    project_to = ChainRulesCore.ProjectTo(K)
    n = size(K, 1)
    diag_signs = Vector{eltype(K)}(undef, n)
    for i in 1:n
        diag_signs[i] = sign(K[i, i]) / n
    end
    function pullback_fn(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent(), NoTangent()
        Δ_ch_diagsum = zero(eltype(K))
        for d in ch.prescribed_dofs
            Δ_ch_diagsum += Δ[d, d]
        end
        ΔK = copy(project_to(Δ))
        apply_boundary_with_zerodiag!(ΔK, ch)
        if !iszero(Δ_ch_diagsum)
            _add_scaled_diagonal!(ΔK, diag_signs, Δ_ch_diagsum)
        end
        return NoTangent(), ΔK, NoTangent()
    end
    return apply_boundary_with_meandiag!(K, ch), pullback_fn
end

########################################

# TODO apply!(K, f, ch) if needed
