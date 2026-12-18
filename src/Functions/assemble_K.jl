"""
    AssembleKFun(problem)

Assemble element-wise matrices into a global sparse matrix. Useful in
buckling-constrained optimization.

Call as `K = assemble(Kes)` where `Kes` is a vector of element matrices.
Returns a `SparseMatrixCSC`.
"""
mutable struct AssembleKFun{T,Tp<:StiffnessTopOptProblem,TK<:AbstractMatrix{T}} <:
               AbstractFunction{T}
    problem::Tp
    K::TK
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::AssembleKFun)
    return println(io, "TopOpt global linear stiffness matrix assembly function")
end

function AssembleKFun(problem::StiffnessTopOptProblem)
    K = initialize_K(problem)
    return AssembleKFun{eltype(K),typeof(problem),typeof(K)}(problem, K)
end

"""
    assembleK(Kes) = (Σ_ei x_e * K_ei)

Forward-pass function call.
"""
function (ak::AssembleKFun{T})(Kes::AbstractVector{<:AbstractMatrix{T}}) where {T}
    @unpack problem, K = ak
    dh = problem.ch.dh
    cell_dofs = problem.metadata.cell_dofs
    ncells = size(cell_dofs, 2)
    length(Kes) == ncells || throw(
        DimensionMismatch(
            "AssembleKFun: expected $ncells element matrices, got $(length(Kes))."
        ),
    )
    _K = K isa Symmetric ? K.data : K
    if _K isa SparseMatrixCSC
        _K.nzval .= 0
    else
        fill!(_K, zero(T))
    end
    assembler = Ferrite.start_assemble(_K; fillzero=false)
    for ci in 1:ncells
        Ke_i = Kes[ci]
        Ke = Ke_i isa Symmetric ? Ke_i.data : Ke_i
        size(Ke) == (size(cell_dofs, 1), size(cell_dofs, 1)) || throw(
            DimensionMismatch(
                "AssembleKFun: element matrix $ci has size $(size(Ke)), expected ($(size(cell_dofs, 1)), $(size(cell_dofs, 1))).",
            ),
        )
        Ferrite.assemble!(assembler, @view(cell_dofs[:, ci]), Ke)
    end
    return copy(K)
end

"""
    ChainRulesCore.rrule(ak::AssembleKFun{T}, Kes)

`rrule` for autodiff. 
    
Let's consider composite function `g(F(...))`, where
`F` can be a struct-valued, vector-valued, or matrix-valued function.
In the case here, `F = AssembleKFun`. Then `rrule` wants us to find `g`'s derivative
w.r.t each *output* of `F`, given `g`'s derivative w.r.t. each *input* of `F`.
Here, `F: K_e -> K_ij = sum_e K_e_ij`. Then `dK_ij/dK_e_ij = 1`.
And we know `Delta_ij = dg/dK_ij`.

And our goal for `rrule` is to go from `dg/dKij` to `dg/dK_e_ij`, 
which has the same structure as the input `K_e`.

    dg/dK_e_ij = sum_i'j' dg/dK_i'j' dK_i'j'/dK_e_ij
    		   = dg/dK_ij dK_ij/dK_e_ij
    		   # i, j above are global indices
    		   # i, j below are local indices
    		   = Delta[global_dofs[i], global_dofs[j]]

    (dK_i'j'/dK_e_ij = 0 unless i' == i, j' == j, (i, j) in e)

which can be shortened as:

    dg/dK_e = Delta[global_dofs, global_dofs]
"""
function ChainRulesCore.rrule(
    ak::AssembleKFun{T}, Kes::AbstractVector{<:AbstractMatrix{T}}
) where {T}
    @unpack problem, K = ak
    cell_dofs = problem.metadata.cell_dofs
    ncells = size(cell_dofs, 2)
    length(Kes) == ncells || throw(
        DimensionMismatch(
            "AssembleKFun rrule: expected $ncells element matrices, got $(length(Kes))."
        ),
    )
    # * forward-pass
    Kval = ak(Kes)
    nloc = size(cell_dofs, 1)
    local_axes = axes(cell_dofs, 1)
    function assembleK_pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Tout = promote_type(T, eltype(Δ))
        ΔKes = Vector{Matrix{Tout}}(undef, ncells)
        for ci in 1:ncells
            M = Matrix{Tout}(undef, nloc, nloc)
            for (lj, col) in enumerate(local_axes)
                gj = cell_dofs[col, ci]
                for (li, row) in enumerate(local_axes)
                    gi = cell_dofs[row, ci]
                    M[li, lj] = convert(Tout, Δ[gi, gj])
                end
            end
            ΔKes[ci] = M
        end
        return NoTangent(), ΔKes
    end
    return Kval, assembleK_pullback
end
