using ..TopOpt: PENALTY_BEFORE_INTERPOLATION
using ..Utilities: density
import ..Utilities: get_ρ_dρ

"""
    element_kσ(sp, cellvalues, u_e)

Geometric stiffness matrix of a single cell from its nodal displacements
`u_e` (node-major, component-minor ordering, as `celldofs!` produces). The
matrix is unpenalized; `get_Kσs` and `ContinuumElementKσFun` scale it by the
penalized density. Uses the same 3D isotropic constitutive law (plane strain
for 2D problems) as the stiffness assembly: Lamé constants
`λ = Eν/((1+ν)(1-2ν))` and `2μ = E/(1+ν)`.
"""
function element_kσ(
    sp::StiffnessTopOptProblem{xdim,TT}, cellvalues::Ferrite.CellValues, u_e::AbstractVector
) where {xdim,TT}
    T = promote_type(TT, eltype(u_e))
    E = getE(sp)
    ν = getν(sp)
    n_basefuncs = getnbasefunctions(cellvalues)
    ndof_pc = xdim * n_basefuncs
    length(u_e) == ndof_pc || throw(
        DimensionMismatch(
            "element_kσ: expected $ndof_pc displacement components, got $(length(u_e))."
        ),
    )
    λ = T(getplanestress(sp) ? E * ν / (1 - ν^2) : E * ν / ((1 + ν) * (1 - 2 * ν)))
    two_mu = T(E / (1 + ν))
    workspace = _ElementKσWorkspace(T, xdim, n_basefuncs)
    u_local = Vector{T}(u_e)
    Kσ_e = zeros(T, ndof_pc, ndof_pc)
    _element_kσ!(Kσ_e, cellvalues, u_local, λ, two_mu, workspace)
    return Kσ_e
end

struct _ElementKσWorkspace{T}
    ψ_e::Matrix{T}
    G::Matrix{T}
    δ::Matrix{T}
    ϵ::Matrix{T}
    σ::Matrix{T}
    u_p::Matrix{T}
    tmp1::Matrix{T}
    tmp2::Matrix{T}
end
function _ElementKσWorkspace(::Type{T}, xdim::Int, n_basefuncs::Int) where {T}
    dim2 = xdim * xdim
    ndofs = xdim * n_basefuncs
    return _ElementKσWorkspace{T}(
        zeros(T, dim2, dim2),
        zeros(T, dim2, ndofs),
        Matrix{T}(1.0I, xdim, xdim),
        zeros(T, xdim, xdim),
        zeros(T, xdim, xdim),
        zeros(T, xdim, xdim),
        zeros(T, dim2, ndofs),
        zeros(T, ndofs, ndofs),
    )
end

function _element_kσ!(
    Kσ_e::AbstractMatrix{T},
    cellvalues::Ferrite.CellValues,
    u_e::AbstractVector,
    λ::T,
    two_mu::T,
    workspace::_ElementKσWorkspace{T},
) where {T}
    xdim = size(workspace.δ, 1)
    n_basefuncs = getnbasefunctions(cellvalues)
    ndof_pc = xdim * n_basefuncs
    size(Kσ_e) == (ndof_pc, ndof_pc) || throw(
        DimensionMismatch(
            "element_kσ: output matrix has size $(size(Kσ_e)); expected ($ndof_pc, $ndof_pc).",
        ),
    )
    fill!(Kσ_e, zero(T))
    ψ_e = workspace.ψ_e
    G = workspace.G
    δ = workspace.δ
    ϵ = workspace.ϵ
    σ = workspace.σ
    u_p = workspace.u_p
    tmp1 = workspace.tmp1
    tmp2 = workspace.tmp2
    for q_point in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q_point)
        fill!(ψ_e, zero(T))
        fill!(G, zero(T))
        for a in 1:n_basefuncs
            ∇ϕ = shape_gradient(cellvalues, q_point, a)
            base_offset = xdim * (a - 1)
            for j in 1:xdim, i in 1:xdim
                u_p[i, j] = u_e[base_offset + i] * ∇ϕ[j]
            end
            for j in 1:xdim, i in 1:xdim
                ϵ[i, j] = (u_p[i, j] + u_p[j, i]) / 2
            end
            trace_ϵ = zero(T)
            for i in 1:xdim
                trace_ϵ += ϵ[i, i]
            end
            for j in 1:xdim, i in 1:xdim
                σ[i, j] = λ * δ[i, j] * trace_ϵ + two_mu * ϵ[i, j]
            end
            for d in 1:xdim
                row0 = (d - 1) * xdim
                for j in 1:xdim, i in 1:xdim
                    ψ_e[row0 + i, row0 + j] += σ[i, j]
                end
                col = base_offset + d
                for i in 1:xdim
                    G[row0 + i, col] = ∇ϕ[i]
                end
            end
        end
        mul!(tmp1, ψ_e, G)
        mul!(tmp2, transpose(G), tmp1)
        for j in 1:ndof_pc, i in 1:ndof_pc
            Kσ_e[i, j] += tmp2[i, j] * dΩ
        end
    end
    return Kσ_e
end

"""
    get_Kσs(sp, u_dofs, cellvalues, vars, penalty, xmin; Kσs=nothing)

Compute the per-cell geometric stiffness matrices `Kσ` from the displacement
DOFs `u_dofs` and the `cellvalues` of a stiffness topology optimization
problem `sp`. Each element's Kσ is scaled by the penalized density
`ρ = penalty(density(vars[e], xmin))` (or `density(penalty(vars[e]), xmin)`
depending on `PENALTY_BEFORE_INTERPOLATION`), consistent with the stiffness
assembly. Used by `buckling`. Pass a preallocated vector of matrices as
`Kσs` to fill it in place without allocating the output.

The stress is computed using the 3D isotropic constitutive law (plane
strain for 2D problems), with Lamé constants
`λ = Eν/((1+ν)(1-2ν))` and `2μ = E/(1+ν)`, matching the stiffness matrix
assembly. See [Bathe1996](@cite) §4.2 for the plane-strain formulation
and [CookMalkusPlesha1989](@cite) §13 for the geometric stiffness matrix.
"""
function get_Kσs(
    sp::StiffnessTopOptProblem{xdim,TT},
    u_dofs,
    cellvalues::Ferrite.CellValues,
    vars=ones(TT, getncells(sp.ch.dh.grid)),
    penalty=PowerPenaltyFun{TT}(1),
    xmin=TT(1//1000);
    Kσs=nothing,
) where {xdim,TT}
    dh = sp.ch.dh
    T = promote_type(TT, eltype(u_dofs))
    ndof_pc = ndofs_per_cell(dh)
    n_basefuncs = getnbasefunctions(cellvalues)
    ndof_pc == xdim * n_basefuncs || throw(
        DimensionMismatch(
            "get_Kσs: DofHandler has $ndof_pc DOFs per cell but $xdim components times $n_basefuncs basis functions.",
        ),
    )
    cell_dofs = sp.metadata.cell_dofs
    ncells = size(cell_dofs, 2)
    length(vars) == ncells || throw(
        DimensionMismatch(
            "get_Kσs: expected $ncells design variables, got $(length(vars))."
        ),
    )
    if Kσs === nothing
        Kσs = [zeros(T, ndof_pc, ndof_pc) for _ in 1:ncells]
    else
        length(Kσs) == ncells || throw(
            DimensionMismatch(
                "get_Kσs: output buffer has $(length(Kσs)) entries; expected $ncells."
            ),
        )
        for e in eachindex(Kσs)
            size(Kσs[e]) == (ndof_pc, ndof_pc) || throw(
                DimensionMismatch(
                    "get_Kσs: output matrix $e has size $(size(Kσs[e])); expected ($ndof_pc, $ndof_pc).",
                ),
            )
        end
    end
    E = getE(sp)
    ν = getν(sp)
    λ = T(getplanestress(sp) ? E * ν / (1 - ν^2) : E * ν / ((1 + ν) * (1 - 2 * ν)))
    two_mu = T(E / (1 + ν))
    workspace = _ElementKσWorkspace(T, xdim, n_basefuncs)
    u_local = Vector{T}(undef, ndof_pc)
    cell_cache = CellCache(dh, UpdateFlags(; dofs=false))
    for cellidx in axes(cell_dofs, 2)
        for j in 1:ndof_pc
            dof = cell_dofs[j, cellidx]
            1 <= dof <= length(u_dofs) || throw(BoundsError(u_dofs, dof))
            u_local[j] = u_dofs[dof]
        end
        reinit!(cell_cache, cellidx)
        reinit!(cellvalues, cell_cache)
        Kσ_e = Kσs[cellidx]
        _element_kσ!(Kσ_e, cellvalues, u_local, λ, two_mu, workspace)
        ρ_e = _element_density(vars[cellidx], penalty, xmin)
        Kσ_e .*= ρ_e
    end

    return Kσs
end

"""
    buckling(problem, ginfo, einfo, [vars, penalty, xmin]; u=nothing)

Assemble the global geometric stiffness matrix `Kσ` for a stiffness topology
optimization `problem` from the global FEA info `ginfo` and element FEA info
`einfo`. Returns `(K, Kσ)`, the elastic and geometric stiffness matrices. Each
element's geometric stiffness is scaled by the penalized density `ρ(vars[e])`,
consistent with the stiffness assembly in `assemble!`. Pass `u` to reuse a
precomputed displacement field; otherwise the solver solves `ginfo.K \\ ginfo.f`
using the cached Cholesky or QR factorization when available.

See [Bathe1996](@cite) §9.3 for linearized buckling analysis and
[CookMalkusPlesha1989](@cite) §13 for the geometric stiffness assembly.
"""
function buckling(
    problem::StiffnessTopOptProblem{xdim,T},
    ginfo,
    einfo,
    vars=ones(T, getncells(problem.ch.dh.grid)),
    penalty=PowerPenaltyFun{T}(1),
    xmin=T(1) / 1000;
    u=nothing,
) where {xdim,T}
    if u === nothing
        u = if ginfo.cholK !== nothing
            ginfo.cholK \ ginfo.f
        elseif ginfo.qrK !== nothing
            ginfo.qrK \ ginfo.f
        else
            ginfo.K \ ginfo.f
        end
    end
    Kσs = get_Kσs(problem, u, einfo.cellvalues, vars, penalty, xmin)
    Kσ = deepcopy(ginfo.K)
    _Kσ = Kσ isa Symmetric ? Kσ.data : Kσ
    if _Kσ isa SparseMatrixCSC
        _Kσ.nzval .= 0
    else
        fill!(_Kσ, zero(eltype(_Kσ)))
    end
    cell_dofs = problem.metadata.cell_dofs
    assembler = Ferrite.start_assemble(
        _Kσ; fillzero=false, maxcelldofs_hint=size(cell_dofs, 1)
    )

    # * assemble global geometric stiffness matrix
    for i in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, i]
        Ferrite.assemble!(assembler, dofs, Kσs[i])
    end

    # `ginfo.K` is condensed by `apply!(K, f, ch)` during assembly; apply the
    # same constraints to `Kσ` so the generalized eigenproblem `Kφ = λKσφ`
    # does not couple through prescribed DOFs. The diagonal is zeroed at
    # prescribed DOFs so the constrained modes satisfy `φ_p = 0` exactly
    # instead of introducing a spurious unit eigenvalue.
    Ferrite.apply!(Kσ, problem.ch)
    zero_value = zero(eltype(_Kσ))
    for d in problem.ch.prescribed_dofs
        _Kσ[d, d] = zero_value
    end

    return ginfo.K, Kσ
end
