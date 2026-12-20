using TopOpt.TopOptProblems: getE
import TopOpt.TopOptProblems: element_kσ
using TopOpt.TrussTopOptProblems: truss_reinit!
using ..TopOpt: PENALTY_BEFORE_INTERPOLATION
using ..Utilities: density, getpenalty

"""
    TrussElementKσFun(problem, solver)

Element-wise stress/geometric stiffness matrices for truss domains. Used in
buckling-constrained truss optimization.

Call as `Kσs = Kσsf(u, ρ)` where `u` is the displacement vector and `ρ` is the
penalized/interpolated design. Returns a vector of symmetric matrices.
"""
mutable struct TrussElementKσFun{
    T,
    Tp<:TrussProblem,
    Ts<:AbstractFEASolver,
    TK<:AbstractVector{<:AbstractMatrix{T}},
    TE<:AbstractVector{<:AbstractVector{T}},
    Td<:AbstractVector{<:AbstractMatrix{T}},
    TL<:AbstractVector{T},
} <: AbstractFunction{T}
    problem::Tp
    solver::Ts
    Kσes::TK
    EALγ_s::TE
    δmat_s::Td
    L_s::TL
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::TrussElementKσFun)
    return println(
        io, "TopOpt element stress stiffness matrix (Kσ_e) construction function"
    )
end

function TrussElementKσFun(
    problem::TrussProblem{xdim,T}, solver::AbstractFEASolver
) where {xdim,T}
    Es = getE(problem)
    As = getA(problem)
    dh = problem.ch.dh
    cellvalues = solver.elementinfo.cellvalues
    ndof_pc = ndofs_per_cell(dh)
    n_basefuncs = getnbasefunctions(cellvalues)
    ndof_pc == xdim * n_basefuncs || throw(
        DimensionMismatch(
            "TrussElementKσFun: expected ndof_pc=$(xdim * n_basefuncs), got $ndof_pc"
        ),
    )
    n_basefuncs == 2 || throw(
        ArgumentError(
            "TrussElementKσFun: expected 2 base functions for truss element, got $n_basefuncs",
        ),
    )

    δmat = zeros(T, ndof_pc, ndof_pc)
    Kσes = Matrix{T}[]
    EALγ_s = Vector{T}[]
    δmat_s = Matrix{T}[]
    L_s = T[]
    for (cellidx, cell) in enumerate(CellIterator(dh))
        E = Es[cellidx]
        A = As[cellidx]
        L = norm(cell.coords[1] - cell.coords[2])
        R = compute_local_axes(cell.coords[1], cell.coords[2])
        # local axial projection operator (local axis transformation)
        γ = vcat(-R[:, 1], R[:, 1])
        push!(EALγ_s, (E * A / L) * γ)

        fill!(δmat, 0.0)
        for i in 2:size(R, 2)
            δ = vcat(-R[:, i], R[:, i])
            δmat .+= δ * δ'
        end
        push!(δmat_s, copy(δmat))
        push!(L_s, T(L))
        push!(Kσes, zeros(T, ndof_pc, ndof_pc))
    end
    return TrussElementKσFun{
        T,
        typeof(problem),
        typeof(solver),
        typeof(Kσes),
        typeof(EALγ_s),
        typeof(δmat_s),
        typeof(L_s),
    }(
        problem, solver, Kσes, EALγ_s, δmat_s, L_s
    )
end

"""
    (eksig::TrussElementKσFun)(u_e::AbstractVector, x_e::Number, ci::Integer)

Compute the stress (geometric) stiffness matrix for **truss element** index
`ci` (axial bar element, no bending or torsion), with nodal deformation `u_e`
and penalized density `x_e`.

The matrix formulation is defined in eqs. (3) and (4) of
[Gavin2014](@cite), and is equivalent to the one used in [Kocvara2002](@cite).

Note: bar axial force is computed using a first-order approximation.
A better approximation would be:
`EA/L * (u3-u1 + 1/(2*L0)*(u4-u2)^2) = EA/L * (γ'*u + 1/2*(δ'*u)^2)`;
see [Gavin2014](@cite).
"""
function (eksig::TrussElementKσFun)(u_e::AbstractVector, x_e::Number, ci::Integer)
    @unpack EALγ_s, δmat_s, L_s = eksig
    g = EALγ_s[ci]
    length(u_e) == length(g) || throw(
        DimensionMismatch(
            "TrussElementKσFun: expected $(length(g)) local displacement entries, got $(length(u_e)).",
        ),
    )
    gu = zero(promote_type(eltype(g), eltype(u_e), typeof(x_e)))
    for i in eachindex(g)
        gu += g[i] * u_e[i]
    end
    q_cell = x_e * gu
    return (q_cell / L_s[ci]) * δmat_s[ci]
end

function (eksig::TrussElementKσFun)(u::DisplacementResult, x::PseudoDensities)
    @unpack problem, solver, Kσes, EALγ_s, δmat_s, L_s = eksig
    penalty = getpenalty(solver)
    xmin = solver.xmin
    dh = problem.ch.dh
    ncells = getncells(dh.grid)
    ncells == length(x.x) || throw(
        DimensionMismatch(
            "TrussElementKσFun: expected $(ncells) cells, got $(length(x.x))"
        ),
    )
    ndofs(dh) == length(u.u) || throw(
        DimensionMismatch(
            "TrussElementKσFun: expected $(ndofs(dh)) DOFs, got $(length(u.u))"
        ),
    )
    cell_dofs = problem.metadata.cell_dofs
    for ci in axes(cell_dofs, 2)
        # Apply the same penalty/interpolation as ElementKFun and the stiffness assembly
        ρ_e, _ = get_ρ_dρ(x.x[ci], penalty, xmin)
        g = EALγ_s[ci]
        gu = zero(eltype(Kσes[ci]))
        for l in axes(cell_dofs, 1)
            gu += g[l] * u.u[cell_dofs[l, ci]]
        end
        q_cell = ρ_e * gu / L_s[ci]
        K = Kσes[ci]
        δ = δmat_s[ci]
        for idx in eachindex(K)
            K[idx] = q_cell * δ[idx]
        end
    end
    # Return fresh matrix copies so previously returned results are not
    # invalidated by later evaluations.
    return [copy(K) for K in Kσes]
end

function ChainRulesCore.rrule(
    eksig::TrussElementKσFun{T}, u::DisplacementResult, x::PseudoDensities
) where {T}
    @unpack problem, solver, EALγ_s, δmat_s, L_s = eksig
    dh = problem.ch.dh
    Kσes = eksig(u, x)
    design = copy(x.x)
    u_vec = copy(u.u)
    penalty = copy(getpenalty(solver))
    xmin = solver.xmin
    cell_dofs = problem.metadata.cell_dofs

    function pullback_fn(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent()
        Δu = zeros(T, size(u_vec))
        Δx = zeros(T, size(design))
        for ci in axes(cell_dofs, 2)
            Δci = Δ[ci]
            Δci isa ChainRulesCore.AbstractZero && continue
            Δci isa AbstractMatrix || throw(
                ArgumentError(
                    "TrussElementKσFun rrule: expected matrix cotangents, got $(typeof(Δci)).",
                ),
            )
            δ = δmat_s[ci]
            inner = zero(promote_type(T, eltype(Δci)))
            for idx in eachindex(δ)
                inner += Δci[idx] * δ[idx]
            end
            g = EALγ_s[ci]
            gu = zero(T)
            for l in axes(cell_dofs, 1)
                gu += g[l] * u_vec[cell_dofs[l, ci]]
            end
            ρ_e, dρ_dx = get_ρ_dρ(design[ci], penalty, xmin)
            L = L_s[ci]
            coef_u = ρ_e * inner / L
            for l in axes(cell_dofs, 1)
                Δu[cell_dofs[l, ci]] += coef_u * g[l]
            end
            Δx[ci] = dρ_dx * (gu / L) * inner
        end
        return NoTangent(), Tangent{typeof(u)}(; u=Δu), Tangent{typeof(x)}(; x=Δx)
    end
    return Kσes, pullback_fn
end

#####################################

"""
    _continuum_kσ_unpenalized!(
        Kout, problem, cellvalues, u, cell_dofs, ci, λ, two_mu, scale, Vgrad
    )

Fill `Kout` with the continuum geometric stiffness of cell `ci`, computed from
the nodal displacement field `u` and multiplied by `scale` (the penalized
density for the forward pass, or one for the unpenalized map). The nodal
displacement can be local (`cell_dofs === nothing`) or global.
"""
function _continuum_kσ_unpenalized!(
    Kout::AbstractMatrix{T},
    problem::StiffnessTopOptProblem{xdim},
    cellvalues,
    u,
    cell_dofs,
    ci,
    λ::T,
    two_mu::T,
    scale,
    Vgrad::AbstractMatrix{T},
) where {T,xdim}
    fill!(Kout, zero(T))
    nbase = getnbasefunctions(cellvalues)
    nquad = getnquadpoints(cellvalues)
    ndof = xdim * nbase
    size(Kout) == (ndof, ndof) || throw(
        DimensionMismatch(
            "ContinuumElementKσFun: workspace has size $(size(Kout)), expected ($ndof, $ndof).",
        ),
    )
    size(Vgrad) == (nbase, xdim) || throw(
        DimensionMismatch(
            "ContinuumElementKσFun: gradient workspace has size $(size(Vgrad)), expected ($nbase, $xdim).",
        ),
    )
    half_two_mu = two_mu / 2
    for q in 1:nquad
        dΩ = convert(T, getdetJdV(cellvalues, q))
        for a in 1:nbase
            v = shape_gradient(cellvalues, q, a)
            for d in 1:xdim
                Vgrad[a, d] = convert(T, v[d])
            end
        end
        tr = zero(T)
        for c in 1:nbase, d in 1:xdim
            localidx = xdim * (c - 1) + d
            ud = cell_dofs === nothing ? u[localidx] : u[cell_dofs[localidx, ci]]
            tr += ud * Vgrad[c, d]
        end
        for a in 1:nbase
            for b in 1:nbase
                dot_ab = zero(T)
                for d in 1:xdim
                    dot_ab += Vgrad[a, d] * Vgrad[b, d]
                end
                sab = λ * tr * dot_ab
                term = zero(T)
                for c in 1:nbase
                    uc_dot_va = zero(T)
                    vc_dot_vb = zero(T)
                    va_dot_vc = zero(T)
                    uc_dot_vb = zero(T)
                    for d in 1:xdim
                        localidx = xdim * (c - 1) + d
                        ud =
                            cell_dofs === nothing ? u[localidx] : u[cell_dofs[localidx, ci]]
                        uc_dot_va += ud * Vgrad[a, d]
                        vc_dot_vb += Vgrad[c, d] * Vgrad[b, d]
                        va_dot_vc += Vgrad[a, d] * Vgrad[c, d]
                        uc_dot_vb += ud * Vgrad[b, d]
                    end
                    term += uc_dot_va * vc_dot_vb + va_dot_vc * uc_dot_vb
                end
                sab += half_two_mu * term
                contribution = scale * dΩ * sab
                for d in 1:xdim
                    row = xdim * (a - 1) + d
                    col = xdim * (b - 1) + d
                    Kout[row, col] += contribution
                end
            end
        end
    end
    return Kout
end

"""
    ContinuumElementKσFun(problem, solver)

Element-wise geometric stiffness matrices for continuum (2D/3D) domains,
computed from the nodal displacements with the plane-strain (3D isotropic)
constitutive law of the stiffness assembly. Used in buckling-constrained
continuum optimization, e.g. as a differentiable penalty on the lowest
buckling eigenvalue.

Call as `Kσs = Kσsf(u, x)` where `u` is the displacement vector (a
`DisplacementResult`) and `x` is the penalized/interpolated design.
Returns a vector of symmetric matrices, one per element, each scaled by the
penalized density `ρ_e = penalty(density(x_e, xmin))`, consistent with the
stiffness assembly and [`TopOptProblems.buckling`](@ref).
"""
mutable struct ContinuumElementKσFun{
    T,
    Tp<:StiffnessTopOptProblem,
    Ts<:AbstractFEASolver,
    TK<:AbstractVector{<:AbstractMatrix{T}},
    Tcv,
    Tcc,
    Tvg<:AbstractMatrix{T},
} <: AbstractFunction{T}
    problem::Tp
    solver::Ts
    Kσes::TK
    cellvalues::Tcv
    cellcache::Tcc
    λ::T
    two_mu::T
    Vgrad::Tvg
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::ContinuumElementKσFun)
    return println(
        io, "TopOpt continuum element stress stiffness matrix (Kσ_e) construction function"
    )
end

function ContinuumElementKσFun(
    problem::StiffnessTopOptProblem{xdim,TT}, solver::AbstractFEASolver
) where {xdim,TT}
    dh = problem.ch.dh
    T = float(promote_type(TT, eltype(solver.u)))
    cellvalues = deepcopy(solver.elementinfo.cellvalues)
    ndof_pc = ndofs_per_cell(dh)
    n_basefuncs = getnbasefunctions(cellvalues)
    ndof_pc == xdim * n_basefuncs || throw(
        DimensionMismatch(
            "ContinuumElementKσFun: expected ndof_pc=$(xdim * n_basefuncs), got $ndof_pc",
        ),
    )
    ncells = getncells(dh.grid)
    Kσes = [zeros(T, ndof_pc, ndof_pc) for _ in 1:ncells]
    cellcache = Ferrite.CellCache(dh)
    E = TopOptProblems.getE(problem)
    ν = TopOptProblems.getν(problem)
    planestress = TopOptProblems.getplanestress(problem)
    λ = convert(T, planestress ? E * ν / (1 - ν^2) : E * ν / ((1 + ν) * (1 - 2 * ν)))
    two_mu = convert(T, E / (1 + ν))
    Vgrad = zeros(T, n_basefuncs, xdim)
    return ContinuumElementKσFun{
        T,
        typeof(problem),
        typeof(solver),
        typeof(Kσes),
        typeof(cellvalues),
        typeof(cellcache),
        typeof(Vgrad),
    }(
        problem, solver, Kσes, cellvalues, cellcache, λ, two_mu, Vgrad
    )
end

"""
    (eksig::ContinuumElementKσFun)(u_e::AbstractVector, x_e::Number, ci::Integer)

Compute the geometric stiffness matrix for continuum element index `ci` from
its nodal displacements `u_e` and penalized density `x_e`.
"""
function (eksig::ContinuumElementKσFun)(u_e::AbstractVector, x_e::Number, ci::Integer)
    Ferrite.reinit!(eksig.cellcache, ci)
    reinit!(eksig.cellvalues, eksig.cellcache)
    ndof = size(eksig.Kσes[ci], 1)
    length(u_e) == ndof || throw(
        DimensionMismatch(
            "ContinuumElementKσFun: expected $ndof local displacement entries, got $(length(u_e)).",
        ),
    )
    K = zeros(eltype(eksig.Kσes[ci]), ndof, ndof)
    _continuum_kσ_unpenalized!(
        K,
        eksig.problem,
        eksig.cellvalues,
        u_e,
        nothing,
        ci,
        eksig.λ,
        eksig.two_mu,
        convert(eltype(K), x_e),
        eksig.Vgrad,
    )
    return K
end

function (eksig::ContinuumElementKσFun)(u::DisplacementResult, x::PseudoDensities)
    @unpack problem, solver, Kσes, λ, two_mu, Vgrad = eksig
    penalty = getpenalty(solver)
    xmin = solver.xmin
    dh = problem.ch.dh
    ncells = getncells(dh.grid)
    ncells == length(x.x) || throw(
        DimensionMismatch(
            "ContinuumElementKσFun: expected $(ncells) cells, got $(length(x.x))"
        ),
    )
    ndofs(dh) == length(u.u) || throw(
        DimensionMismatch(
            "ContinuumElementKσFun: expected $(ndofs(dh)) DOFs, got $(length(u.u))"
        ),
    )
    cell_dofs = problem.metadata.cell_dofs
    for ci in axes(cell_dofs, 2)
        Ferrite.reinit!(eksig.cellcache, ci)
        reinit!(eksig.cellvalues, eksig.cellcache)
        # Apply the same penalty/interpolation as ElementKFun and the stiffness assembly
        ρ_e, _ = get_ρ_dρ(x.x[ci], penalty, xmin)
        _continuum_kσ_unpenalized!(
            Kσes[ci], problem, eksig.cellvalues, u.u, cell_dofs, ci, λ, two_mu, ρ_e, Vgrad
        )
    end
    return [copy(K) for K in Kσes]
end

function ChainRulesCore.rrule(
    eksig::ContinuumElementKσFun{T}, u::DisplacementResult, x::PseudoDensities
) where {T}
    @unpack problem, solver, λ, two_mu = eksig
    dh = problem.ch.dh
    Kσes = eksig(u, x)
    design = copy(x.x)
    u_vec = copy(u.u)
    penalty = copy(getpenalty(solver))
    xmin = solver.xmin
    cell_dofs = problem.metadata.cell_dofs

    function pullback_fn(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent()
        xdim = TopOptProblems.getdim(problem)
        cellvalues = deepcopy(eksig.cellvalues)
        cellcache = Ferrite.CellCache(dh)
        nbase = getnbasefunctions(cellvalues)
        ndof = size(cell_dofs, 1)
        nquad = getnquadpoints(cellvalues)
        Δu = zeros(T, size(u_vec))
        Δx = zeros(T, size(design))
        K0 = Matrix{T}(undef, ndof, ndof)
        W = Matrix{T}(undef, nbase, nbase)
        Vgrad = Matrix{T}(undef, nbase, xdim)
        C = Matrix{T}(undef, xdim, xdim)
        for ci in axes(cell_dofs, 2)
            Δci = Δ[ci]
            Δci isa ChainRulesCore.AbstractZero && continue
            Δci isa AbstractMatrix || throw(
                ArgumentError(
                    "ContinuumElementKσFun rrule: expected matrix cotangents, got $(typeof(Δci)).",
                ),
            )
            Ferrite.reinit!(cellcache, ci)
            reinit!(cellvalues, cellcache)
            _continuum_kσ_unpenalized!(
                K0, problem, cellvalues, u_vec, cell_dofs, ci, λ, two_mu, one(T), Vgrad
            )
            # W_ab = sum over spatial components d of Delta[(a,d),(b,d)].
            for a in 1:nbase, b in 1:nbase
                wab = zero(T)
                for d in 1:xdim
                    wab += Δci[(a - 1) * xdim + d, (b - 1) * xdim + d]
                end
                W[a, b] = wab
            end
            ρ_e, dρ_dx = get_ρ_dρ(design[ci], penalty, xmin)
            inner0 = zero(T)
            for a in 1:nbase, b in 1:nbase
                inner0 += W[a, b] * K0[(a - 1) * xdim + 1, (b - 1) * xdim + 1]
            end
            Δx[ci] = dρ_dx * inner0
            iszero(ρ_e) && continue
            half_two_mu = two_mu / 2
            for q in 1:nquad
                dΩ = convert(T, getdetJdV(cellvalues, q))
                for a in 1:nbase
                    v = shape_gradient(cellvalues, q, a)
                    for d in 1:xdim
                        Vgrad[a, d] = convert(T, v[d])
                    end
                end
                fill!(C, zero(T))
                for a in 1:nbase, b in 1:nbase
                    wab = W[a, b]
                    iszero(wab) && continue
                    for j in 1:xdim, i in 1:xdim
                        C[i, j] += wab * Vgrad[a, i] * Vgrad[b, j]
                    end
                end
                trC = zero(T)
                for d in 1:xdim
                    trC += C[d, d]
                end
                for c in 1:nbase, k in 1:xdim
                    vck = Vgrad[c, k]
                    term = λ * vck * trC
                    for j in 1:xdim
                        term += half_two_mu * C[k, j] * Vgrad[c, j]
                    end
                    for i in 1:xdim
                        term += half_two_mu * C[i, k] * Vgrad[c, i]
                    end
                    localidx = xdim * (c - 1) + k
                    Δu[cell_dofs[localidx, ci]] += ρ_e * dΩ * term
                end
            end
        end
        return NoTangent(), Tangent{typeof(u)}(; u=Δu), Tangent{typeof(x)}(; x=Δx)
    end
    return Kσes, pullback_fn
end
