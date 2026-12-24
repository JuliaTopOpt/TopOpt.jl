function _stability_dof_elements(problem::StiffnessTopOptProblem)
    n = ndofs(problem.ch.dh)
    cell_dofs = problem.metadata.cell_dofs
    out = [Int[] for _ in 1:n]
    for e in axes(cell_dofs, 2), l in axes(cell_dofs, 1)
        push!(out[cell_dofs[l, e]], e)
    end
    return out
end

function _pseudo_mass_data(
    solver::NonlinearFEASolver,
    design::AbstractVector,
    dof_elements::Vector{Vector{Int}},
    exponent,
    floor,
    ::Type{T},
) where {T}
    problem = solver.problem
    cell_dofs = problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    n = length(solver.u)
    penalty = getpenalty(solver)
    xmin = solver.xmin
    q = convert(T, exponent)
    floor_t = convert(T, floor)
    q > zero(T) || throw(ArgumentError("pseudo_mass_exponent must be positive."))
    floor_t > zero(T) || throw(ArgumentError("pseudo_mass floor must be positive."))
    rho = T[convert(T, get_ρ(design[e], penalty, xmin)) for e in 1:nel]
    rho_dof = _zeros_vector(T, n)
    mass = ones(T, n)
    dmdrho = _zeros_vector(T, n)
    for d in 1:n
        els = dof_elements[d]
        isempty(els) && continue
        rd = sum(rho[e] for e in els) / convert(T, length(els))
        rho_dof[d] = rd
        raw_mass = rd^q
        mass[d] = max(raw_mass, floor_t)
        dmdrho[d] = raw_mass > floor_t ? q * rd^(q - one(T)) : zero(T)
    end
    return (mass=mass, dmdrho=dmdrho, rho_dof=rho_dof)
end

function _pseudo_mass_design_gradient(
    solver::NonlinearFEASolver,
    design::AbstractVector,
    dof_elements::Vector{Vector{Int}},
    dmdrho::AbstractVector,
    z_full::AbstractVector,
    ::Type{T},
) where {T}
    problem = solver.problem
    cell_dofs = problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    nloc = size(cell_dofs, 1)
    penalty = getpenalty(solver)
    xmin = solver.xmin
    grad = _zeros_vector(T, nel)
    for e in 1:nel
        _, dpx = get_ρ_dρ(design[e], penalty, xmin)
        dpx_t = convert(T, dpx)
        acc = zero(T)
        for l in 1:nloc
            d = cell_dofs[l, e]
            z = convert(T, z_full[d])
            iszero(z) && continue
            nadj = length(dof_elements[d])
            nadj == 0 && continue
            acc += z * convert(T, dmdrho[d]) / convert(T, nadj) * dpx_t
        end
        grad[e] = acc
    end
    return grad
end

function _sparse_smallest_eigenpairs(
    K::SparseMatrixCSC, M::Union{Nothing,AbstractVector}, m::Integer
)
    n = size(K, 1)
    if M === nothing
        E = Arpack.eigs(Symmetric(K); nev=m, which=:SR)
        vals = collect(E[1])
        vecs = Matrix(E[2])
    else
        length(M) == n || throw(
            DimensionMismatch("pseudo-mass vector has length $(length(M)); expected $n."),
        )
        all(x -> isfinite(x) && x > zero(x), M) ||
            throw(ArgumentError("pseudo-mass entries must be positive and finite."))
        invsqrt = 1 ./ sqrt.(M)
        D = spdiagm(0 => invsqrt)
        Kbar = D * K * D
        E = Arpack.eigs(Symmetric(Kbar); nev=m, which=:SR)
        vals = collect(E[1])
        vecs = Matrix(E[2]) .* invsqrt
    end
    return vals, vecs
end

function _smallest_eigenpairs(
    K::AbstractMatrix, M::Union{Nothing,AbstractVector}, m::Integer
)
    n = size(K, 1)
    size(K, 2) == n || throw(DimensionMismatch("stiffness matrix must be square."))
    1 <= m <= n || throw(
        ArgumentError("requested $m eigenvalues from a $n-dimensional tangent matrix.")
    )
    if K isa SparseMatrixCSC && n >= 32 && m <= n - 2
        vals, vecs = _sparse_smallest_eigenpairs(K, M, m)
    else
        E = if M === nothing
            eigen(Symmetric(Matrix(K)))
        else
            length(M) == n || throw(
                DimensionMismatch(
                    "pseudo-mass vector has length $(length(M)); expected $n."
                ),
            )
            eigen(Symmetric(Matrix(K)), Symmetric(Diagonal(collect(M))))
        end
        vals = collect(E.values)
        vecs = Matrix(E.vectors)
    end
    perm = sortperm(vals)
    vals = vals[perm]
    vecs = vecs[:, perm]
    for i in 1:m
        v = @view vecs[:, i]
        nm = M === nothing ? norm(v) : sqrt(dot(v, collect(M) .* v))
        isfinite(nm) && nm > zero(nm) ||
            throw(ArgumentError("eigenvector $i has invalid normalization $nm."))
        v ./= nm
    end
    return vals[1:m], vecs[:, 1:m]
end

function _stability_value_coefficients(fun, lambda::AbstractVector{T}) where {T}
    m = length(lambda)
    margin = convert(T, fun.margin)
    aggregate = fun.aggregate
    if aggregate === :min
        value = margin - lambda[1]
        coeffs = _zeros_vector(T, m)
        coeffs[1] = -one(T)
        return value, coeffs
    elseif aggregate === :ks
        scale = convert(T, fun.scale)
        gamma = convert(T, fun.ks_gamma)
        g = [-(lambda[i] - margin) / scale for i in 1:m]
        maxg = maximum(g)
        exps = exp.(gamma .* (g .- maxg))
        S = sum(exps)
        KS = maxg + log(S) / gamma
        coeffs = -(exps ./ S)
        return scale * KS, coeffs
    elseif aggregate === :pnorm
        p = convert(T, fun.p_norm)
        p > zero(T) || throw(ArgumentError("p_norm must be positive."))
        violations = [max(margin - lambda[i], zero(T)) for i in 1:m]
        S = sum(v -> v^p, violations)
        if iszero(S)
            return zero(T), _zeros_vector(T, m)
        end
        value = S^(inv(p))
        coeffs = T[
            violations[i] > zero(T) ? -(violations[i] / value)^(p - one(T)) : zero(T) for
            i in 1:m
        ]
        return value, coeffs
    else
        throw(
            ArgumentError(
                "stability aggregate must be :min, :ks, or :pnorm; got $(repr(aggregate))."
            ),
        )
    end
end

function _stability_eigen_analysis(
    solver::NonlinearFEASolver{T}, snapshot, design::AbstractVector, fun; ncompute::Integer
) where {T}
    free = solver.free_dofs
    n = length(snapshot.u)
    Kfull = snapshot.tangent
    Kfree = Kfull[free, free]
    mass_data = if fun.pseudo_mass
        _pseudo_mass_data(
            solver,
            design,
            fun.dof_elements,
            fun.pseudo_mass_exponent,
            fun.mass_floor,
            T,
        )
    else
        nothing
    end
    Mfree = mass_data === nothing ? nothing : mass_data.mass[free]
    ncomp = min(Int(ncompute), length(free))
    ncomp >= 1 || throw(ArgumentError("stability analysis requires free DOFs."))
    allvals, allvecs = _smallest_eigenpairs(Kfree, Mfree, ncomp)
    if fun.aggregate === :min && length(allvals) >= 2
        gap = allvals[2] - allvals[1]
        tol = max(one(T), abs(allvals[1])) * convert(T, 1e-7)
        gap > tol || throw(
            ArgumentError(
                "NonlinearStabilityFun: the lowest eigenvalue is repeated or within tolerance ($gap); use aggregate=:ks to obtain a differentiable spectral aggregate.",
            ),
        )
    end
    vals = allvals[1:(fun.modes)]
    vecs = allvecs[:, 1:(fun.modes)]
    value, coeffs = _stability_value_coefficients(fun, vals)
    Vfull = _zeros_matrix(T, n, fun.modes)
    for i in 1:(fun.modes)
        for (j, dof) in enumerate(free)
            Vfull[dof, i] = vecs[j, i]
        end
    end
    Zfull = _zeros_vector(T, n)
    if mass_data !== nothing
        for i in 1:(fun.modes)
            c = convert(T, coeffs[i]) * convert(T, vals[i])
            iszero(c) && continue
            for (j, dof) in enumerate(free)
                Zfull[dof] += c * vecs[j, i]^2
            end
        end
    end
    return (
        values=vals,
        vectors=Vfull,
        mass_weights=Zfull,
        mass_data=mass_data,
        value=value,
        coeffs=coeffs,
    )
end

function _stability_adjoint_rhs(
    solver::NonlinearFEASolver,
    u_full::AbstractVector,
    design::AbstractVector,
    Wfull::AbstractMatrix{T},
) where {T}
    n = length(u_full)
    g = _zeros_vector(T, n)
    cell_dofs = solver.problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    n = length(solver.u)
    # Keep the full-DOF dimension; fixed entries remain zero after solving.
    penalty = getpenalty(solver)
    xmin = solver.xmin
    h = convert(T, cbrt(eps(Float64)))
    for e in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, e]
        Wblock = Matrix{T}(undef, nloc, nloc)
        anyw = false
        for j in 1:nloc, i in 1:nloc
            val = convert(T, Wfull[dofs[i], dofs[j]])
            Wblock[i, j] = val
            anyw |= !iszero(val)
        end
        anyw || continue
        ue = T[u_full[dofs[i]] for i in 1:nloc]
        st = TopOpt.FEA._nonlinear_element_state(solver, e, ue, design[e], T; penalty, xmin)
        for l in 1:nloc
            uep = copy(ue)
            uem = copy(ue)
            uep[l] += h
            uem[l] -= h
            stp = TopOpt.FEA._nonlinear_element_state(
                solver, e, uep, design[e], T; penalty, xmin
            )
            stm = TopOpt.FEA._nonlinear_element_state(
                solver, e, uem, design[e], T; penalty, xmin
            )
            acc = zero(T)
            for j in 1:nloc, i in 1:nloc
                acc +=
                    Wblock[i, j] * (convert(T, stp.ke0[i, j]) - convert(T, stm.ke0[i, j])) /
                    (2h)
            end
            g[dofs[l]] += st.px * acc
        end
    end
    return g
end

function _stability_design_and_adjoint_gradient(
    solver::NonlinearFEASolver{T},
    snapshot,
    design::AbstractVector,
    Wfull::AbstractMatrix{T},
) where {T}
    cell_dofs = solver.problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    nloc = size(cell_dofs, 1)
    penalty = snapshot.penalty
    xmin = snapshot.xmin
    grad = _zeros_vector(T, nel)
    for e in 1:nel
        dofs = @view cell_dofs[:, e]
        ue = T[snapshot.u[dofs[i]] for i in 1:nloc]
        st = TopOpt.FEA._nonlinear_element_state(
            solver, e, ue, design[e], T; penalty, xmin, need_tangent_design_factor=true
        )
        acc = zero(T)
        for j in 1:nloc, i in 1:nloc
            acc +=
                convert(T, Wfull[dofs[i], dofs[j]]) *
                convert(T, st.tangent_design_factor[i, j])
        end
        grad[e] = convert(T, st.dpx) * acc
    end
    gu = _stability_adjoint_rhs(solver, snapshot.u, design, Wfull)
    adj = _solve_snapshot_tangent(snapshot, gu; transpose_tangent=true)
    adjgrad = _zeros_vector(T, nel)
    _nonlinear_adjoint_design_gradient!(adjgrad, snapshot, adj)
    grad .+= adjgrad
    return grad
end

function _stability_lowrank_block(
    Vfull::AbstractMatrix{T}, coeffs::AbstractVector, dofs, nloc::Int
) where {T}
    modes = length(coeffs)
    Vblock = _zeros_matrix(T, nloc, modes)
    for k in 1:modes, i in 1:nloc
        Vblock[i, k] = convert(T, Vfull[dofs[i], k])
    end
    Wblock = _zeros_matrix(T, nloc, nloc)
    for k in 1:modes
        c = convert(T, coeffs[k])
        iszero(c) && continue
        for j in 1:nloc, i in 1:nloc
            Wblock[i, j] += c * Vblock[i, k] * Vblock[j, k]
        end
    end
    return Wblock
end

function _stability_adjoint_rhs(
    solver::NonlinearFEASolver,
    u_full::AbstractVector,
    design::AbstractVector,
    Vfull::AbstractMatrix{T},
    coeffs::AbstractVector,
) where {T}
    n = length(u_full)
    g = _zeros_vector(T, n)
    cell_dofs = solver.problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    penalty = getpenalty(solver)
    xmin = solver.xmin
    h = convert(T, cbrt(eps(Float64)))
    for e in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, e]
        Wblock = _stability_lowrank_block(Vfull, coeffs, dofs, nloc)
        any(x -> !iszero(x), Wblock) || continue
        ue = T[u_full[dofs[i]] for i in 1:nloc]
        st = TopOpt.FEA._nonlinear_element_state(solver, e, ue, design[e], T; penalty, xmin)
        for l in 1:nloc
            uep = copy(ue)
            uem = copy(ue)
            uep[l] += h
            uem[l] -= h
            stp = TopOpt.FEA._nonlinear_element_state(
                solver, e, uep, design[e], T; penalty, xmin
            )
            stm = TopOpt.FEA._nonlinear_element_state(
                solver, e, uem, design[e], T; penalty, xmin
            )
            acc = zero(T)
            for j in 1:nloc, i in 1:nloc
                acc +=
                    Wblock[i, j] * (convert(T, stp.ke0[i, j]) - convert(T, stm.ke0[i, j])) /
                    (2h)
            end
            g[dofs[l]] += st.px * acc
        end
    end
    return g
end

function _stability_design_and_adjoint_gradient(
    solver::NonlinearFEASolver{T},
    snapshot,
    design::AbstractVector,
    Vfull::AbstractMatrix{T},
    coeffs::AbstractVector,
) where {T}
    cell_dofs = solver.problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    nloc = size(cell_dofs, 1)
    penalty = snapshot.penalty
    xmin = snapshot.xmin
    grad = _zeros_vector(T, nel)
    for e in 1:nel
        dofs = @view cell_dofs[:, e]
        Wblock = _stability_lowrank_block(Vfull, coeffs, dofs, nloc)
        ue = T[snapshot.u[dofs[i]] for i in 1:nloc]
        st = TopOpt.FEA._nonlinear_element_state(
            solver, e, ue, design[e], T; penalty, xmin, need_tangent_design_factor=true
        )
        acc = zero(T)
        for j in 1:nloc, i in 1:nloc
            acc += Wblock[i, j] * convert(T, st.tangent_design_factor[i, j])
        end
        grad[e] = convert(T, st.dpx) * acc
    end
    gu = _stability_adjoint_rhs(solver, snapshot.u, design, Vfull, coeffs)
    adj = _solve_snapshot_tangent(snapshot, gu; transpose_tangent=true)
    adjgrad = _zeros_vector(T, nel)
    _nonlinear_adjoint_design_gradient!(adjgrad, snapshot, adj)
    grad .+= adjgrad
    return grad
end

function _mode_energy_fractions(
    solver::NonlinearFEASolver{T},
    design::AbstractVector,
    Vfull::AbstractMatrix{T},
    solid_threshold::T,
) where {T}
    m = size(Vfull, 2)
    cell_dofs = solver.problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    penalty = getpenalty(solver)
    xmin = solver.xmin
    total = _zeros_vector(T, m)
    solid = _zeros_vector(T, m)
    for e in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, e]
        Ke = solver.element_tangents[e]
        rho_e = convert(T, get_ρ(design[e], penalty, xmin))
        for i in 1:m
            vloc = T[Vfull[dofs[l], i] for l in 1:nloc]
            q = zero(T)
            for j in 1:nloc, l in 1:nloc
                q += vloc[l] * Ke[l, j] * vloc[j]
            end
            w = abs(q)
            total[i] += w
            if rho_e >= solid_threshold
                solid[i] += w
            end
        end
    end
    frac = _zeros_vector(T, m)
    for i in 1:m
        if total[i] > zero(T)
            frac[i] = solid[i] / total[i]
        end
    end
    return frac
end

function _validate_stability_options(
    modes,
    aggregate,
    margin,
    scale,
    ks_gamma,
    p_norm,
    pseudo_mass,
    pseudo_mass_exponent,
    mass_floor,
    load_factor,
    nfree,
)
    aggregate in (:min, :ks, :pnorm) || throw(
        ArgumentError(
            "stability aggregate must be :min, :ks, or :pnorm; got $(repr(aggregate))."
        ),
    )
    modes_int = if modes === :all
        nfree
    elseif modes isa Integer
        Int(modes)
    else
        throw(ArgumentError("modes must be :all or a positive integer; got $(repr(modes))."))
    end
    1 <= modes_int <= nfree || throw(
        ArgumentError(
            "stability modes must be :all or a positive integer in 1:$nfree; got $modes.",
        ),
    )
    isfinite(margin) || throw(ArgumentError("margin must be finite."))
    isfinite(scale) && scale > 0 ||
        throw(ArgumentError("scale must be positive and finite."))
    isfinite(ks_gamma) && ks_gamma > 0 ||
        throw(ArgumentError("ks_gamma must be positive and finite."))
    isfinite(p_norm) && p_norm > 0 ||
        throw(ArgumentError("p_norm must be positive and finite."))
    isfinite(pseudo_mass_exponent) && pseudo_mass_exponent > 0 ||
        throw(ArgumentError("pseudo_mass_exponent must be positive and finite."))
    isfinite(mass_floor) && mass_floor > 0 ||
        throw(ArgumentError("mass_floor must be positive and finite."))
    isfinite(load_factor) && !iszero(load_factor) ||
        throw(ArgumentError("load_factor must be finite and nonzero."))
    return modes_int
end

"""
    NonlinearStabilityFun(solver::NonlinearFEASolver; modes=1,
        aggregate=:ks, margin=0, scale=1, ks_gamma=20, p_norm=6,
        pseudo_mass=false, pseudo_mass_exponent=6, mass_floor=1e-12,
        load_factor=1, solid_threshold=0.5)

Differentiable nonlinear stability constraint evaluated at the converged
equilibrium `u*(x)` for the current design `x`. For the free-DOF tangent
stiffness `K_T(x, u*(x))` (or the generalized pseudo-mass eigenproblem
`K_T v = λ M v` when `pseudo_mass=true`), it returns the scalar violation

- `:min`: `margin - λ₁`,
- `:ks`: `scale * KS_γ(- (λᵢ - margin) / scale)` (a conservative smooth
  minimum-eigenvalue aggregate; with `modes=1` it equals `margin - λ₁`),
- `:pnorm`: the p-norm of positive eigenvalue violations
  `max(margin - λᵢ, 0)`.

A negative value means all included eigenvalues exceed the margin (with the
usual `log(modes)/γ` conservative bias for `:ks` when `modes>1`). The
`modes` argument selects the lowest eigenpairs; `:all` uses every free mode.

The analytic gradient uses the eigenvalue derivative
`dλᵢ/dx_e = vᵢᵀ(∂K_T/∂x_e + ∂K_T/∂u ∂u*/∂x_e)vᵢ` with the equilibrium
adjoint `K_Tᵀ λ_adj = Σ_i (∂C/∂λᵢ)(∂K_T/∂u)ᵀ vᵢ vᵢᵀ` and explicit design and
pseudo-mass terms. Repeated or nearly repeated lowest eigenvalues are
rejected for `:min`; use `:ks` so the spectral aggregate is differentiable
through a cluster. The formulation follows the nonlinear finite-strain
stability constraints of Dunning (2023) and Zhang, Khandelwal & Guo (2023).
"""
mutable struct NonlinearStabilityFun{T,Ts<:NonlinearFEASolver} <: AbstractFunction{T}
    solver::Ts
    modes::Int
    aggregate::Symbol
    margin::T
    scale::T
    ks_gamma::T
    p_norm::T
    pseudo_mass::Bool
    pseudo_mass_exponent::T
    mass_floor::T
    load_factor::T
    solid_threshold::T
    dof_elements::Vector{Vector{Int}}
    eigenvalues::Vector{T}
    eigenvectors::Matrix{T}
    solid_energy_fraction::Vector{T}
    grad::Vector{T}
    value::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearStabilityFun)
    return println(io, "TopOpt nonlinear stability function")
end
Utilities.getpenalty(f::NonlinearStabilityFun) = getpenalty(getsolver(f))
Utilities.getprevpenalty(f::NonlinearStabilityFun) = getprevpenalty(getsolver(f))
function Utilities.setpenalty!(f::NonlinearStabilityFun, p)
    return setpenalty!(getsolver(f), p)
end
Nonconvex.NonconvexCore.getdim(::NonlinearStabilityFun) = 1
getsolver(f::NonlinearStabilityFun) = f.solver

function NonlinearStabilityFun(
    solver::NonlinearFEASolver{T};
    modes=1,
    aggregate::Symbol=:ks,
    margin::Real=0.0,
    scale::Real=1.0,
    ks_gamma::Real=20.0,
    p_norm::Real=6.0,
    pseudo_mass::Bool=false,
    pseudo_mass_exponent::Real=6.0,
    mass_floor::Real=1e-12,
    load_factor::Real=1.0,
    solid_threshold::Real=0.5,
) where {T}
    dof_elements = _stability_dof_elements(solver.problem)
    modes_int = _validate_stability_options(
        modes,
        aggregate,
        margin,
        scale,
        ks_gamma,
        p_norm,
        pseudo_mass,
        pseudo_mass_exponent,
        mass_floor,
        load_factor,
        length(solver.free_dofs),
    )
    isfinite(solid_threshold) && 0 < solid_threshold <= 1 ||
        throw(ArgumentError("solid_threshold must lie in (0, 1]."))
    ncells = length(solver.vars)
    return NonlinearStabilityFun{T,typeof(solver)}(
        solver,
        modes_int,
        aggregate,
        convert(T, margin),
        convert(T, scale),
        convert(T, ks_gamma),
        convert(T, p_norm),
        pseudo_mass,
        convert(T, pseudo_mass_exponent),
        convert(T, mass_floor),
        convert(T, load_factor),
        convert(T, solid_threshold),
        dof_elements,
        _zeros_vector(T, modes_int),
        _zeros_matrix(T, length(solver.u), modes_int),
        _zeros_vector(T, modes_int),
        _zeros_vector(T, ncells),
        zero(T),
    )
end

function (fun::NonlinearStabilityFun{T})(x::PseudoDensities) where {T}
    solver = fun.solver
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "NonlinearStabilityFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    solver.vars .= x.x
    solve_nonlinear!(solver, fun.load_factor)
    snapshot = _snapshot_nonlinear_solver(solver)
    nfree = length(solver.free_dofs)
    ncompute = fun.aggregate === :min && nfree >= 2 ? max(fun.modes, 2) : fun.modes
    ncompute = min(ncompute, nfree)
    an = _stability_eigen_analysis(solver, snapshot, x.x, fun; ncompute=ncompute)
    fun.eigenvalues .= an.values
    fun.eigenvectors .= an.vectors
    fun.solid_energy_fraction .= _mode_energy_fractions(
        solver, x.x, an.vectors, fun.solid_threshold
    )
    grad = _stability_design_and_adjoint_gradient(
        solver, snapshot, x.x, an.vectors, an.coeffs
    )
    if fun.pseudo_mass
        mass_data = an.mass_data
        mass_data === nothing &&
            throw(ArgumentError("NonlinearStabilityFun: pseudo-mass data is missing."))
        grad .-= _pseudo_mass_design_gradient(
            solver, x.x, fun.dof_elements, mass_data.dmdrho, an.mass_weights, T
        )
    end
    fun.grad .= grad
    fun.value = convert(T, an.value)
    return fun.value
end

function (fun::NonlinearStabilityFun)(x::AbstractVector)
    @warn "A vector input was passed in to the nonlinear stability function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return fun(PseudoDensities(x))
end

function ChainRulesCore.rrule(fun::NonlinearStabilityFun{T}, x::PseudoDensities) where {T}
    out = fun(x)
    out_grad = copy(fun.grad)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), Tangent{typeof(x)}(; x=out_grad .* Δ)
    end
end

"""
    stability_diagnostics(solver::NonlinearFEASolver, x::PseudoDensities;
        modes=1, aggregate=:ks, margin=0, ...)

Compute nonlinear stability diagnostics for design `x`.

Return a named tuple with eigenvalues, full eigenvectors, solid-energy
fractions per mode, void-energy fractions, spurious-mode flags
(`solid_energy_fraction < 0.5`), the constraint value, and its gradient.
Additional keyword arguments are
forwarded to [`NonlinearStabilityFun`](@ref), including `pseudo_mass` and
`pseudo_mass_exponent` for low-density mode filtering.
"""
function stability_diagnostics(
    solver::NonlinearFEASolver,
    x::PseudoDensities;
    modes=1,
    aggregate::Symbol=:ks,
    margin::Real=0.0,
    scale::Real=1.0,
    ks_gamma::Real=20.0,
    p_norm::Real=6.0,
    pseudo_mass::Bool=false,
    pseudo_mass_exponent::Real=6.0,
    mass_floor::Real=1e-12,
    load_factor::Real=1.0,
    solid_threshold::Real=0.5,
)
    fun = NonlinearStabilityFun(
        solver;
        modes,
        aggregate,
        margin,
        scale,
        ks_gamma,
        p_norm,
        pseudo_mass,
        pseudo_mass_exponent,
        mass_floor,
        load_factor,
        solid_threshold,
    )
    value = fun(x)
    solid = copy(fun.solid_energy_fraction)
    void = one.(solid) .- solid
    return (
        value=value,
        eigenvalues=copy(fun.eigenvalues),
        eigenvectors=copy(fun.eigenvectors),
        solid_energy_fraction=solid,
        void_energy_fraction=void,
        is_spurious=solid .< 0.5,
        gradient=copy(fun.grad),
    )
end

"""
    SANDStabilityFun(solver::NonlinearFEASolver; modes=1, aggregate=:ks,
        margin=0, scale=1, ks_gamma=20, p_norm=6,
        pseudo_mass=false, pseudo_mass_exponent=6, mass_floor=1e-12,
        load_factor=1)

Differentiable nonlinear stability constraint in SAND form. Call as
`stability(u_free, x)` or `stability(x, u_free)` with the reduced state and
design; it evaluates the same eigenvalue aggregate as
[`NonlinearStabilityFun`](@ref) on the tangent from
[`NonlinearTangentFun`](@ref), without solving an inner equilibrium problem.
Its reverse rule differentiates through the eigenvalue formula and the
tangent-function rrule with respect to both `u_free` and `x`.
"""
mutable struct SANDStabilityFun{T,Ts<:NonlinearFEASolver,TT<:NonlinearTangentFun} <:
               AbstractFunction{T}
    solver::Ts
    tangent_fun::TT
    modes::Int
    aggregate::Symbol
    margin::T
    scale::T
    ks_gamma::T
    p_norm::T
    pseudo_mass::Bool
    pseudo_mass_exponent::T
    mass_floor::T
    load_factor::T
    dof_elements::Vector{Vector{Int}}
    eigenvalues::Vector{T}
    eigenvectors::Matrix{T}
    value::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::SANDStabilityFun)
    return println(io, "TopOpt SAND nonlinear stability function")
end
Nonconvex.NonconvexCore.getdim(::SANDStabilityFun) = 1

function SANDStabilityFun(
    solver::NonlinearFEASolver{T};
    modes=1,
    aggregate::Symbol=:ks,
    margin::Real=0.0,
    scale::Real=1.0,
    ks_gamma::Real=20.0,
    p_norm::Real=6.0,
    pseudo_mass::Bool=false,
    pseudo_mass_exponent::Real=6.0,
    mass_floor::Real=1e-12,
    load_factor::Real=1.0,
) where {T}
    dof_elements = _stability_dof_elements(solver.problem)
    nfree = length(solver.free_dofs)
    modes_int = _validate_stability_options(
        modes,
        aggregate,
        margin,
        scale,
        ks_gamma,
        p_norm,
        pseudo_mass,
        pseudo_mass_exponent,
        mass_floor,
        load_factor,
        nfree,
    )
    tf = NonlinearTangentFun(solver; reduced=true, load_factor=load_factor)
    return SANDStabilityFun{T,typeof(solver),typeof(tf)}(
        solver,
        tf,
        modes_int,
        aggregate,
        convert(T, margin),
        convert(T, scale),
        convert(T, ks_gamma),
        convert(T, p_norm),
        pseudo_mass,
        convert(T, pseudo_mass_exponent),
        convert(T, mass_floor),
        convert(T, load_factor),
        dof_elements,
        _zeros_vector(T, modes_int),
        _zeros_matrix(T, length(solver.u), modes_int),
        zero(T),
    )
end

function _sand_stability_data(sf::SANDStabilityFun{T}, u, x::PseudoDensities) where {T}
    solver = sf.solver
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "SANDStabilityFun: expected $ncells design variables, got $(length(x.x))."
        ),
    )
    free = solver.free_dofs
    nfree = length(free)
    K = Matrix(sf.tangent_fun(u, x))
    size(K) == (nfree, nfree) || throw(
        DimensionMismatch(
            "SANDStabilityFun: tangent has size $(size(K)); expected ($nfree, $nfree)."
        ),
    )
    mass_data = if sf.pseudo_mass
        _pseudo_mass_data(
            solver, x.x, sf.dof_elements, sf.pseudo_mass_exponent, sf.mass_floor, T
        )
    else
        nothing
    end
    Mfree = mass_data === nothing ? nothing : mass_data.mass[free]
    ncompute = sf.aggregate === :min && nfree >= 2 ? max(sf.modes, 2) : sf.modes
    ncompute = min(ncompute, nfree)
    allvals, allvecs = _smallest_eigenpairs(K, Mfree, ncompute)
    if sf.aggregate === :min && length(allvals) >= 2
        gap = allvals[2] - allvals[1]
        tol = max(one(T), abs(allvals[1])) * convert(T, 1e-7)
        gap > tol || throw(
            ArgumentError(
                "SANDStabilityFun: the lowest eigenvalue is repeated or within tolerance ($gap); use aggregate=:ks.",
            ),
        )
    end
    vals = allvals[1:(sf.modes)]
    vecs = allvecs[:, 1:(sf.modes)]
    value, coeffs = _stability_value_coefficients(sf, vals)
    Wfree = _zeros_matrix(T, nfree, nfree)
    for i in 1:(sf.modes)
        c = convert(T, coeffs[i])
        iszero(c) && continue
        v = @view vecs[:, i]
        for j in 1:nfree, l in 1:nfree
            Wfree[l, j] += c * v[l] * v[j]
        end
    end
    Zfull = _zeros_vector(T, length(solver.u))
    if mass_data !== nothing
        for i in 1:(sf.modes)
            c = convert(T, coeffs[i]) * convert(T, vals[i])
            iszero(c) && continue
            for (j, dof) in enumerate(free)
                Zfull[dof] += c * vecs[j, i]^2
            end
        end
    end
    Vfull = _zeros_matrix(T, length(solver.u), sf.modes)
    for i in 1:(sf.modes), (j, dof) in enumerate(free)
        Vfull[dof, i] = vecs[j, i]
    end
    return (
        value=value,
        K=K,
        values=vals,
        vectors=vecs,
        full_vectors=Vfull,
        Wfree=Wfree,
        Zfull=Zfull,
        mass_data=mass_data,
        coeffs=coeffs,
    )
end

function _store_sand_stability!(sf::SANDStabilityFun{T}, data) where {T}
    sf.eigenvalues .= data.values
    sf.eigenvectors .= data.full_vectors
    sf.value = convert(T, data.value)
    return sf.value
end

function (sf::SANDStabilityFun)(u, x::PseudoDensities)
    data = _sand_stability_data(sf, u, x)
    return _store_sand_stability!(sf, data)
end
function (sf::SANDStabilityFun)(x::PseudoDensities, u)
    return sf(u, x)
end
function (::SANDStabilityFun)(::PseudoDensities, ::PseudoDensities)
    return _two_pseudo_densities_error("SANDStabilityFun")
end

function ChainRulesCore.rrule(sf::SANDStabilityFun{T}, u, x::PseudoDensities) where {T}
    data = _sand_stability_data(sf, u, x)
    _store_sand_stability!(sf, data)
    ucopy = hasproperty(u, :u) ? copy(u.u) : copy(u)
    design = copy(x.x)
    _, tf_pb = ChainRulesCore.rrule(sf.tangent_fun, ucopy, PseudoDensities(design))
    return data.value,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent()
        ct = convert(T, Δ)
        inner = tf_pb(ct .* data.Wfree)
        gu = inner[2]
        gxT = inner[3]
        gx = gxT isa ChainRulesCore.Tangent ? collect(gxT.x) : collect(gxT)
        if sf.pseudo_mass
            mass_data = data.mass_data
            mass_data === nothing &&
                throw(ArgumentError("SANDStabilityFun: pseudo-mass data is missing."))
            mgrad = _pseudo_mass_design_gradient(
                sf.solver, design, sf.dof_elements, mass_data.dmdrho, data.Zfull, T
            )
            gx .-= mgrad
        end
        gu_out = hasproperty(u, :u) ? Tangent{typeof(u)}(; u=gu) : gu
        return NoTangent(), gu_out, Tangent{typeof(x)}(; x=gx)
    end
end

"""
    TangentStabilityFun(solver::NonlinearFEASolver; margin=0,
        reduced=true, equilibrium=false, load_factor=1,
        pseudo_mass=false, pseudo_mass_exponent=6, mass_floor=1e-12)

Matrix-valued tangent-stiffness stability constraint for SDP barriers and
mode diagnostics, returning `K_T - margin * I` (or `K_T - margin * M` with the
pseudo-mass diagonal matrix when `pseudo_mass=true`). With
`equilibrium=false` the function is in SAND form and is called as
`fun(u_free, x)` or `fun(x, u_free)`; it composes the differentiable tangent
from [`NonlinearTangentFun`](@ref). With `equilibrium=true` it is a NAND
function called as `fun(x)`, solves the nonlinear equilibrium, and
differentiates through the equilibrium adjoint. A matrix is positive
semidefinite exactly when the stability margin is satisfied; its minimum
eigenvalue equals the scalar constraint up to the chosen reduction.
"""
mutable struct TangentStabilityFun{T,Ts<:NonlinearFEASolver,TT<:NonlinearTangentFun} <:
               AbstractFunction{T}
    solver::Ts
    tangent_fun::TT
    margin::T
    reduced::Bool
    equilibrium::Bool
    load_factor::T
    pseudo_mass::Bool
    pseudo_mass_exponent::T
    mass_floor::T
    dof_elements::Vector{Vector{Int}}
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::TangentStabilityFun)
    return println(io, "TopOpt nonlinear tangent stability matrix function")
end

function TangentStabilityFun(
    solver::NonlinearFEASolver{T};
    margin::Real=0.0,
    reduced::Bool=true,
    equilibrium::Bool=false,
    load_factor::Real=1.0,
    pseudo_mass::Bool=false,
    pseudo_mass_exponent::Real=6.0,
    mass_floor::Real=1e-12,
) where {T}
    isfinite(margin) || throw(ArgumentError("margin must be finite."))
    isfinite(load_factor) && !iszero(load_factor) ||
        throw(ArgumentError("load_factor must be finite and nonzero."))
    isfinite(pseudo_mass_exponent) && pseudo_mass_exponent > 0 ||
        throw(ArgumentError("pseudo_mass_exponent must be positive and finite."))
    isfinite(mass_floor) && mass_floor > 0 ||
        throw(ArgumentError("mass_floor must be positive and finite."))
    tf = NonlinearTangentFun(solver; reduced=reduced, load_factor=load_factor)
    dof_elements = _stability_dof_elements(solver.problem)
    return TangentStabilityFun{T,typeof(solver),typeof(tf)}(
        solver,
        tf,
        convert(T, margin),
        reduced,
        equilibrium,
        convert(T, load_factor),
        pseudo_mass,
        convert(T, pseudo_mass_exponent),
        convert(T, mass_floor),
        dof_elements,
    )
end

function _tangent_stability_equilibrium_matrix(
    sf::TangentStabilityFun{T}, x::PseudoDensities
) where {T}
    solver = sf.solver
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "TangentStabilityFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    solver.vars .= x.x
    solve_nonlinear!(solver, sf.load_factor)
    snapshot = _snapshot_nonlinear_solver(solver)
    free = solver.free_dofs
    Kfull = Matrix(snapshot.tangent)
    K = sf.reduced ? Kfull[free, free] : Kfull
    mass_data = if sf.pseudo_mass
        _pseudo_mass_data(
            solver, x.x, sf.dof_elements, sf.pseudo_mass_exponent, sf.mass_floor, T
        )
    else
        nothing
    end
    Mdiag = if sf.pseudo_mass
        mass_data === nothing &&
            throw(ArgumentError("TangentStabilityFun: pseudo-mass data is missing."))
        sf.reduced ? mass_data.mass[free] : mass_data.mass
    else
        ones(T, size(K, 1))
    end
    out = K .- sf.margin .* Diagonal(Mdiag)
    return Matrix(out), snapshot, mass_data
end

function (sf::TangentStabilityFun)(x::PseudoDensities)
    sf.equilibrium || throw(
        ArgumentError(
            "TangentStabilityFun with equilibrium=false is in SAND form; call it with (u_free, x) or (x, u_free).",
        ),
    )
    out, _, _ = _tangent_stability_equilibrium_matrix(sf, x)
    return out
end

function ChainRulesCore.rrule(sf::TangentStabilityFun{T}, x::PseudoDensities) where {T}
    sf.equilibrium || throw(
        ArgumentError(
            "TangentStabilityFun with equilibrium=false is in SAND form; call it with (u_free, x) or (x, u_free).",
        ),
    )
    out, snapshot, mass_data = _tangent_stability_equilibrium_matrix(sf, x)
    free = sf.solver.free_dofs
    n = length(sf.solver.u)
    design = copy(x.x)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Δmat = Matrix(Δ)
        Tout = promote_type(T, eltype(design), eltype(Δmat))
        Wfull = _zeros_matrix(Tout, n, n)
        if sf.reduced
            size(Δmat) == (length(free), length(free)) || throw(
                DimensionMismatch(
                    "TangentStabilityFun rrule: cotangent has size $(size(Δmat)); expected ($(length(free)), $(length(free))).",
                ),
            )
            for (j, dj) in enumerate(free), (i, di) in enumerate(free)
                Wfull[di, dj] = convert(Tout, Δmat[i, j])
            end
        else
            size(Δmat) == (n, n) || throw(
                DimensionMismatch(
                    "TangentStabilityFun rrule: cotangent has size $(size(Δmat)); expected ($n, $n).",
                ),
            )
            for j in 1:n, i in 1:n
                Wfull[i, j] = convert(Tout, Δmat[i, j])
            end
        end
        grad = _stability_design_and_adjoint_gradient(sf.solver, snapshot, design, Wfull)
        if sf.pseudo_mass
            mass_data === nothing && throw(
                ArgumentError("TangentStabilityFun: pseudo-mass data is missing.")
            )
            Zfull = Tout[sf.margin * Wfull[d, d] for d in 1:n]
            mgrad = _pseudo_mass_design_gradient(
                sf.solver, design, sf.dof_elements, mass_data.dmdrho, Zfull, Tout
            )
            grad .-= mgrad
        end
        return NoTangent(), Tangent{typeof(x)}(; x=grad)
    end
end

function _tangent_stability_sand_matrix(
    sf::TangentStabilityFun{T}, u, x::PseudoDensities
) where {T}
    solver = sf.solver
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "TangentStabilityFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    K = Matrix(sf.tangent_fun(u, x))
    free = solver.free_dofs
    mass_data = if sf.pseudo_mass
        _pseudo_mass_data(
            solver, x.x, sf.dof_elements, sf.pseudo_mass_exponent, sf.mass_floor, T
        )
    else
        nothing
    end
    if sf.reduced
        Mdiag = if sf.pseudo_mass
            mass_data === nothing && throw(
                ArgumentError("TangentStabilityFun: pseudo-mass data is missing.")
            )
            mass_data.mass[free]
        else
            ones(T, length(free))
        end
        size(K) == (length(free), length(free)) || throw(
            DimensionMismatch(
                "TangentStabilityFun: tangent has size $(size(K)); expected ($(length(free)), $(length(free))).",
            ),
        )
    else
        Mdiag = if sf.pseudo_mass
            mass_data === nothing && throw(
                ArgumentError("TangentStabilityFun: pseudo-mass data is missing.")
            )
            mass_data.mass
        else
            ones(T, length(solver.u))
        end
        size(K) == (length(solver.u), length(solver.u)) || throw(
            DimensionMismatch(
                "TangentStabilityFun: tangent has size $(size(K)); expected ($(length(solver.u)), $(length(solver.u))).",
            ),
        )
    end
    return Matrix(K .- sf.margin .* Diagonal(Mdiag)), mass_data
end

function (sf::TangentStabilityFun)(u, x::PseudoDensities)
    sf.equilibrium && throw(
        ArgumentError(
            "TangentStabilityFun with equilibrium=true is a NAND function; call it with (x).",
        ),
    )
    out, _ = _tangent_stability_sand_matrix(sf, u, x)
    return out
end
function (sf::TangentStabilityFun)(x::PseudoDensities, u)
    return sf(u, x)
end
function (::TangentStabilityFun)(::PseudoDensities, ::PseudoDensities)
    return _two_pseudo_densities_error("TangentStabilityFun")
end

function ChainRulesCore.rrule(sf::TangentStabilityFun{T}, u, x::PseudoDensities) where {T}
    sf.equilibrium && throw(
        ArgumentError(
            "TangentStabilityFun with equilibrium=true is a NAND function; call it with (x).",
        ),
    )
    out, mass_data = _tangent_stability_sand_matrix(sf, u, x)
    ucopy = hasproperty(u, :u) ? copy(u.u) : copy(u)
    design = copy(x.x)
    _, tf_pb = ChainRulesCore.rrule(sf.tangent_fun, ucopy, PseudoDensities(design))
    free = sf.solver.free_dofs
    n = length(sf.solver.u)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent()
        Δmat = Matrix(Δ)
        Tout = promote_type(T, eltype(design), eltype(Δmat))
        inner = tf_pb(Δmat)
        gu = inner[2]
        gxT = inner[3]
        gx = gxT isa ChainRulesCore.Tangent ? collect(gxT.x) : collect(gxT)
        if sf.pseudo_mass
            mass_data === nothing && throw(
                ArgumentError("TangentStabilityFun: pseudo-mass data is missing.")
            )
            Zfull = _zeros_vector(Tout, n)
            if sf.reduced
                for (i, d) in enumerate(free)
                    Zfull[d] = sf.margin * convert(Tout, Δmat[i, i])
                end
            else
                for d in 1:n
                    Zfull[d] = sf.margin * convert(Tout, Δmat[d, d])
                end
            end
            mgrad = _pseudo_mass_design_gradient(
                sf.solver, design, sf.dof_elements, mass_data.dmdrho, Zfull, Tout
            )
            gx .-= mgrad
        end
        gu_out = hasproperty(u, :u) ? Tangent{typeof(u)}(; u=gu) : gu
        return NoTangent(), gu_out, Tangent{typeof(x)}(; x=gx)
    end
end

function _truss_member_aggregate(
    aggregate::Symbol, ratios::AbstractVector{T}, gamma, p, margin
) where {T}
    m = length(ratios)
    margin_t = convert(T, margin)
    if aggregate === :max
        imax = argmax(ratios)
        value = ratios[imax] - margin_t
        coeffs = _zeros_vector(T, m)
        coeffs[imax] = one(T)
        return value, coeffs
    elseif aggregate === :ks
        gamma_t = convert(T, gamma)
        maxr = maximum(ratios)
        exps = exp.(gamma_t .* (ratios .- maxr))
        S = sum(exps)
        KS = maxr + log(S) / gamma_t
        weights = exps ./ S
        return KS - margin_t, weights
    elseif aggregate === :pnorm
        p_t = convert(T, p)
        p_t > zero(T) || throw(ArgumentError("p_norm must be positive."))
        S = sum(r -> r^p_t, ratios)
        if iszero(S)
            return -margin_t, _zeros_vector(T, m)
        end
        normval = S^(inv(p_t))
        coeffs = T[
            ratios[i] > zero(T) ? (ratios[i] / normval)^(p_t - one(T)) : zero(T) for
            i in 1:m
        ]
        return normval - margin_t, coeffs
    else
        throw(
            ArgumentError(
                "truss member buckling aggregate must be :max, :ks, or :pnorm; got $(repr(aggregate)).",
            ),
        )
    end
end

"""
    TrussMemberBucklingFun(solver::NonlinearFEASolver;
        bending_stiffness=nothing, radius_of_gyration=nothing,
        effective_length_factor=1.0, aggregate=:ks, margin=1.0,
        ks_gamma=20, p_norm=6, load_factor=1)

Differentiable per-member Euler buckling constraint for a geometrically
nonlinear truss. At the converged equilibrium, for each pin-jointed bar `e` the
axial force is `N_e = ρ_e A_e P_axial(λ_e)` (negative in compression) and the
Euler capacity is

    N_cr,e = π² (E I)_e / (K_eff L₀,e)²,

where `bending_stiffness` supplies `(E I)_e` directly or
`radius_of_gyration` supplies `r_e` with `E I = E A r²`. The per-member
compression ratio `max(-N_e, 0)/N_cr,e` is aggregated with `:ks` (smooth
conservative maximum, default), `:max`, or `:pnorm`; the returned constraint is
`aggregate - margin`, so a feasibility check is `≤ 0`. The gradient uses the
member-force chain rule and the equilibrium adjoint. This is the local member
Euler-buckling counterpart to the global nodal tangent stability in
[`NonlinearStabilityFun`](@ref); see [Li2017](@cite) and the
Euler-column discussion in [Bathe1996](@cite) and [CookMalkusPlesha1989](@cite).
"""
mutable struct TrussMemberBucklingFun{T,Ts<:NonlinearFEASolver} <: AbstractFunction{T}
    solver::Ts
    effective_length_factor::T
    bending_stiffness::Vector{T}
    aggregate::Symbol
    margin::T
    ks_gamma::T
    p_norm::T
    load_factor::T
    axial_forces::Vector{T}
    capacities::Vector{T}
    ratios::Vector{T}
    grad::Vector{T}
    value::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::TrussMemberBucklingFun)
    return println(io, "TopOpt nonlinear truss member buckling function")
end
Utilities.getpenalty(f::TrussMemberBucklingFun) = getpenalty(getsolver(f))
Utilities.getprevpenalty(f::TrussMemberBucklingFun) = getprevpenalty(getsolver(f))
function Utilities.setpenalty!(f::TrussMemberBucklingFun, p)
    return setpenalty!(getsolver(f), p)
end
Nonconvex.NonconvexCore.getdim(::TrussMemberBucklingFun) = 1
getsolver(f::TrussMemberBucklingFun) = f.solver

function _truss_member_vector(value, nel::Int, name::AbstractString, ::Type{T}) where {T}
    vals = if value isa Real
        fill(convert(T, value), nel)
    elseif value isa AbstractVector
        length(value) == nel || throw(
            DimensionMismatch(
                "TrussMemberBucklingFun: $name has length $(length(value)); expected $nel.",
            ),
        )
        T[convert(T, v) for v in value]
    else
        throw(
            ArgumentError(
                "TrussMemberBucklingFun: $name must be a number or vector; got $(typeof(value)).",
            ),
        )
    end
    all(v -> isfinite(v) && v > zero(T), vals) || throw(
        ArgumentError("TrussMemberBucklingFun: $name entries must be positive and finite."),
    )
    return vals
end

function TrussMemberBucklingFun(
    solver::NonlinearFEASolver{T};
    bending_stiffness=nothing,
    radius_of_gyration=nothing,
    effective_length_factor::Real=1.0,
    aggregate::Symbol=:ks,
    margin::Real=1.0,
    ks_gamma::Real=20.0,
    p_norm::Real=6.0,
    load_factor::Real=1.0,
) where {T}
    solver.problem isa TrussProblem || throw(
        ArgumentError(
            "TrussMemberBucklingFun is only defined for TrussProblem; got $(typeof(solver.problem)).",
        ),
    )
    solver.strain_energy_interpolation === nothing || throw(
        ArgumentError(
            "TrussMemberBucklingFun does not yet support strain_energy_interpolation."
        ),
    )
    aggregate in (:max, :ks, :pnorm) || throw(
        ArgumentError(
            "truss member buckling aggregate must be :max, :ks, or :pnorm; got $(repr(aggregate)).",
        ),
    )
    k_eff = convert(T, effective_length_factor)
    isfinite(k_eff) && k_eff > zero(T) ||
        throw(ArgumentError("effective_length_factor must be positive and finite."))
    isfinite(margin) || throw(ArgumentError("margin must be finite."))
    isfinite(ks_gamma) && ks_gamma > 0 ||
        throw(ArgumentError("ks_gamma must be positive and finite."))
    isfinite(p_norm) && p_norm > 0 ||
        throw(ArgumentError("p_norm must be positive and finite."))
    isfinite(load_factor) && !iszero(load_factor) ||
        throw(ArgumentError("load_factor must be finite and nonzero."))
    nel = length(solver.vars)
    if bending_stiffness !== nothing && radius_of_gyration !== nothing
        throw(
            ArgumentError(
                "TrussMemberBucklingFun: supply either bending_stiffness (EI) or radius_of_gyration, not both.",
            ),
        )
    end
    EI = if bending_stiffness !== nothing
        _truss_member_vector(bending_stiffness, nel, "bending_stiffness", T)
    elseif radius_of_gyration !== nothing
        r = _truss_member_vector(radius_of_gyration, nel, "radius_of_gyration", T)
        Es = TopOptProblems.getE(solver.problem)
        As = TopOpt.TrussTopOptProblems.getA(solver.problem)
        T[convert(T, Es[e]) * convert(T, As[e]) * r[e]^2 for e in 1:nel]
    else
        throw(
            ArgumentError(
                "TrussMemberBucklingFun requires bending_stiffness (EI) or radius_of_gyration to define Euler member capacities.",
            ),
        )
    end
    return TrussMemberBucklingFun{T,typeof(solver)}(
        solver,
        k_eff,
        EI,
        aggregate,
        convert(T, margin),
        convert(T, ks_gamma),
        convert(T, p_norm),
        convert(T, load_factor),
        _zeros_vector(T, nel),
        _zeros_vector(T, nel),
        _zeros_vector(T, nel),
        _zeros_vector(T, nel),
        zero(T),
    )
end

function (fun::TrussMemberBucklingFun{T})(x::PseudoDensities) where {T}
    solver = fun.solver
    problem = solver.problem
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "TrussMemberBucklingFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    solver.vars .= x.x
    solve_nonlinear!(solver, fun.load_factor)
    snapshot = _snapshot_nonlinear_solver(solver)
    cell_dofs = problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    xdim = TopOptProblems.getdim(problem)
    grid = problem.ch.dh.grid
    penalty = getpenalty(solver)
    xmin = solver.xmin
    Tout = promote_type(T, eltype(x.x))
    axial = _zeros_vector(Tout, ncells)
    caps = _zeros_vector(Tout, ncells)
    ratios = _zeros_vector(Tout, ncells)
    stretch_all = _zeros_vector(Tout, ncells)
    L0_all = _zeros_vector(Tout, ncells)
    nvec_all = _zeros_matrix(Tout, xdim, ncells)
    P_all = _zeros_vector(Tout, ncells)
    Pprime_all = _zeros_vector(Tout, ncells)
    A_all = _zeros_vector(Tout, ncells)
    px_all = _zeros_vector(Tout, ncells)
    for e in 1:ncells
        dofs = @view cell_dofs[:, e]
        nodes = grid.cells[e].nodes
        X1 = grid.nodes[nodes[1]].x
        X2 = grid.nodes[nodes[2]].x
        L0 = norm(Tout[X2[c] - X1[c] for c in 1:xdim])
        L0 > zero(Tout) || throw(
            ArgumentError("TrussMemberBucklingFun: bar $e has zero reference length.")
        )
        x1 = Tout[convert(Tout, X1[c]) + snapshot.u[dofs[c]] for c in 1:xdim]
        x2 = Tout[convert(Tout, X2[c]) + snapshot.u[dofs[xdim + c]] for c in 1:xdim]
        lvec = x2 .- x1
        l = norm(lvec)
        l > zero(Tout) ||
            throw(ArgumentError("TrussMemberBucklingFun: bar $e has zero current length."))
        stretch = l / L0
        nvec = lvec ./ l
        model_e = TopOpt.FEA._model_for_element(problem, solver.model, e)
        Pa = TopOptProblems.truss_axial_force_scalar(model_e, stretch)
        Pp = TopOptProblems.truss_axial_tangent_scalar(model_e, stretch)
        A0 = convert(Tout, TopOpt.TrussTopOptProblems.getA(problem)[e])
        px = convert(Tout, get_ρ(x.x[e], penalty, xmin))
        Ne = px * A0 * Pa
        cap =
            π^2 * convert(Tout, fun.bending_stiffness[e]) /
            (convert(Tout, fun.effective_length_factor) * L0)^2
        axial[e] = convert(Tout, Ne)
        caps[e] = cap
        ratios[e] = max(-Ne, zero(Tout)) / cap
        stretch_all[e] = stretch
        L0_all[e] = L0
        nvec_all[:, e] .= nvec
        P_all[e] = Pa
        Pprime_all[e] = Pp
        A_all[e] = A0
        px_all[e] = px
    end
    value, coeffs = _truss_member_aggregate(
        fun.aggregate, ratios, fun.ks_gamma, fun.p_norm, fun.margin
    )
    fun.axial_forces .= axial
    fun.capacities .= caps
    fun.ratios .= ratios
    fun.value = convert(T, value)
    gu = _zeros_vector(Tout, length(snapshot.u))
    grad = _zeros_vector(Tout, ncells)
    for e in 1:ncells
        c = convert(Tout, coeffs[e])
        iszero(c) && continue
        Ne = axial[e]
        Ne < zero(Tout) || continue
        dCdN = -c / caps[e]
        _, dpx = get_ρ_dρ(x.x[e], penalty, xmin)
        # Direct design derivative of N_e = ρ_e A_e P_axial(λ_e).
        grad[e] += dCdN * A_all[e] * P_all[e] * convert(Tout, dpx)
        # State derivative through stretch λ_e.
        dofs = @view cell_dofs[:, e]
        coef_u = dCdN * A_all[e] * Pprime_all[e] * px_all[e] / L0_all[e]
        for cidx in 1:xdim
            gu[dofs[cidx]] += coef_u * (-nvec_all[cidx, e])
            gu[dofs[xdim + cidx]] += coef_u * nvec_all[cidx, e]
        end
    end
    adj = _solve_snapshot_tangent(snapshot, gu; transpose_tangent=true)
    adjgrad = _zeros_vector(Tout, ncells)
    _nonlinear_adjoint_design_gradient!(adjgrad, snapshot, adj)
    grad .+= adjgrad
    fun.grad .= grad
    return fun.value
end

function (fun::TrussMemberBucklingFun)(x::AbstractVector)
    @warn "A vector input was passed in to the truss member buckling function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return fun(PseudoDensities(x))
end

function ChainRulesCore.rrule(fun::TrussMemberBucklingFun{T}, x::PseudoDensities) where {T}
    out = fun(x)
    out_grad = copy(fun.grad)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), Tangent{typeof(x)}(; x=out_grad .* Δ)
    end
end

"""
    NonlinearCriticalLoadResult

Result of [`nonlinear_critical_load`](@ref): estimated critical load factor
(midpoint of the final bracket), lower/upper bracket bounds, stable lower-branch
displacement, smallest free-DOF tangent eigenvalue at the lower bound, total
Newton iterations, and convergence flag.
"""
struct NonlinearCriticalLoadResult{T}
    load_factor::T
    load_factor_lower::T
    load_factor_upper::T
    u::Vector{T}
    eigenvalue::T
    iterations::Int
    converged::Bool
end

function _critical_trial(
    solver::NonlinearFEASolver,
    u_start,
    λ_start,
    λ_try,
    newton_tol,
    newton_maxiter;
    tangent_tol,
)
    free = solver.free_dofs
    try
        u_new, _, K, iters, _ = TopOpt.FEA._newton_solve_step!(
            solver, u_start, λ_try; newton_tol=newton_tol, newton_maxiter=newton_maxiter
        )
        Kff = Matrix(K[free, free])
        all(isfinite, Kff) || return (false, u_start, zero(eltype(u_start)), iters, 0.0)
        eig = minimum(eigvals(Symmetric(Kff)))
        return (isfinite(eig) && eig > tangent_tol, u_new, eig, iters, 0.0)
    catch err
        if err isa TopOpt.FEA._NonlinearStepFailure || err isa ArgumentError
            return (false, u_start, zero(eltype(u_start)), 0, 0.0)
        end
        rethrow()
    end
end

"""
    nonlinear_critical_load(solver::NonlinearFEASolver; initial_step=0.1,
        min_step=1e-4, tol=1e-4, max_bisections=30, max_steps=500,
        max_load_factor=nothing, tangent_tol=0.0,
        newton_tol=solver.newton_tol, newton_maxiter=solver.newton_maxiter)

Estimate the first nonlinear critical load factor.

Trace the nonlinear equilibrium path in load factor `λ` from zero using Newton
continuation and detect the first limit point or bifurcation where the free-DOF
consistent tangent loses positive definiteness. The routine starts with
`initial_step`, halves failed load increments down to `min_step`, and bisects
the final bracket to relative tolerance `tol`. The returned
[`NonlinearCriticalLoadResult`](@ref) reports the bracketing load factors and
the smallest tangent eigenvalue at the stable lower bound. The solver is left
at the nearest accepted stable state. This follows the critical-load and
path-following viewpoint in Dunning (2023) and Zhang, Khandelwal & Guo (2023).
"""
function nonlinear_critical_load(
    solver::NonlinearFEASolver{T};
    initial_step::Real=0.1,
    min_step::Real=1e-4,
    tol::Real=1e-4,
    max_bisections::Integer=30,
    max_steps::Integer=500,
    max_load_factor=nothing,
    tangent_tol::Real=0.0,
    newton_tol=solver.newton_tol,
    newton_maxiter::Integer=solver.newton_maxiter,
) where {T}
    Δ = convert(T, initial_step)
    min_step_t = convert(T, min_step)
    tol_t = convert(T, tol)
    tangent_tol_t = convert(T, tangent_tol)
    Δ > zero(T) || throw(ArgumentError("initial_step must be positive."))
    min_step_t > zero(T) || throw(ArgumentError("min_step must be positive."))
    tol_t > zero(T) || throw(ArgumentError("tol must be positive."))
    max_bisections >= 0 || throw(ArgumentError("max_bisections must be nonnegative."))
    max_steps >= 1 || throw(ArgumentError("max_steps must be positive."))
    n = length(solver.u)
    u = _zeros_vector(T, n)
    λ = zero(T)
    eig = zero(T)
    free = solver.free_dofs
    try
        u0, _, K0, _, _ = TopOpt.FEA._newton_solve_step!(
            solver, u, zero(T); newton_tol=newton_tol, newton_maxiter=newton_maxiter
        )
        u = u0
        K0ff = Matrix(K0[free, free])
        eig = minimum(eigvals(Symmetric(K0ff)))
        eig > tangent_tol_t || throw(
            ArgumentError(
                "nonlinear_critical_load: the reference tangent at λ=0 is not positive definite (smallest eigenvalue $eig).",
            ),
        )
    catch err
        err isa TopOpt.FEA._NonlinearStepFailure && throw(
            ArgumentError(
                "nonlinear_critical_load: failed to solve λ=0 equilibrium: $(err.message)",
            ),
        )
        rethrow()
    end
    total_iters = 0
    steps = 0
    cutbacks = 0
    step_cap = convert(T, initial_step)
    max_factor = max_load_factor === nothing ? nothing : convert(T, max_load_factor)
    λ_hi = zero(T)
    while steps < max_steps
        λ_try = λ + Δ
        if max_factor !== nothing && λ_try > max_factor
            throw(
                ArgumentError(
                    "nonlinear_critical_load: no critical point found before max_load_factor=$max_factor; λ=$λ still has positive tangent.",
                ),
            )
        end
        steps += 1
        stable, u_new, eig_new, iters, _ = _critical_trial(
            solver, u, λ, λ_try, newton_tol, newton_maxiter; tangent_tol=tangent_tol_t
        )
        if stable
            u = copy(u_new)
            λ = λ_try
            eig = eig_new
            total_iters += iters
            cutbacks = 0
            Δ = min(Δ * convert(T, 1.15), step_cap)
        else
            if Δ > min_step_t
                Δ = max(Δ / 2, min_step_t)
                cutbacks += 1
                continue
            end
            λ_hi = λ_try
            for _ in 1:max_bisections
                mid = (λ + λ_hi) / 2
                stable_mid, u_mid, eig_mid, iters_mid, _ = _critical_trial(
                    solver, u, λ, mid, newton_tol, newton_maxiter; tangent_tol=tangent_tol_t
                )
                if stable_mid
                    u = copy(u_mid)
                    λ = mid
                    eig = eig_mid
                    total_iters += iters_mid
                else
                    λ_hi = mid
                end
                abs(λ_hi - λ) <= tol_t * max(one(T), abs(λ_hi)) && break
            end
            # Restore the solver to the accepted stable lower state.
            try
                u_final, _, _, iters_final, _ = TopOpt.FEA._newton_solve_step!(
                    solver, u, λ; newton_tol=newton_tol, newton_maxiter=newton_maxiter
                )
                copyto!(solver.u, u_final)
                solver.load_factor = λ
                solver.converged = true
                total_iters += iters_final
            catch
                copyto!(solver.u, u)
            end
            return NonlinearCriticalLoadResult{T}(
                (λ + λ_hi) / 2, λ, λ_hi, copy(u), eig, total_iters, true
            )
        end
    end
    return throw(
        ArgumentError(
            "nonlinear_critical_load: reached max_steps=$max_steps without detecting a critical point; raise max_load_factor/max_steps or adjust initial_step.",
        ),
    )
end

"""
    NonlinearCriticalLoadFun(solver::NonlinearFEASolver; required_factor=1.0,
        initial_step=0.1, min_step=1e-4, tol=1e-4, max_bisections=30,
        max_steps=500, max_load_factor=nothing, tangent_tol=0.0,
        newton_tol=solver.newton_tol, newton_maxiter=solver.newton_maxiter)

Differentiable scalar constraint requiring the nonlinear critical load factor
to satisfy `λ_cr(x) >= required_factor`. It evaluates
[`nonlinear_critical_load`](@ref) and returns
`required_factor - λ_cr(x)` (nonpositive when feasible). The reverse rule uses
the fold sensitivity at the lower stable bracket state,

    dλ_cr/dx_e = - φᵀ (∂R/∂x_e) / (φᵀ ∂R/∂λ),

where `φ` is the lowest tangent eigenvector and `∂R/∂λ = -f_ext`; it follows
the critical-load constraint workflow of Dunning (2023). For a bifurcation
rather than a limit point, interpret the lowest-mode derivative as the
bifurcation sensitivity and verify the mode with `stability_diagnostics`.
"""
mutable struct NonlinearCriticalLoadFun{T,Ts<:NonlinearFEASolver} <: AbstractFunction{T}
    solver::Ts
    required_factor::T
    critical_kwargs::NamedTuple
    critical_load::T
    eigenvalue::T
    iterations::Int
    grad::Vector{T}
    value::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearCriticalLoadFun)
    return println(io, "TopOpt nonlinear critical-load constraint function")
end
Utilities.getpenalty(f::NonlinearCriticalLoadFun) = getpenalty(getsolver(f))
Utilities.getprevpenalty(f::NonlinearCriticalLoadFun) = getprevpenalty(getsolver(f))
function Utilities.setpenalty!(f::NonlinearCriticalLoadFun, p)
    return setpenalty!(getsolver(f), p)
end
Nonconvex.NonconvexCore.getdim(::NonlinearCriticalLoadFun) = 1
getsolver(f::NonlinearCriticalLoadFun) = f.solver

function NonlinearCriticalLoadFun(
    solver::NonlinearFEASolver{T};
    required_factor::Real=1.0,
    initial_step::Real=0.1,
    min_step::Real=1e-4,
    tol::Real=1e-4,
    max_bisections::Integer=30,
    max_steps::Integer=500,
    max_load_factor=nothing,
    tangent_tol::Real=0.0,
    newton_tol=solver.newton_tol,
    newton_maxiter::Integer=solver.newton_maxiter,
) where {T}
    isfinite(required_factor) || throw(ArgumentError("required_factor must be finite."))
    kwargs = (
        initial_step=initial_step,
        min_step=min_step,
        tol=tol,
        max_bisections=max_bisections,
        max_steps=max_steps,
        max_load_factor=max_load_factor,
        tangent_tol=tangent_tol,
        newton_tol=newton_tol,
        newton_maxiter=newton_maxiter,
    )
    ncells = length(solver.vars)
    return NonlinearCriticalLoadFun{T,typeof(solver)}(
        solver,
        convert(T, required_factor),
        kwargs,
        zero(T),
        zero(T),
        0,
        _zeros_vector(T, ncells),
        zero(T),
    )
end

function _critical_load_analytic_gradient(
    solver::NonlinearFEASolver{T}, res::NonlinearCriticalLoadResult, x::PseudoDensities
) where {T}
    snapshot = _snapshot_nonlinear_solver(solver)
    free = snapshot.free_dofs
    nfree = length(free)
    nfree >= 1 || throw(
        ArgumentError(
            "NonlinearCriticalLoadFun: critical-load sensitivity requires free DOFs."
        ),
    )
    _, vecs = _smallest_eigenpairs(snapshot.tangent[free, free], nothing, 1)
    phi = _zeros_vector(T, length(snapshot.u))
    for (j, dof) in enumerate(free)
        phi[dof] = convert(T, vecs[j, 1])
    end
    denom = -dot(phi, snapshot.external_load)
    fscale = max(one(T), norm(snapshot.external_load))
    abs(denom) > fscale * eps(T) * convert(T, 100) || throw(
        ArgumentError(
            "NonlinearCriticalLoadFun: critical-load sensitivity denominator φᵀ ∂R/∂λ is zero or below roundoff ($denom).",
        ),
    )
    design = snapshot.vars
    cell_dofs = snapshot.cell_dofs
    penalty = snapshot.penalty
    xmin = snapshot.xmin
    λ = convert(T, res.load_factor)
    grad = _zeros_vector(T, length(x.x))
    for e in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, e]
        _, dpx = get_ρ_dρ(design[e], penalty, xmin)
        dpx_t = convert(T, dpx)
        r0 = snapshot.element_residual_design_factors[e]
        body = snapshot.body_loads[e]
        acc = zero(T)
        for l in axes(dofs, 1)
            d = dofs[l]
            eff = convert(T, r0[l]) - λ * convert(T, body[l])
            acc += phi[d] * dpx_t * eff
        end
        grad[e] = acc / denom
    end
    return grad
end

function (fun::NonlinearCriticalLoadFun{T})(x::PseudoDensities) where {T}
    solver = fun.solver
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "NonlinearCriticalLoadFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    solver.vars .= x.x
    res = nonlinear_critical_load(solver; fun.critical_kwargs...)
    fun.critical_load = convert(T, res.load_factor)
    fun.eigenvalue = convert(T, res.eigenvalue)
    fun.iterations = res.iterations
    fun.value = convert(T, fun.required_factor) - fun.critical_load
    fun.grad .= _critical_load_analytic_gradient(solver, res, x)
    return fun.value
end

function (fun::NonlinearCriticalLoadFun)(x::AbstractVector)
    @warn "A vector input was passed in to the nonlinear critical-load function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return fun(PseudoDensities(x))
end

function ChainRulesCore.rrule(
    fun::NonlinearCriticalLoadFun{T}, x::PseudoDensities
) where {T}
    out = fun(x)
    grad = copy(fun.grad)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), Tangent{typeof(x)}(; x=grad .* Δ)
    end
end
