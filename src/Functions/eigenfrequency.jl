"""
    EigenfrequencyFun(solver::AbstractFEASolver; mode::Integer=1,
        mass_penalty=nothing, mass_density=1, quantity::Symbol=:angular_frequency)

Differentiable eigenfrequency objective for linear-elasticity problems.
For the design densities `x`, the function assembles the reduced stiffness and
consistent mass matrices on the free DOFs,

    Kff(x) = Σ_e ρK(x_e) K0_e,    Mff(x) = Σ_e ρM(x_e) M0_e,

with `ρK(x_e) = get_ρ(x_e, getpenalty(solver), solver.xmin)` and
`ρM(x_e) = get_ρ(x_e, mass_penalty, solver.xmin)`, and solves the generalized
symmetric eigenproblem `Kff φ = λ Mff φ`. The selected mode shape is normalized
so `φᵀ Mff φ = 1`. The returned scalar is selected by `quantity`:

- `:eigenvalue`: `λ`,
- `:angular_frequency` (default): `sqrt(λ)`,
- `:frequency`: `sqrt(λ) / (2π)`.

`mode` is the 1-based eigenmode index in ascending eigenvalue order.
`mass_penalty` defaults to `LinearPenaltyFun{eltype(solver.vars)}()`, and
`mass_density` is a positive finite base mass density passed to
`element_mass_matrices`. Only homogeneous Dirichlet boundary conditions are
supported, matching the closed-form eigenvalue gradient.

The analytic gradient propagated through a `ChainRulesCore.rrule` is

    dλ/dx_e = dρK/dx_e * (φ_eᵀ K0_e φ_e) - λ * dρM/dx_e * (φ_eᵀ M0_e φ_e),

where the local mode shape `φ_e` is zero on prescribed local DOFs, chained
through the derivative of the requested quantity with respect to `λ`.

Inspired by openCFS's eigenfrequency optimization.
"""
mutable struct EigenfrequencyFun{
    T,
    TS<:AbstractFEASolver,
    TQ<:AbstractPenalty,
    TM<:AbstractVector{<:AbstractMatrix},
    TG<:AbstractVector{T},
} <: AbstractFunction{T}
    solver::TS
    mass_penalty::TQ
    mass_density::T
    mode::Int
    quantity::Symbol
    Mes0::TM
    grad::TG
    eigenvector::TG
    eigenvalue::T
    free_dofs::Vector{Int}
    free_map::Vector{Int}
end

Utilities.getpenalty(o::EigenfrequencyFun) = getpenalty(getsolver(o))
Utilities.setpenalty!(o::EigenfrequencyFun, p) = setpenalty!(getsolver(o), p)
getsolver(o::EigenfrequencyFun) = o.solver
Nonconvex.NonconvexCore.getdim(::EigenfrequencyFun) = 1

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::EigenfrequencyFun)
    return println(io, "TopOpt eigenfrequency function")
end

function EigenfrequencyFun(
    solver::AbstractFEASolver;
    mode::Integer=1,
    mass_penalty=nothing,
    mass_density=1,
    quantity::Symbol=:angular_frequency,
)
    solver.problem isa StiffnessTopOptProblem || throw(
        ArgumentError(
            "EigenfrequencyFun can only be used with StiffnessTopOptProblem (structural mechanics). Got $(typeof(solver.problem))",
        ),
    )
    problem = solver.problem
    ch = problem.ch
    if any(x -> !iszero(x), ch.inhomogeneities)
        throw(
            ArgumentError(
                "EigenfrequencyFun assumes homogeneous Dirichlet BCs (prescribed displacement = 0), " *
                "but this problem has nonzero prescribed displacements. The closed-form " *
                "eigenfrequency gradient is only valid with zero prescribed displacements; " *
                "use a modified problem with homogeneous Dirichlet BCs.",
            ),
        )
    end
    mode >= 1 || throw(
        ArgumentError(
            "EigenfrequencyFun: mode must be a positive integer (>= 1), got $mode."
        ),
    )
    quantity in (:eigenvalue, :angular_frequency, :frequency) || throw(
        ArgumentError(
            "EigenfrequencyFun: quantity must be :eigenvalue, :angular_frequency, or :frequency; got $(repr(quantity)).",
        ),
    )
    mass_penalty === nothing && (mass_penalty = LinearPenaltyFun{eltype(solver.vars)}())
    mass_penalty isa AbstractPenalty || throw(
        ArgumentError(
            "EigenfrequencyFun: mass_penalty must be an AbstractPenalty or nothing, got $(typeof(mass_penalty)).",
        ),
    )
    mass_density isa Real || throw(
        ArgumentError(
            "EigenfrequencyFun: mass_density must be a positive finite real number, got $(typeof(mass_density)).",
        ),
    )
    isfinite(mass_density) && mass_density > 0 || throw(
        ArgumentError(
            "EigenfrequencyFun: mass_density must be positive and finite; got $mass_density.",
        ),
    )

    T = eltype(solver.vars)
    mass_density_t = convert(T, mass_density)
    isfinite(mass_density_t) && mass_density_t > 0 || throw(
        ArgumentError(
            "EigenfrequencyFun: mass_density must be positive and finite after conversion to $T; got $mass_density.",
        ),
    )
    Mes0 = element_mass_matrices(problem; density=mass_density_t)
    nel = length(solver.vars)
    length(Mes0) == nel || throw(
        DimensionMismatch(
            "EigenfrequencyFun: element_mass_matrices returned $(length(Mes0)) matrices for $nel design variables.",
        ),
    )

    dh = getdh(problem)
    ntotal = ndofs(dh)
    free_dofs = setdiff(1:ntotal, ch.prescribed_dofs)
    free_map = zeros(Int, ntotal)
    for (j, dof) in enumerate(free_dofs)
        free_map[dof] = j
    end

    grad = zeros(T, nel)
    eigenvector = zeros(T, ntotal)
    mode_int = Int(mode)
    return EigenfrequencyFun(
        solver,
        mass_penalty,
        mass_density_t,
        mode_int,
        quantity,
        Mes0,
        grad,
        eigenvector,
        zero(T),
        free_dofs,
        free_map,
    )
end

function (o::EigenfrequencyFun)(x::AbstractVector)
    @warn "A vector input was passed in to the eigenfrequency function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return o(PseudoDensities(x))
end

function _eigenfrequency_quantity(λ, quantity::Symbol)
    if quantity === :eigenvalue
        return λ
    elseif quantity === :angular_frequency
        return sqrt(λ)
    elseif quantity === :frequency
        return sqrt(λ) / convert(typeof(λ), 2π)
    else
        throw(
            ArgumentError(
                "EigenfrequencyFun: quantity must be :eigenvalue, :angular_frequency, or :frequency; got $(repr(quantity)).",
            ),
        )
    end
end

function _eigenfrequency_quantity_derivative(λ, quantity::Symbol)
    if quantity === :eigenvalue
        return one(λ)
    elseif quantity === :angular_frequency
        return inv(2 * sqrt(λ))
    elseif quantity === :frequency
        return inv(2 * convert(typeof(λ), 2π) * sqrt(λ))
    else
        throw(
            ArgumentError(
                "EigenfrequencyFun: quantity must be :eigenvalue, :angular_frequency, or :frequency; got $(repr(quantity)).",
            ),
        )
    end
end

function _eigenfrequency_quadratic_form(A, v)
    T = promote_type(eltype(A), eltype(v))
    s = zero(T)
    for j in axes(A, 2), i in axes(A, 1)
        s += A[i, j] * v[i] * v[j]
    end
    return s
end

function (o::EigenfrequencyFun{T})(x::PseudoDensities) where {T}
    solver = getsolver(o)
    elementinfo = solver.elementinfo
    cell_dofs = elementinfo.metadata.cell_dofs
    nel = length(solver.vars)
    length(x.x) == nel || throw(
        DimensionMismatch(
            "EigenfrequencyFun: expected $nel design variables, got $(length(x.x))."
        ),
    )

    free_dofs = o.free_dofs
    nfree = length(free_dofs)
    o.mode <= nfree || throw(
        ArgumentError(
            "EigenfrequencyFun: requested mode $(o.mode) exceeds the number of free DOFs ($nfree).",
        ),
    )

    Kes = elementinfo.Kes
    Mes0 = o.Mes0
    length(Mes0) == nel || throw(
        DimensionMismatch(
            "EigenfrequencyFun: element_mass_matrices returned $(length(Mes0)) matrices for $nel design variables.",
        ),
    )
    length(Kes) == nel || throw(
        DimensionMismatch(
            "EigenfrequencyFun: element stiffness array has $(length(Kes)) matrices for $nel design variables.",
        ),
    )
    size(cell_dofs, 2) == nel || throw(
        DimensionMismatch(
            "EigenfrequencyFun: cell_dofs has $(size(cell_dofs, 2)) cells but the solver has $nel design variables.",
        ),
    )

    penalty = getpenalty(solver)
    xmin = solver.xmin
    mass_penalty = o.mass_penalty
    free_map = o.free_map
    local_size = size(cell_dofs, 1)

    Kff = Matrix{T}(undef, nfree, nfree)
    Mff = Matrix{T}(undef, nfree, nfree)
    fill!(Kff, zero(T))
    fill!(Mff, zero(T))
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        Me = Mes0[i]
        size(Ke) == (local_size, local_size) || throw(
            DimensionMismatch(
                "EigenfrequencyFun: element $i stiffness matrix has size $(size(Ke)); expected ($local_size, $local_size).",
            ),
        )
        size(Me) == (local_size, local_size) || throw(
            DimensionMismatch(
                "EigenfrequencyFun: element $i mass matrix has size $(size(Me)); expected ($local_size, $local_size).",
            ),
        )
        xe = x.x[i]
        ρK = convert(T, get_ρ(xe, penalty, xmin))
        ρM = convert(T, get_ρ(xe, mass_penalty, xmin))
        for b in axes(cell_dofs, 1)
            cb = free_map[cell_dofs[b, i]]
            cb == 0 && continue
            for a in axes(cell_dofs, 1)
                ra = free_map[cell_dofs[a, i]]
                ra == 0 && continue
                Kff[ra, cb] += ρK * convert(T, Ke[a, b])
                Mff[ra, cb] += ρM * convert(T, Me[a, b])
            end
        end
    end

    fact = cholesky(Symmetric(Mff); check=false)
    issuccess(fact) || throw(
        ArgumentError(
            "EigenfrequencyFun: reduced global mass matrix is not symmetric positive definite; check that mass_penalty and mass_density yield positive mass on every free DOF.",
        ),
    )

    L = fact.L
    Kt = L \ (Kff / L')
    Kt_sym = Symmetric((Kt .+ transpose(Kt)) ./ 2)
    eig = eigen(Kt_sym)
    perm = sortperm(eig.values)
    λ = eig.values[perm[o.mode]]
    y = eig.vectors[:, perm[o.mode]]
    φ_free = L' \ y

    mass_norm = sqrt(dot(φ_free, Mff * φ_free))
    mass_norm > zero(mass_norm) || throw(
        ArgumentError(
            "EigenfrequencyFun: selected mode has non-positive mass norm φᵀ M φ = $(mass_norm * mass_norm); cannot normalize the mode shape.",
        ),
    )
    φ_free ./= mass_norm

    λT = convert(T, λ)
    isfinite(λT) || throw(
        ArgumentError("EigenfrequencyFun: selected eigenvalue is not finite (got $λT).")
    )
    if o.quantity !== :eigenvalue && !(λT > zero(T))
        throw(
            ArgumentError(
                "EigenfrequencyFun: eigenvalue λ = $λT is not positive; cannot compute $(o.quantity).",
            ),
        )
    end
    out = convert(T, _eigenfrequency_quantity(λT, o.quantity))
    o.eigenvalue = λT

    φ_full = o.eigenvector
    fill!(φ_full, zero(T))
    for p in eachindex(free_dofs, φ_free)
        φ_full[free_dofs[p]] = φ_free[p]
    end

    factor = convert(T, _eigenfrequency_quantity_derivative(λT, o.quantity))
    grad = o.grad
    φ_local = Vector{T}(undef, local_size)
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        Me = Mes0[i]
        for a in axes(cell_dofs, 1)
            dof = cell_dofs[a, i]
            φ_local[a] = free_map[dof] == 0 ? zero(T) : φ_full[dof]
        end
        xe = x.x[i]
        _, dρK = get_ρ_dρ(xe, penalty, xmin)
        _, dρM = get_ρ_dρ(xe, mass_penalty, xmin)
        energyK = convert(T, _eigenfrequency_quadratic_form(Ke, φ_local))
        energyM = convert(T, _eigenfrequency_quadratic_form(Me, φ_local))
        dλ = convert(T, dρK) * energyK - λT * convert(T, dρM) * energyM
        grad[i] = factor * dλ
    end
    return out
end

function ChainRulesCore.rrule(o::EigenfrequencyFun, x::PseudoDensities)
    out = o(x)
    out_grad = copy(o.grad)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        return (NoTangent(), Tangent{typeof(x)}(; x=out_grad * Δ))
    end
end
