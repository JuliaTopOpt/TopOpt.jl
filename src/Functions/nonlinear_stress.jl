function _nonlinear_element_stress_average(
    solver::NonlinearFEASolver,
    e::Integer,
    ue::AbstractVector,
    measure::Symbol;
    jacobian::Bool=false,
)
    problem = solver.problem
    dim = TopOptProblems.getdim(problem)
    cellvalues = solver.elementinfo.cellvalues
    cell_cache = solver.cell_cache
    nbase = Ferrite.getnbasefunctions(cellvalues)
    nloc = dim * nbase
    length(ue) == nloc || throw(
        DimensionMismatch(
            "NonlinearStressTensorFun: continuum element $e expects $nloc local DOFs, got $(length(ue)).",
        ),
    )
    T = float(promote_type(TopOptProblems.floattype(problem), eltype(ue)))
    model_e = TopOpt.FEA._model_for_element(problem, solver.model, e)
    Ferrite.reinit!(cell_cache, e)
    Ferrite.reinit!(cellvalues, cell_cache)
    Mavg = zeros(T, 3, 3)
    J = jacobian ? zeros(T, 9, nloc) : nothing
    vol = zero(T)
    for q in 1:Ferrite.getnquadpoints(cellvalues)
        dΩ = convert(T, Ferrite.getdetJdV(cellvalues, q))
        vol += dΩ
        grads = [Ferrite.shape_gradient(cellvalues, q, a) for a in 1:nbase]
        F = Matrix{T}(I, dim, dim)
        for a in 1:nbase
            g = grads[a]
            for c in 1:dim, i in 1:dim
                F[c, i] += convert(T, ue[(a - 1) * dim + c]) * convert(T, g[i])
            end
        end
        M = TopOptProblems.stress_measure(model_e, F; measure)
        for j in 1:3, i in 1:3
            Mavg[i, j] += convert(T, M[i, j]) * dΩ
        end
        if jacobian
            for a in 1:nbase
                g = grads[a]
                for c in 1:dim
                    dof = (a - 1) * dim + c
                    δF = zeros(T, dim, dim)
                    for i in 1:dim
                        δF[c, i] = convert(T, g[i])
                    end
                    _, δM = TopOptProblems._continuum_stress_measure_and_derivative(
                        model_e, F, δF, measure
                    )
                    for col in 1:3, row in 1:3
                        idx = row + (col - 1) * 3
                        J[idx, dof] += convert(T, δM[row, col]) * dΩ
                    end
                end
            end
        end
    end
    vol > zero(T) || throw(
        ArgumentError("NonlinearStressTensorFun: element $e has non-positive volume.")
    )
    Mavg ./= vol
    if jacobian
        J ./= vol
        return Mavg, J
    end
    return Mavg, nothing
end

"""
    NonlinearStressTensorFun(solver::NonlinearFEASolver; measure=:cauchy,
        maxfevals=10^8)

Differentiable element-averaged finite-strain stress measures for a nonlinear
continuum solver. Call as `σ = fun(PseudoDensities(x))`; the result is a vector
of 3×3 matrices, one per element. `measure` may be `:piola` (`:first_piola`),
`:cauchy`, `:pk2` (`:second_piola`), or `:green_lagrange` (`:green`).

The microscopic stress is unpenalized and depends on the design only through the
nonlinear equilibrium displacement. The reverse rule propagates each element
stress cotangent through the element displacement derivative and then through
the `NonlinearDisplacementFun` equilibrium adjoint.
"""
mutable struct NonlinearStressTensorFun{
    T,Ts<:NonlinearFEASolver,Tu<:NonlinearDisplacementFun
} <: AbstractFunction{T}
    solver::Ts
    disp::Tu
    measure::Symbol
    stress::Vector{Matrix{T}}
    fevals::Int
    maxfevals::Int
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearStressTensorFun)
    return println(io, "TopOpt nonlinear stress tensor function")
end

Utilities.getpenalty(f::NonlinearStressTensorFun) = getpenalty(f.solver)
Utilities.getprevpenalty(f::NonlinearStressTensorFun) = getprevpenalty(f.solver)
function Utilities.setpenalty!(f::NonlinearStressTensorFun, p)
    return setpenalty!(f.solver, p)
end
Nonconvex.NonconvexCore.getdim(::NonlinearStressTensorFun) = 1
getsolver(f::NonlinearStressTensorFun) = f.solver

function NonlinearStressTensorFun(
    solver::NonlinearFEASolver; measure::Symbol=:cauchy, maxfevals=10^8
)
    solver.problem isa TrussProblem && throw(
        ArgumentError(
            "NonlinearStressTensorFun is for continuum problems; use TrussStressFun for nonlinear trusses.",
        ),
    )
    solver.strain_energy_interpolation === nothing || throw(
        ArgumentError(
            "NonlinearStressTensorFun does not yet support strain_energy_interpolation; use a full nonlinear solver for stress measures.",
        ),
    )
    measure = TopOptProblems._canonical_stress_measure(measure)
    maxfevals >= 0 ||
        throw(ArgumentError("NonlinearStressTensorFun: maxfevals must be nonnegative."))
    T = eltype(solver.u)
    ncells = length(solver.vars)
    stress = [zeros(T, 3, 3) for _ in 1:ncells]
    disp = NonlinearDisplacementFun(solver; maxfevals)
    return NonlinearStressTensorFun{T,typeof(solver),typeof(disp)}(
        solver, disp, measure, stress, 0, Int(maxfevals)
    )
end

function _nonlinear_stress_tensor!(
    f::NonlinearStressTensorFun{T}, u, x::PseudoDensities
) where {T}
    solver = f.solver
    problem = solver.problem
    u_vec = hasproperty(u, :u) ? u.u : u
    ncells = length(f.stress)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "NonlinearStressTensorFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    length(u_vec) == length(solver.u) || throw(
        DimensionMismatch(
            "NonlinearStressTensorFun: expected $(length(solver.u)) displacement DOFs, got $(length(u_vec)).",
        ),
    )
    cell_dofs = problem.metadata.cell_dofs
    for e in 1:ncells
        dofs = @view cell_dofs[:, e]
        ue = T[convert(T, u_vec[dofs[i]]) for i in 1:length(dofs)]
        M, _ = _nonlinear_element_stress_average(solver, e, ue, f.measure; jacobian=false)
        f.stress[e] .= M
    end
    return [copy(M) for M in f.stress]
end

function (f::NonlinearStressTensorFun{T})(x::PseudoDensities) where {T}
    f.fevals >= f.maxfevals && throw(
        ArgumentError(
            "NonlinearStressTensorFun: maximum number of function evaluations ($(f.maxfevals)) exceeded.",
        ),
    )
    f.fevals += 1
    u = f.disp(x)
    return _nonlinear_stress_tensor!(f, u, x)
end

function (f::NonlinearStressTensorFun)(x::AbstractVector)
    @warn "A vector input was passed in to the nonlinear stress tensor function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return f(PseudoDensities(x))
end

function ChainRulesCore.rrule(f::NonlinearStressTensorFun{T}, x::PseudoDensities) where {T}
    f.fevals >= f.maxfevals && throw(
        ArgumentError(
            "NonlinearStressTensorFun: maximum number of function evaluations ($(f.maxfevals)) exceeded.",
        ),
    )
    f.fevals += 1
    u, disp_pullback = ChainRulesCore.rrule(f.disp, x)
    σ_val = _nonlinear_stress_tensor!(f, u, x)
    u_vec = copy(u.u)
    solver = f.solver
    problem = solver.problem
    cell_dofs = problem.metadata.cell_dofs
    ncells = length(f.stress)
    return σ_val,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        length(Δ) == ncells || throw(
            DimensionMismatch(
                "NonlinearStressTensorFun rrule: cotangent has length $(length(Δ)); expected $ncells.",
            ),
        )
        Tout = T
        for cellΔ in Δ
            cellΔ isa ChainRulesCore.AbstractZero ||
                (Tout = promote_type(Tout, eltype(cellΔ)))
        end
        gu = _zeros_vector(Tout, length(u_vec))
        for e in 1:ncells
            Δcell = Δ[e]
            Δcell isa ChainRulesCore.AbstractZero && continue
            Δcell isa AbstractMatrix || throw(
                ArgumentError(
                    "NonlinearStressTensorFun rrule: expected matrix stress cotangents, got $(typeof(Δcell)).",
                ),
            )
            size(Δcell) == (3, 3) || throw(
                DimensionMismatch(
                    "NonlinearStressTensorFun rrule: expected a 3×3 cotangent, got $(size(Δcell)).",
                ),
            )
            dofs = @view cell_dofs[:, e]
            ue = Tout[convert(Tout, u_vec[dofs[i]]) for i in 1:length(dofs)]
            _, J = _nonlinear_element_stress_average(
                solver, e, ue, f.measure; jacobian=true
            )
            Δvec = Tout[convert(Tout, Δcell[row, col]) for col in 1:3 for row in 1:3]
            glm = transpose(J) * Δvec
            for l in eachindex(dofs)
                gu[dofs[l]] += convert(Tout, glm[l])
            end
        end
        inner = disp_pullback(gu)
        gx = inner[2]
        gx isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), gx
    end
end

function _von_mises_gradient(σ::AbstractMatrix)
    s = von_mises(σ)
    T = promote_type(eltype(σ), typeof(s))
    G = zeros(T, 3, 3)
    iszero(s) && return G
    a, b, c = σ[1, 1], σ[2, 2], σ[3, 3]
    inv2s = inv(2 * s)
    G[1, 1] = (2 * a - b - c) * inv2s
    G[2, 2] = (2 * b - a - c) * inv2s
    G[3, 3] = (2 * c - a - b) * inv2s
    G[1, 2] = 3 * σ[1, 2] / s
    G[2, 3] = 3 * σ[2, 3] / s
    G[3, 1] = 3 * σ[3, 1] / s
    return G
end

"""
    NonlinearVonMisesStressFun(solver::NonlinearFEASolver; measure=:cauchy,
        stress_exponent=0, maxfevals=10^8)

Differentiable element-wise von Mises stress of a finite-strain continuum
stress measure. With `stress_exponent=0`, returns the microscopic von Mises
stress; with `stress_exponent=q>0`, returns the density-relaxed stress
`ρ_e^q σ_vm,e` using the physical density `ρ_e = density(x_e, xmin)`. The
underlying stress measure is selected by `measure` as in
[`NonlinearStressTensorFun`](@ref).
"""
mutable struct NonlinearVonMisesStressFun{
    T,Ts<:NonlinearStressTensorFun,Tsolver<:NonlinearFEASolver
} <: AbstractFunction{T}
    stress::Ts
    solver::Tsolver
    stress_exponent::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearVonMisesStressFun)
    return println(io, "TopOpt nonlinear von Mises stress function")
end

Utilities.getpenalty(f::NonlinearVonMisesStressFun) = getpenalty(f.solver)
Utilities.getprevpenalty(f::NonlinearVonMisesStressFun) = getprevpenalty(f.solver)
function Utilities.setpenalty!(f::NonlinearVonMisesStressFun, p)
    return setpenalty!(f.solver, p)
end
Nonconvex.NonconvexCore.getdim(::NonlinearVonMisesStressFun) = 1
getsolver(f::NonlinearVonMisesStressFun) = f.solver

function NonlinearVonMisesStressFun(
    solver::NonlinearFEASolver;
    measure::Symbol=:cauchy,
    stress_exponent::Real=0,
    maxfevals=10^8,
)
    isfinite(stress_exponent) ||
        throw(ArgumentError("NonlinearVonMisesStressFun: stress_exponent must be finite."))
    T = promote_type(eltype(solver.u), typeof(float(stress_exponent)))
    stress = NonlinearStressTensorFun(solver; measure, maxfevals)
    return NonlinearVonMisesStressFun{T,typeof(stress),typeof(solver)}(
        stress, solver, convert(T, stress_exponent)
    )
end

function _nonlinear_von_mises_values(
    f::NonlinearVonMisesStressFun{T}, x::PseudoDensities, σs
) where {T}
    q = f.stress_exponent
    if iszero(q)
        return T[convert(T, von_mises(σ)) for σ in σs]
    end
    xmin = convert(T, f.solver.xmin)
    return T[convert(T, density(x.x[e], xmin)^q * von_mises(σs[e])) for e in eachindex(σs)]
end

function (f::NonlinearVonMisesStressFun{T})(x::PseudoDensities) where {T}
    σs = f.stress(x)
    return _nonlinear_von_mises_values(f, x, σs)
end

function (f::NonlinearVonMisesStressFun)(x::AbstractVector)
    @warn "A vector input was passed in to the nonlinear von Mises stress function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return f(PseudoDensities(x))
end

function ChainRulesCore.rrule(
    f::NonlinearVonMisesStressFun{T}, x::PseudoDensities
) where {T}
    σs, stress_pb = ChainRulesCore.rrule(f.stress, x)
    vals = _nonlinear_von_mises_values(f, x, σs)
    q = f.stress_exponent
    xmin = convert(T, f.solver.xmin)
    return vals,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Δ isa AbstractVector || throw(
            ArgumentError(
                "NonlinearVonMisesStressFun rrule: expected a vector cotangent, got $(typeof(Δ)).",
            ),
        )
        length(Δ) == length(σs) || throw(
            DimensionMismatch(
                "NonlinearVonMisesStressFun rrule: cotangent has length $(length(Δ)); expected $(length(σs)).",
            ),
        )
        Tout = promote_type(T, eltype(x.x), eltype(Δ))
        Δσ = Vector{Matrix{Tout}}(undef, length(σs))
        direct = _zeros_vector(Tout, length(x.x))
        for e in eachindex(σs)
            ρ = convert(Tout, density(x.x[e], xmin))
            scale = iszero(q) ? one(Tout) : ρ^q
            dvm = convert(Tout, Δ[e]) * scale
            Δσ[e] = dvm .* _von_mises_gradient(σs[e])
            if !iszero(Δ[e]) && !iszero(q) && ρ > zero(Tout)
                dρdx = one(Tout) - convert(Tout, xmin)
                direct[e] =
                    convert(Tout, Δ[e]) *
                    q *
                    ρ^(q - one(Tout)) *
                    dρdx *
                    convert(Tout, von_mises(σs[e]))
            end
        end
        inner = stress_pb(Δσ)
        gx = inner[2]
        gxvec = if gx isa ChainRulesCore.AbstractZero
            _zeros_vector(Tout, length(x.x))
        elseif gx isa ChainRulesCore.Tangent
            collect(gx.x)
        else
            collect(gx)
        end
        grad = [convert(Tout, gxvec[e]) + direct[e] for e in eachindex(direct)]
        return NoTangent(), Tangent{typeof(x)}(; x=grad)
    end
end

"""
    NonlinearStressPNormFun(solver::NonlinearFEASolver; measure=:cauchy,
        p=6.0, weight_exponent=1.0, area_threshold=0.0, maxfevals=10^8)

Differentiable p-norm aggregation of nonlinear continuum von Mises stress,

    J(x) = (Σ_e (ρ_e^weight_exponent σ_vm,e(x))^p)^(1/p),

with elements at or below `area_threshold` omitted. The stress measure is
selected by `measure`; `ρ_e` is the raw design value as in
[`StressPNormFun`](@ref). The reverse rule composes the equilibrium adjoint of
[`NonlinearVonMisesStressFun`](@ref) with the explicit design-weight
derivative.
"""
struct NonlinearStressPNormFun{T,Ts<:NonlinearFEASolver,Tv<:NonlinearVonMisesStressFun} <:
       AbstractFunction{T}
    solver::Ts
    stress::Tv
    p::T
    weight_exponent::T
    area_threshold::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearStressPNormFun)
    return println(io, "TopOpt nonlinear p-norm von Mises stress function")
end

Utilities.getpenalty(f::NonlinearStressPNormFun) = getpenalty(f.solver)
Utilities.getprevpenalty(f::NonlinearStressPNormFun) = getprevpenalty(f.solver)
function Utilities.setpenalty!(f::NonlinearStressPNormFun, p)
    return setpenalty!(f.solver, p)
end
Nonconvex.NonconvexCore.getdim(::NonlinearStressPNormFun) = 1
getsolver(f::NonlinearStressPNormFun) = f.solver

function NonlinearStressPNormFun(
    solver::NonlinearFEASolver;
    measure::Symbol=:cauchy,
    p::Real=6.0,
    weight_exponent::Real=1.0,
    area_threshold::Real=0.0,
    maxfevals=10^8,
)
    p > 0 || throw(ArgumentError("NonlinearStressPNormFun: p must be positive."))
    weight_exponent >= 0 || throw(
        ArgumentError("NonlinearStressPNormFun: weight_exponent must be nonnegative.")
    )
    area_threshold >= 0 ||
        throw(ArgumentError("NonlinearStressPNormFun: area_threshold must be nonnegative."))
    stress = NonlinearVonMisesStressFun(solver; measure, stress_exponent=0, maxfevals)
    T = promote_type(
        eltype(solver.u),
        typeof(float(p)),
        typeof(float(weight_exponent)),
        typeof(float(area_threshold)),
    )
    return NonlinearStressPNormFun{T,typeof(solver),typeof(stress)}(
        solver,
        stress,
        convert(T, p),
        convert(T, weight_exponent),
        convert(T, area_threshold),
    )
end

function _nonlinear_stress_pnorm_values(f::NonlinearStressPNormFun{T}, ρ, σvals) where {T}
    n = length(σvals)
    length(ρ) == n || throw(
        DimensionMismatch(
            "NonlinearStressPNormFun: expected $n element weights, got $(length(ρ))."
        ),
    )
    weights = _zeros_vector(T, n)
    terms = _zeros_vector(T, n)
    p = f.p
    q = f.weight_exponent
    S = zero(T)
    for i in 1:n
        ρi = convert(T, ρ[i])
        if ρi > f.area_threshold
            w = q == one(T) ? ρi : ρi^q
            term = (w * convert(T, σvals[i]))^p
            weights[i] = w
            terms[i] = term
            S += term
        end
    end
    J = iszero(S) ? zero(T) : S^(inv(p))
    return J, weights, terms, S
end

function (f::NonlinearStressPNormFun{T})(x::PseudoDensities) where {T}
    σvals = f.stress(x)
    J, _, _, _ = _nonlinear_stress_pnorm_values(f, x.x, σvals)
    return J
end

function (f::NonlinearStressPNormFun)(x::AbstractVector)
    @warn "A vector input was passed in to the nonlinear p-norm stress function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return f(PseudoDensities(x))
end

function ChainRulesCore.rrule(f::NonlinearStressPNormFun{T}, x::PseudoDensities) where {T}
    σvals, stress_pb = ChainRulesCore.rrule(f.stress, x)
    J, weights, _, S = _nonlinear_stress_pnorm_values(f, x.x, σvals)
    return J,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Tout = promote_type(T, eltype(x.x), typeof(Δ))
        n = length(σvals)
        dJdρ = _zeros_vector(Tout, n)
        dJdσ = _zeros_vector(Tout, n)
        if !iszero(S)
            pref = Tout(Δ) * J / S
            p = f.p
            q = f.weight_exponent
            for i in 1:n
                ρi = x.x[i]
                if ρi <= f.area_threshold
                    continue
                end
                ρt = convert(Tout, ρi)
                σ = convert(Tout, σvals[i])
                w = convert(Tout, weights[i])
                base = w * σ
                dterm_dρ = if q == one(Tout)
                    σ
                else
                    (ρt > zero(Tout) ? q * ρt^(q - one(Tout)) * σ : zero(Tout))
                end
                dJdρ[i] = pref * p * base^(p - one(Tout)) * dterm_dρ / p
                dJdσ[i] = if base == zero(Tout)
                    zero(Tout)
                else
                    pref * p * base^(p - one(Tout)) * w / p
                end
            end
        end
        inner = stress_pb(dJdσ)
        gx = inner[2]
        gxvec = if gx isa ChainRulesCore.AbstractZero
            _zeros_vector(Tout, n)
        elseif gx isa ChainRulesCore.Tangent
            collect(gx.x)
        else
            collect(gx)
        end
        grad = [convert(Tout, gxvec[i]) + dJdρ[i] for i in 1:n]
        return NoTangent(), Tangent{typeof(x)}(; x=grad)
    end
end
