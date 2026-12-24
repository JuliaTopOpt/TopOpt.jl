# Explicit return types prevent zeros(T, ...) from widening to a union when T is
# a type parameter, which triggers JET method errors downstream.
function _zeros_vector(::Type{T}, n::Integer) where {T}
    return zeros(T, Int(n))::Vector{T}
end

function _zeros_matrix(::Type{T}, m::Integer, n::Integer) where {T}
    return zeros(T, Int(m), Int(n))::Matrix{T}
end

function _two_pseudo_densities_error(name::AbstractString)
    return throw(
        ArgumentError(
            "$name: expected one state argument and one design PseudoDensities argument; got PseudoDensities for both.",
        ),
    )
end

function _snapshot_nonlinear_solver(solver::NonlinearFEASolver{T}) where {T}
    return (
        vars=copy(solver.vars),
        u=copy(solver.u),
        penalty=deepcopy(getpenalty(solver)),
        xmin=solver.xmin,
        tangent=copy(solver.tangent),
        element_unpenalized_residuals=[
            copy(r) for r in solver.element_unpenalized_residuals
        ],
        element_residual_design_factors=[
            copy(r) for r in solver.element_residual_design_factors
        ],
        has_strain_energy_interpolation=solver.strain_energy_interpolation !== nothing,
        external_load=copy(solver.external_load),
        body_loads=solver.elementinfo.fes,
        cell_dofs=solver.problem.metadata.cell_dofs,
        free_dofs=copy(solver.free_dofs),
        fixed_dofs=copy(solver.fixed_dofs),
        load_factor=solver.load_factor,
    )
end

function _solve_snapshot_tangent(
    snapshot, rhs_full::AbstractVector; transpose_tangent::Bool=false
)
    T = eltype(snapshot.u)
    free = snapshot.free_dofs
    Kraw = snapshot.tangent[free, free]
    rhs_free = collect(rhs_full[free])
    n = size(Kraw, 1)
    sparse_path = Kraw isa SparseMatrixCSC && n >= 256
    λfree = try
        if sparse_path
            Ksym = transpose_tangent ? sparse(transpose(Kraw)) : Kraw
            fact = cholesky(Symmetric(Ksym); check=false)
            if issuccess(fact)
                fact \ rhs_free
            else
                fact_lu = lu(Ksym; check=false)
                fact_lu \ rhs_free
            end
        else
            Kff = transpose_tangent ? transpose(Matrix(Kraw)) : Matrix(Kraw)
            Ksym = Matrix(Symmetric((Kff .+ transpose(Kff)) ./ 2))
            fact = cholesky(Symmetric(Ksym); check=false)
            if issuccess(fact)
                fact \ rhs_free
            else
                fact_lu = lu(Ksym; check=false)
                fact_lu \ rhs_free
            end
        end
    catch err
        throw(
            ArgumentError(
                "Nonlinear adjoint solve failed: tangent matrix is singular or not factorable ($(sprint(showerror, err))).",
            ),
        )
    end
    all(isfinite, λfree) ||
        throw(ArgumentError("Nonlinear adjoint solve produced non-finite entries."))
    λ = _zeros_vector(T, length(snapshot.u))
    for (j, dof) in enumerate(free)
        λ[dof] = λfree[j]
    end
    return λ
end

function _nonlinear_adjoint_design_gradient!(grad, snapshot, adjoint)
    T = eltype(snapshot.vars)
    cell_dofs = snapshot.cell_dofs
    body_loads = snapshot.body_loads
    load_factor = snapshot.load_factor
    for e in axes(cell_dofs, 2)
        _, dρ = get_ρ_dρ(snapshot.vars[e], snapshot.penalty, snapshot.xmin)
        r0 = snapshot.element_residual_design_factors[e]
        body = body_loads[e]
        acc = zero(T)
        for l in axes(cell_dofs, 1)
            dof = cell_dofs[l, e]
            eff = convert(T, r0[l]) - load_factor * convert(T, body[l])
            acc += convert(T, adjoint[dof]) * eff
        end
        grad[e] = -convert(T, dρ) * acc
    end
    return grad
end

function _nonlinear_compliance_gradient!(grad, snapshot)
    T = eltype(snapshot.vars)
    load_factor = snapshot.load_factor
    applied = load_factor .* snapshot.external_load
    adjoint = _solve_snapshot_tangent(snapshot, applied; transpose_tangent=true)
    _nonlinear_adjoint_design_gradient!(grad, snapshot, adjoint)
    # The external load itself depends on the design for penalized body loads.
    cell_dofs = snapshot.cell_dofs
    body_loads = snapshot.body_loads
    u = snapshot.u
    for e in axes(cell_dofs, 2)
        body = body_loads[e]
        any(x -> !iszero(x), body) || continue
        _, dρ = get_ρ_dρ(snapshot.vars[e], snapshot.penalty, snapshot.xmin)
        work = zero(T)
        for l in axes(cell_dofs, 1)
            work += convert(T, body[l]) * convert(T, u[cell_dofs[l, e]])
        end
        grad[e] += load_factor * convert(T, dρ) * work
    end
    return grad
end

"""
    NonlinearDisplacementFun(solver::NonlinearFEASolver; maxfevals=10^8)

Differentiable vector-valued nodal displacement function for a
`NonlinearFEASolver`, returned by `DisplacementFun(nonlinear_solver)`.
Evaluating `fun(PseudoDensities(x))` sets the solver design to `x`, solves the
nonlinear equilibrium problem, and returns a `DisplacementResult`
containing a copy of the converged displacement field. It is the nonlinear
counterpart of `DisplacementFun`; use `NonlinearComplianceFun` or
`OutputDisplacementFun` for scalar objectives.

The reverse-mode rule solves the linearized equilibrium adjoint
`K_Tᵀ λ = Δu` on the free DOFs and evaluates

    ∂(Δu ⋅ u)/∂x_e = - (dρ_e/dx_e) λ_eᵀ (r₀,e - λ_load f_body,e),

where `r₀,e` is the unpenalized element internal force at the converged state.
The solver state is snapshotted so a pullback remains valid if another design
evaluation occurs before the gradient is requested.
"""
mutable struct NonlinearDisplacementFun{T,Ts<:NonlinearFEASolver} <: AbstractFunction{T}
    solver::Ts
    fevals::Int
    maxfevals::Int
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearDisplacementFun)
    return println(io, "TopOpt nonlinear displacement function")
end

function NonlinearDisplacementFun(solver::NonlinearFEASolver; maxfevals=10^8)
    T = eltype(solver.vars)
    return NonlinearDisplacementFun{T,typeof(solver)}(solver, 0, Int(maxfevals))
end

# Allow the familiar `DisplacementFun(nonlinear_solver)` call to select the
# nonlinear implementation without changing the linear API.
function DisplacementFun(solver::NonlinearFEASolver; maxfevals=10^8)
    return NonlinearDisplacementFun(solver; maxfevals)
end

function (dp::NonlinearDisplacementFun{T})(x::AbstractVector) where {T}
    @warn "A vector input was passed in to the nonlinear displacement function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return dp(PseudoDensities(x))
end

function (dp::NonlinearDisplacementFun{T})(x::PseudoDensities) where {T}
    solver = dp.solver
    dp.fevals >= dp.maxfevals && throw(
        ArgumentError(
            "NonlinearDisplacementFun: maximum number of function evaluations ($(dp.maxfevals)) exceeded.",
        ),
    )
    dp.fevals += 1
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "NonlinearDisplacementFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    solver.vars .= x.x
    solver()
    return DisplacementResult(copy(solver.u))
end

function ChainRulesCore.rrule(dp::NonlinearDisplacementFun{T}, x::PseudoDensities) where {T}
    u = dp(x)
    snapshot = _snapshot_nonlinear_solver(dp.solver)
    return u,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        rhs = hasproperty(Δ, :u) ? Δ.u : Δ
        rhs isa AbstractVector || throw(
            ArgumentError(
                "NonlinearDisplacementFun rrule: expected an AbstractVector cotangent, got $(typeof(rhs)).",
            ),
        )
        length(rhs) == length(snapshot.u) || throw(
            DimensionMismatch(
                "NonlinearDisplacementFun rrule: cotangent has length $(length(rhs)); expected $(length(snapshot.u)).",
            ),
        )
        adjoint = _solve_snapshot_tangent(snapshot, rhs; transpose_tangent=true)
        grad = _zeros_vector(T, length(snapshot.vars))
        _nonlinear_adjoint_design_gradient!(grad, snapshot, adjoint)
        return NoTangent(), Tangent{typeof(x)}(; x=grad)
    end
end

"""
    NonlinearComplianceFun(solver::NonlinearFEASolver)

Differentiable scalar external work at the converged finite-deformation
equilibrium of a `NonlinearFEASolver`:

    J(x) = f_ext(x)ᵀ u*(x),

where `f_ext` includes concentrated and distributed dead loads and penalized
body loads at the solver's current load factor, and `u*(x)` solves
`R(x, u*) = 0`. At small strains this approaches the linear [`ComplianceFun`](@ref)
value `fᵀu`; minimizing it is the stiffness-oriented objective for
geometrically nonlinear structures. It is not the compliant-mechanism
objective: [`OutputDisplacementFun`](@ref) returns a signed weighted output
displacement and is used to maximize motion.

The analytic gradient uses the adjoint equation with `K_Tᵀ λ = f_ext` on the
free DOFs plus the explicit derivative of penalized body loads. The solver
state is snapshotted so a pullback remains valid after another evaluation. See
[BuhlPetersenSigmund2000](@cite) and [BrunsTortorelli2001](@cite) for
geometrically nonlinear compliance sensitivity.
"""
mutable struct NonlinearComplianceFun{T,Ts<:NonlinearFEASolver,TG<:AbstractVector{T}} <:
               AbstractFunction{T}
    solver::Ts
    grad::TG
    value::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearComplianceFun)
    return println(io, "TopOpt nonlinear compliance function")
end
Utilities.getpenalty(c::NonlinearComplianceFun) = getpenalty(getsolver(c))
Utilities.getprevpenalty(c::NonlinearComplianceFun) = getprevpenalty(getsolver(c))
Utilities.setpenalty!(c::NonlinearComplianceFun, p) = setpenalty!(getsolver(c), p)
Nonconvex.NonconvexCore.getdim(::NonlinearComplianceFun) = 1
getsolver(c::NonlinearComplianceFun) = c.solver

function NonlinearComplianceFun(solver::NonlinearFEASolver)
    T = eltype(solver.vars)
    ncells = length(solver.vars)
    return NonlinearComplianceFun{T,typeof(solver),Vector{T}}(
        solver, _zeros_vector(T, ncells), zero(T)
    )
end

function (o::NonlinearComplianceFun)(x::AbstractVector)
    @warn "A vector input was passed in to the nonlinear compliance function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return o(PseudoDensities(x))
end

function (o::NonlinearComplianceFun{T})(x::PseudoDensities) where {T}
    solver = o.solver
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "NonlinearComplianceFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    solver.vars .= x.x
    solver()
    applied = solver.load_factor .* solver.external_load
    value = convert(T, dot(applied, solver.u))
    o.value = value
    snapshot = _snapshot_nonlinear_solver(solver)
    _nonlinear_compliance_gradient!(o.grad, snapshot)
    return value
end

function ChainRulesCore.rrule(o::NonlinearComplianceFun{T}, x::PseudoDensities) where {T}
    out = o(x)
    out_grad = copy(o.grad)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), Tangent{typeof(x)}(; x=out_grad .* Δ)
    end
end

"""
    OutputDisplacementFun(solver; output_dofs, output_weights=nothing,
        sign=-1, scale=1)

Differentiable scalar weighted output-displacement function for either a
linear `GenericFEASolver` or a nonlinear `NonlinearFEASolver`. It returns

    J(x) = sign / scale * Σ_i output_weights[i] * u[output_dofs[i]](x),

where `u[output_dofs[i]]` are selected components of the full displacement
field returned by [`DisplacementFun`](@ref). The default `sign=-1` makes
Nonconvex minimization maximize the weighted output displacement, as in
compliant-mechanism design.

`output_dofs` is required and contains 1-based global displacement DOF indices
(an integer or a collection); `output_weights` is an optional finite weight
vector aligned with `output_dofs` (default all ones); `sign` must be finite and
`scale` must be positive and finite. Use `output_dofs=[dof]` for a displacement
inverter or force inverter, optionally adding input/output springs through the
solver's `springs` keyword.

The returned quantity is an output displacement, not structural compliance
`fᵀu`: use [`ComplianceFun`](@ref) for linear compliance and
[`NonlinearComplianceFun`](@ref) for nonlinear external work. A compliant
mechanism is therefore optimized by minimizing `OutputDisplacementFun` with
its default negative sign, not by minimizing compliance. The gradient composes
the adjoint rule of `DisplacementFun` for the selected solver, so linear and
nonlinear mechanisms share the same formulation. See [Sigmund1997](@cite) for
the displacement-inverter benchmark and
[PedersenBuhlSigmund2001](@cite) and [BrunsTortorelli2001](@cite) for
nonlinear compliant mechanisms.
"""
mutable struct OutputDisplacementFun{T,Ts<:AbstractFEASolver,TD,TW<:AbstractVector{T}} <:
               AbstractFunction{T}
    solver::Ts
    displacement::TD
    output_dofs::Vector{Int}
    output_weights::TW
    sign::T
    scale::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::OutputDisplacementFun)
    return println(io, "TopOpt output displacement function")
end
Utilities.getpenalty(f::OutputDisplacementFun) = getpenalty(getsolver(f))
Utilities.getprevpenalty(f::OutputDisplacementFun) = getprevpenalty(getsolver(f))
Utilities.setpenalty!(f::OutputDisplacementFun, p) = setpenalty!(getsolver(f), p)
Nonconvex.NonconvexCore.getdim(::OutputDisplacementFun) = 1
getsolver(f::OutputDisplacementFun) = f.solver

function OutputDisplacementFun(
    solver::AbstractFEASolver; output_dofs, output_weights=nothing, sign=-1, scale=1
)
    T = eltype(solver.vars)
    dofs = output_dofs isa Integer ? [Int(output_dofs)] : collect(Int, output_dofs)
    isempty(dofs) &&
        throw(ArgumentError("OutputDisplacementFun: output_dofs must not be empty."))
    ndofs = length(solver.u)
    for d in dofs
        1 <= d <= ndofs || throw(
            ArgumentError("OutputDisplacementFun: output DOF $d is outside 1:$ndofs.")
        )
    end
    weights = if output_weights === nothing
        ones(T, length(dofs))
    else
        length(output_weights) == length(dofs) || throw(
            DimensionMismatch(
                "OutputDisplacementFun: output_weights has length $(length(output_weights)); expected $(length(dofs)).",
            ),
        )
        converted = T[convert(T, w) for w in output_weights]
        all(isfinite, converted) || throw(
            ArgumentError(
                "OutputDisplacementFun: output_weights must be finite; got $output_weights.",
            ),
        )
        converted
    end
    all(isfinite, weights) || throw(
        ArgumentError(
            "OutputDisplacementFun: output_weights must be finite; got $output_weights."
        ),
    )
    sign_t = convert(T, sign)
    scale_t = convert(T, scale)
    isfinite(sign_t) ||
        throw(ArgumentError("OutputDisplacementFun: sign must be finite; got $sign."))
    isfinite(scale_t) && scale_t > zero(T) || throw(
        ArgumentError(
            "OutputDisplacementFun: scale must be positive and finite; got $scale."
        ),
    )
    displacement = DisplacementFun(solver)
    return OutputDisplacementFun{T,typeof(solver),typeof(displacement),typeof(weights)}(
        solver, displacement, dofs, weights, sign_t, scale_t
    )
end

function _displacement_vector(u)
    return hasproperty(u, :u) ? u.u : u
end

function _output_displacement_value(f::OutputDisplacementFun{T}, u) where {T}
    uvec = _displacement_vector(u)
    val = zero(T)
    for (d, w) in zip(f.output_dofs, f.output_weights)
        val += w * convert(T, uvec[d])
    end
    return f.sign / f.scale * val
end

function (f::OutputDisplacementFun{T})(x::PseudoDensities) where {T}
    u = f.displacement(x)
    return convert(T, _output_displacement_value(f, u))
end

function (f::OutputDisplacementFun)(x::AbstractVector)
    @warn "A vector input was passed in to the output displacement function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return f(PseudoDensities(x))
end

function ChainRulesCore.rrule(f::OutputDisplacementFun{T}, x::PseudoDensities) where {T}
    u, disp_pullback = ChainRulesCore.rrule(f.displacement, x)
    val = convert(T, _output_displacement_value(f, u))
    uvec = _displacement_vector(u)
    return val,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        coeff = convert(T, Δ) * f.sign / f.scale
        Δu = _zeros_vector(T, length(uvec))
        for (d, w) in zip(f.output_dofs, f.output_weights)
            Δu[d] += coeff * w
        end
        inner = disp_pullback(DisplacementResult(Δu))
        grad = inner[2]
        grad isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), grad
    end
end
