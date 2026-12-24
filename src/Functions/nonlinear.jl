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
    Kff = Matrix(snapshot.tangent[free, free])
    transpose_tangent && (Kff = transpose(Kff))
    Ksym = Matrix(Symmetric((Kff .+ transpose(Kff)) ./ 2))
    fact = cholesky(Symmetric(Ksym); check=false)
    rhs_free = collect(rhs_full[free])
    λfree = if issuccess(fact)
        fact \ rhs_free
    else
        fact_lu = lu(Ksym; check=false)
        try
            fact_lu \ rhs_free
        catch err
            throw(
                ArgumentError(
                    "Nonlinear adjoint solve failed: tangent matrix is singular or not factorable ($(sprint(showerror, err))).",
                ),
            )
        end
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
        r0 = snapshot.element_unpenalized_residuals[e]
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

Differentiable nodal displacement function for a [`NonlinearFEASolver`](@ref).
Evaluating `fun(PseudoDensities(x))` sets the solver design to `x`, solves the
nonlinear equilibrium problem, and returns a [`DisplacementResult`](@ref)
containing a copy of the converged displacement field.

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

Differentiable finite-deformation compliance objective for a
[`NonlinearFEASolver`](@ref). The objective is the external work at the solved
equilibrium,

    J(x) = f_ext(x)ᵀ u*(x),

where `f_ext` includes concentrated/distributed dead loads and penalized body
loads, and `u*(x)` is the nonlinear equilibrium displacement at the solver's
current load factor. At equilibrium this is the nonlinear counterpart of the
linear `fᵀu` compliance. The analytic gradient uses the adjoint equation with
`K_Tᵀ λ = f_ext` on the free DOFs plus the explicit derivative of penalized
body loads. See [BuhlPetersenSigmund2000](@cite) and
[BrunsTortorelli2001](@cite) for geometrically nonlinear compliance
sensitivity.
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
    CompliantMechanismFun(solver; output_dofs, output_weights=nothing,
        sign=-1, scale=1)

Differentiable compliant-mechanism objective for either a linear
`GenericFEASolver` or a nonlinear [`NonlinearFEASolver`](@ref). It returns

    J(x) = sign / scale * Σ_i output_weights[i] * u[output_dofs[i]](x),

so the default `sign=-1` makes Nonconvex minimization maximize the weighted
output displacement. Use `output_dofs=[dof]` for a displacement inverter or
force inverter, optionally adding input/output springs through the solver's
`springs` keyword. The gradient composes the adjoint rule of
[`DisplacementFun`](@ref) for the selected solver, so linear and nonlinear
mechanisms share the same formulation. See [Sigmund1997](@cite) for the
displacement-inverter benchmark and [PedersenBuhlSigmund2001](@cite) and
[BrunsTortorelli2001](@cite) for nonlinear compliant mechanisms.
"""
mutable struct CompliantMechanismFun{T,Ts<:AbstractFEASolver,TD,TW<:AbstractVector{T}} <:
               AbstractFunction{T}
    solver::Ts
    displacement::TD
    output_dofs::Vector{Int}
    output_weights::TW
    sign::T
    scale::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::CompliantMechanismFun)
    return println(io, "TopOpt compliant mechanism function")
end
Utilities.getpenalty(c::CompliantMechanismFun) = getpenalty(getsolver(c))
Utilities.getprevpenalty(c::CompliantMechanismFun) = getprevpenalty(getsolver(c))
Utilities.setpenalty!(c::CompliantMechanismFun, p) = setpenalty!(getsolver(c), p)
Nonconvex.NonconvexCore.getdim(::CompliantMechanismFun) = 1
getsolver(c::CompliantMechanismFun) = c.solver

function CompliantMechanismFun(
    solver::AbstractFEASolver; output_dofs, output_weights=nothing, sign=-1, scale=1
)
    T = eltype(solver.vars)
    dofs = output_dofs isa Integer ? [Int(output_dofs)] : collect(Int, output_dofs)
    isempty(dofs) &&
        throw(ArgumentError("CompliantMechanismFun: output_dofs must not be empty."))
    ndofs = length(solver.u)
    for d in dofs
        1 <= d <= ndofs || throw(
            ArgumentError("CompliantMechanismFun: output DOF $d is outside 1:$ndofs.")
        )
    end
    weights = if output_weights === nothing
        ones(T, length(dofs))
    else
        length(output_weights) == length(dofs) || throw(
            DimensionMismatch(
                "CompliantMechanismFun: output_weights has length $(length(output_weights)); expected $(length(dofs)).",
            ),
        )
        converted = T[convert(T, w) for w in output_weights]
        all(isfinite, converted) || throw(
            ArgumentError(
                "CompliantMechanismFun: output_weights must be finite; got $output_weights.",
            ),
        )
        converted
    end
    all(isfinite, weights) || throw(
        ArgumentError(
            "CompliantMechanismFun: output_weights must be finite; got $output_weights."
        ),
    )
    sign_t = convert(T, sign)
    scale_t = convert(T, scale)
    isfinite(sign_t) ||
        throw(ArgumentError("CompliantMechanismFun: sign must be finite; got $sign."))
    isfinite(scale_t) && scale_t > zero(T) || throw(
        ArgumentError(
            "CompliantMechanismFun: scale must be positive and finite; got $scale."
        ),
    )
    displacement = DisplacementFun(solver)
    return CompliantMechanismFun{T,typeof(solver),typeof(displacement),typeof(weights)}(
        solver, displacement, dofs, weights, sign_t, scale_t
    )
end

function _compliant_displacement_vector(u)
    return hasproperty(u, :u) ? u.u : u
end

function _compliant_output_value(cm::CompliantMechanismFun{T}, u) where {T}
    uvec = _compliant_displacement_vector(u)
    val = zero(T)
    for (d, w) in zip(cm.output_dofs, cm.output_weights)
        val += w * convert(T, uvec[d])
    end
    return cm.sign / cm.scale * val
end

function (cm::CompliantMechanismFun{T})(x::PseudoDensities) where {T}
    u = cm.displacement(x)
    return convert(T, _compliant_output_value(cm, u))
end

function (cm::CompliantMechanismFun)(x::AbstractVector)
    @warn "A vector input was passed in to the compliant mechanism function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return cm(PseudoDensities(x))
end

function ChainRulesCore.rrule(cm::CompliantMechanismFun{T}, x::PseudoDensities) where {T}
    u, disp_pullback = ChainRulesCore.rrule(cm.displacement, x)
    val = convert(T, _compliant_output_value(cm, u))
    uvec = _compliant_displacement_vector(u)
    return val,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        coeff = convert(T, Δ) * cm.sign / cm.scale
        Δu = _zeros_vector(T, length(uvec))
        for (d, w) in zip(cm.output_dofs, cm.output_weights)
            Δu[d] += coeff * w
        end
        inner = disp_pullback(DisplacementResult(Δu))
        grad = inner[2]
        grad isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), grad
    end
end
