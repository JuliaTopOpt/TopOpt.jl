"""
    TemperatureFun(solver::AbstractFEASolver)

Differentiable nodal temperature function for heat transfer problems. Solves
the thermal FEA system and returns the nodal temperature vector, analogous to
[`DisplacementFun`](@ref) for structural mechanics.

Construct with `TemperatureFun(solver)`. Call as `T = tf(PseudoDensities(x))`.

The adjoint-based gradient solves `K λ = Δ` (reusing the forward
factorization) and computes `dT/dx_e = -dρ_e/dx_e · T_eᵀ K_e λ`, where `K_e`
is the element conductivity matrix.
"""
mutable struct TemperatureFun{T,Ts<:AbstractFEASolver} <: AbstractFunction{T}
    solver::Ts
    fevals::Int
    maxfevals::Int
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::TemperatureFun)
    return println(io, "TopOpt temperature function")
end

struct TemperatureResult{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::A
end

Base.length(t::TemperatureResult) = length(t.data)
Base.size(t::TemperatureResult, i...) = size(t.data, i...)
Base.getindex(t::TemperatureResult, i::Integer...) = t.data[i...]
Base.getindex(t::TemperatureResult, i::CartesianIndex) = t.data[i]
Base.sum(t::TemperatureResult) = sum(t.data)

"""
    TemperatureFun(solver)

Construct the `TemperatureFun` function struct for a heat transfer solver.
"""
function TemperatureFun(solver::AbstractFEASolver; maxfevals=10^8)
    # TemperatureFun is only valid for heat transfer problems
    solver.problem isa HeatTransferTopOptProblem || throw(
        ArgumentError(
            "TemperatureFun can only be used with HeatTransferTopOptProblem. Got $(typeof(solver.problem))",
        ),
    )
    T = eltype(solver.u)
    return TemperatureFun{T,typeof(solver)}(solver, 0, maxfevals)
end

"""
# Arguments
`x` = design variables

# Returns
temperature vector `T`
"""
function (tf::TemperatureFun{T})(x::PseudoDensities) where {T}
    @unpack solver = tf
    tf.fevals >= tf.maxfevals && throw(
        ArgumentError(
            "TemperatureFun: maximum number of function evaluations ($(tf.maxfevals)) exceeded.",
        ),
    )
    tf.fevals += 1
    ncells = length(solver.vars)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "TemperatureFun: expected $ncells design variables, got $(length(x.x))."
        ),
    )
    solver.vars .= x.x
    solver()
    return TemperatureResult(copy(solver.u))
end

"""
rrule for autodiff.

dT/dx_e = -K⁻¹ * dK/dx_e * T
        = -K⁻¹ * [d(ρ_e)/d(x_e) * K_e * T]
dT/dx_e' * Δ = -d(ρ_e)/d(x_e) * T_e' * K_e * (K⁻¹ * Δ)
"""
function ChainRulesCore.rrule(tf::TemperatureFun{T}, x::PseudoDensities) where {T}
    solver = tf.solver
    u = tf(x)
    state = _snapshot_solver_state(solver)
    design = state.design
    penalty = state.penalty
    xmin = state.xmin
    problem = solver.problem
    cell_dofs = problem.metadata.cell_dofs
    Kes = solver.elementinfo.Kes
    return u,
    Δ -> begin
        # Check the cotangent before touching solver state.
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        rhs = hasproperty(Δ, :data) ? Δ.data : Δ
        rhs isa AbstractVector || throw(
            ArgumentError(
                "TemperatureFun rrule: expected an AbstractVector cotangent, got $(typeof(rhs)).",
            ),
        )
        _restore_solver_state!(solver, state)
        _solve_restored_state!(solver, rhs)
        λ = solver.lhs
        dTdx = similar(design)
        for e in axes(cell_dofs, 2)
            _, dρe = get_ρ_dρ(design[e], penalty, xmin)
            Ke = rawmatrix(Kes[e])
            energy = zero(T)
            for v in axes(Ke, 1)
                λv = λ[cell_dofs[v, e]]
                row = zero(T)
                for w in axes(Ke, 2)
                    row += Ke[v, w] * u.data[cell_dofs[w, e]]
                end
                energy += λv * row
            end
            # Use the full element conductivity matrix (not the BC-zeroed
            # `bcmatrix`) so the prescribed-temperature lift K_fp·T_p enters
            # the gradient when the Dirichlet values are nonzero.
            dTdx[e] = -dρe * energy
        end
        return NoTangent(), Tangent{typeof(x)}(; x=dTdx)
    end
end

"""
    cell_temperature(T, problem::HeatTransferTopOptProblem)

Average a nodal temperature field `T` (a `TemperatureResult` or plain vector)
over each cell's nodes, returning a per-cell temperature vector suitable for
`visualize(problem; cell_colors=...)`.
"""
function cell_temperature(T, problem::HeatTransferTopOptProblem)
    Tvec = T isa TemperatureResult ? T.data : T
    cell_dofs = problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    nloc > 0 || throw(
        DimensionMismatch("cell_temperature: problem metadata has no local DOFs per cell."),
    )
    result = Vector{eltype(Tvec)}(undef, size(cell_dofs, 2))
    nloc != 0 || throw(
        DimensionMismatch("cell_temperature: problem metadata has no local DOFs per cell."),
    )
    for i in axes(cell_dofs, 2)
        s = zero(eltype(Tvec))
        for v in axes(cell_dofs, 1)
            s += Tvec[cell_dofs[v, i]]
        end
        result[i] = s / nloc
    end
    return result
end

export TemperatureFun, cell_temperature
