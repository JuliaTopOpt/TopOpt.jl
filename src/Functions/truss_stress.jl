"""
    TrussStressFun(solver; maxfevals=10^8)

Element-wise axial stress for truss problems. Computes the microscopic axial
stress in each truss member from the solved nodal displacements using the
unpenalized base axial element stiffness `E_e A_e / L_e`. Call as
`ts(PseudoDensities(x))`; the function returns the axial stress vector and
differentiates with respect to the design.

The axial stress is computed as `σ_e = -(R_e · Ke_0_e · u_e)[1] / A_e`, where
`R_e` is the local-to-global transformation matrix, `Ke_0_e` is the
unpenalized element stiffness matrix, and `A_e` is the cross-sectional area.
The design enters through the penalized global stiffness matrix and the
resulting displacement `u`, not through a direct density factor on the stress.
Compressive stress is negative, tensile stress is positive. See
[Gavin2014](@cite) for the truss finite element formulation.
"""
mutable struct TrussStressFun{
    T,Ts<:AbstractVector{T},Tu<:DisplacementFun,Tt<:AbstractVector{<:AbstractMatrix{T}}
} <: AbstractFunction{T}
    σ::Ts # stress vector, axial stress per cell
    u_fn::Tu
    transf_matrices::Tt
    fevals::Int
    maxfevals::Int
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::TrussStressFun)
    return println(io, "TopOpt truss stress function")
end

"""
    TrussStressFun(solver; maxfevals=10^8)

Construct the TrussStressFun function struct.
"""
function TrussStressFun(solver::AbstractFEASolver; maxfevals=10^8)
    # TrussStressFun is only valid for truss problems
    solver.problem isa TrussProblem || throw(
        ArgumentError(
            "TrussStressFun can only be used with TrussProblem. Got $(typeof(solver.problem))",
        ),
    )
    solver isa NonlinearFEASolver && throw(
        ArgumentError(
            "TrussStressFun computes linear small-strain stress and does not support NonlinearFEASolver.",
        ),
    )
    T = eltype(solver.u)
    dim = TopOptProblems.getdim(solver.problem)
    dh = solver.problem.ch.dh
    N = getncells(dh.grid)
    σ = zeros(T, N)
    transf_matrices = Matrix{T}[]
    u_fn = DisplacementFun(solver; maxfevals)::DisplacementFun
    R = zeros(T, (1, 2 * dim))
    for (cellidx, cell) in enumerate(CellIterator(dh))
        u, v = cell.coords[1], cell.coords[2]
        # Only the axial projection row is used for the stress.
        R_coord = compute_local_axes(u, v)
        fill!(R, 0.0)
        R[1, 1:dim] = R_coord[:, 1]
        push!(transf_matrices, copy(R))
    end
    return TrussStressFun(σ, u_fn, transf_matrices, 0, maxfevals)
end

"""
# Arguments
`x` = design variables

# Returns
element axial stress vector `σ`, compressive stress < 0, tensile stress > 0
"""
function _truss_stress!(ts::TrussStressFun, u::DisplacementResult, x::PseudoDensities)
    @unpack σ, transf_matrices, u_fn = ts
    @unpack solver = u_fn
    @unpack problem = solver
    dh = getdh(problem)
    As = getA(problem)
    @unpack Kes = solver.elementinfo
    cell_dofs = problem.metadata.cell_dofs
    ncells = getncells(dh.grid)
    ncells == length(x.x) || throw(
        DimensionMismatch("TrussStressFun: expected $(ncells) cells, got $(length(x.x))"),
    )
    for e in axes(cell_dofs, 2)
        # Ke_0 is the unpenalized global element stiffness matrix.
        Ke = rawmatrix(Kes[e])
        R = transf_matrices[e]
        axial_force = zero(eltype(σ))
        for v in axes(Ke, 1)
            rv = R[1, v]
            iszero(rv) && continue
            row = zero(eltype(σ))
            for w in axes(Ke, 2)
                row += Ke[v, w] * u.u[cell_dofs[w, e]]
            end
            axial_force += rv * row
        end
        σ[e] = -axial_force / As[e]
    end
    return copy(σ)
end

function (ts::TrussStressFun{T})(x::PseudoDensities) where {T}
    ts.fevals >= ts.maxfevals && throw(
        ArgumentError(
            "TrussStressFun: maximum number of function evaluations ($(ts.maxfevals)) exceeded.",
        ),
    )
    ts.fevals += 1
    u = ts.u_fn(x)
    return _truss_stress!(ts, u, x)
end

"""
    rrule for TrussStressFun

Adjoint-based differentiation. The microscopic stress
`σ_e = -(R_e · Ke_0_e · u_e)[1] / A_e` depends on the design only through the
displacement `u = K(ρ(x))⁻¹ f`; the element stiffness `Ke_0_e` is unpenalized
and there is no direct `dσ/dx` term. The pullback solves one adjoint system per
evaluation using the forward factorization.
"""
function ChainRulesCore.rrule(ts::TrussStressFun{T}, x::PseudoDensities) where {T}
    @unpack σ, transf_matrices, u_fn = ts
    @unpack solver = u_fn
    @unpack penalty, problem, xmin = solver
    dh = getdh(problem)
    As = getA(problem)
    @unpack Kes = solver.elementinfo
    cell_dofs = problem.metadata.cell_dofs

    # Forward pass: solve once, then evaluate the stress from that displacement.
    ts.fevals >= ts.maxfevals && throw(
        ArgumentError(
            "TrussStressFun: maximum number of function evaluations ($(ts.maxfevals)) exceeded.",
        ),
    )
    ts.fevals += 1
    u = u_fn(x)
    σ_val = _truss_stress!(ts, u, x)
    state = _snapshot_solver_state(solver)
    design = state.design
    penalty_snapshot = state.penalty
    xmin_snapshot = state.xmin

    function pullback_fn(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Δ isa AbstractVector || throw(
            ArgumentError(
                "TrussStressFun rrule: expected an AbstractVector cotangent, got $(typeof(Δ)).",
            ),
        )
        _restore_solver_state!(solver, state)
        fill!(solver.rhs, zero(T))

        # Build the adjoint RHS from dσ_e/du for all elements.
        # σ_e = -(R_e · Ke_0_e · u_e)[1] / A_e
        # dσ_e/du = -(R_e · Ke_0_e)[1, :] / A_e
        for e in axes(cell_dofs, 2)
            Ke = rawmatrix(Kes[e])
            R = transf_matrices[e]
            for v in axes(Ke, 2)
                row = zero(T)
                for w in axes(Ke, 1)
                    row += R[1, w] * Ke[w, v]
                end
                solver.rhs[cell_dofs[v, e]] -= Δ[e] * row / As[e]
            end
        end

        _solve_restored_state!(solver, solver.rhs)
        λ = solver.lhs

        Δx = similar(design)
        for j in eachindex(design)
            _, dρ_dx = get_ρ_dρ(design[j], penalty_snapshot, xmin_snapshot)
            Ke = rawmatrix(Kes[j])
            energy = zero(T)
            for v in axes(Ke, 1)
                row = zero(T)
                for w in axes(Ke, 2)
                    row += Ke[v, w] * u.u[cell_dofs[w, j]]
                end
                energy += row * λ[cell_dofs[v, j]]
            end
            Δx[j] = -dρ_dx * energy
        end
        return NoTangent(), Tangent{typeof(x)}(; x=Δx)
    end

    return σ_val, pullback_fn
end
