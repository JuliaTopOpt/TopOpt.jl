"""
    TrussStressFun(solver; maxfevals=10^8)

Element-wise macroscopic axial stress for truss problems. Computes the axial
stress in each truss member from the solved nodal displacements and the
penalized design. Call as `ts(PseudoDensities(x))`; the function returns the
axial stress vector and differentiates with respect to the design.

The axial stress is computed as `σ_e = -(R_e · Ke_e · u_e)[1] / A_e`, where
`R_e` is the local-to-global transformation matrix, `Ke_e` is the element
stiffness matrix, and `A_e` is the cross-sectional area. Compressive stress
is negative, tensile stress is positive. See [Gavin2014](@cite) for the
truss finite element formulation.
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
    T = eltype(solver.u)
    dim = TopOptProblems.getdim(solver.problem)
    dh = solver.problem.ch.dh
    N = getncells(dh.grid)
    σ = zeros(T, N)
    transf_matrices = Matrix{T}[]
    u_fn = DisplacementFun(solver; maxfevals)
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
displacement vector `σ`, compressive stress < 0, tensile stress > 0
"""
function _truss_stress!(ts::TrussStressFun, u::DisplacementResult, x::PseudoDensities)
    @unpack σ, transf_matrices, u_fn = ts
    @unpack global_dofs, solver = u_fn
    @unpack problem = solver
    dh = getdh(problem)
    As = getA(problem)
    @unpack Kes = solver.elementinfo
    ncells = getncells(dh.grid)
    ncells == length(x.x) || throw(
        DimensionMismatch("TrussStressFun: expected $(ncells) cells, got $(length(x.x))"),
    )
    for e in eachindex(x.x)
        # Ke = R' * K_local * R
        # F = R * (R' * K_local * R) * u
        celldofs!(global_dofs, dh, e)
        σ[e] = -(transf_matrices[e] * Kes[e] * u.u[global_dofs])[1] / As[e]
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

Adjoint-based differentiation. The stress σ_e = -(R_e · Ke_e · u_e)[1] / A_e
depends on x through both the penalized stiffness Ke_e = ρ(x)_e · Ke_0_e and the
displacement u = K⁻¹f. The pullback solves one adjoint system per evaluation.
"""
function ChainRulesCore.rrule(ts::TrussStressFun{T}, x::PseudoDensities) where {T}
    @unpack σ, transf_matrices, u_fn = ts
    @unpack global_dofs, solver = u_fn
    @unpack penalty, problem, xmin = solver
    dh = getdh(problem)
    As = getA(problem)
    @unpack Kes = solver.elementinfo

    # Forward pass: solve once, then evaluate the stress from that displacement.
    ts.fevals >= ts.maxfevals && throw(
        ArgumentError(
            "TrussStressFun: maximum number of function evaluations ($(ts.maxfevals)) exceeded.",
        ),
    )
    ts.fevals += 1
    u = u_fn(x)
    σ_val = _truss_stress!(ts, u, x)
    design = copy(x.x)
    u_vec = copy(u.u)
    penalty = copy(penalty)

    function pullback_fn(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        solver.vars .= design
        solver.penalty = copy(penalty)
        solver.xmin = xmin
        Δx = zeros(T, length(design))

        # Build the adjoint RHS from dσ_e/du for all elements.
        # σ_e = -(R_e · Ke_e · u_e)[1] / A_e
        # dσ_e/du[global_dofs] = -(R_e · Ke_e)[1, :] / A_e
        adj_rhs = zeros(T, length(u_vec))
        for e in eachindex(design)
            celldofs!(global_dofs, dh, e)
            Ke = rawmatrix(Kes[e])
            grad_u = (transf_matrices[e] * Ke)[1, :] / As[e]
            adj_rhs[global_dofs] .-= Δ[e] .* grad_u
        end

        # Factor the stiffness at this forward call's design for the adjoint.
        solver.rhs .= adj_rhs
        solver(false; assemble_f=false, rhs=solver.rhs, apply_inhomogeneous=false)
        λ = solver.lhs

        # Gradient assembly:
        # dσ_e/dx_j has two parts:
        #   1. Direct (only for e=j): -(R_e · Ke_0_e · u_e)[1] / A_e * dρ/dx
        #   2. Through u: Σ_e Δ_e * (dσ_e/du · du/dx_j)
        #      du/dx_j = -K⁻¹ · dρ/dx · Ke_0_j · u
        #      => adjoint term = -dρ/dx * dot(Ke_0_j · u_j, λ_j)
        for j in eachindex(design)
            _, dρ_dx = get_ρ_dρ(design[j], penalty, xmin)
            celldofs!(global_dofs, dh, j)
            Ke_0_u = rawmatrix(Kes[j]) * u_vec[global_dofs]
            adjoint = -dρ_dx * dot(Ke_0_u, λ[global_dofs])
            Δx[j] = adjoint
        end

        return NoTangent(), Tangent{typeof(x)}(; x=Δx)
    end

    return σ_val, pullback_fn
end
