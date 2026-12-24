"""
    TrussStressFun(solver; maxfevals=10^8)

Element-wise axial stress for truss problems. For a linear `GenericFEASolver`,
computes the microscopic small-strain axial stress from the solved nodal
displacements using the unpenalized base axial element stiffness
`E_e A_e / L_e`. For a `NonlinearFEASolver`, returns a
[`NonlinearTrussStressFun`](@ref), which evaluates the finite-deformation
nominal stress `∂W/∂λ`. Call as `ts(PseudoDensities(x))`; the function returns
the axial stress vector and differentiates with respect to the design.

For the linear solver the axial stress is computed as
`σ_e = -(R_e · Ke_0_e · u_e)[1] / A_e`, where `R_e` is the local-to-global
transformation matrix, `Ke_0_e` is the unpenalized element stiffness matrix,
and `A_e` is the cross-sectional area. The design enters through the penalized
global stiffness matrix and the resulting displacement `u`, not through a
direct density factor on the stress. Compressive stress is negative, tensile
stress is positive. See [Gavin2014](@cite) for the linear truss finite element
formulation.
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
    solver isa NonlinearFEASolver && return NonlinearTrussStressFun(solver; maxfevals)
    if maxfevals < 0
        throw(ArgumentError("TrussStressFun: maxfevals must be nonnegative."))
    end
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

"""
    NonlinearTrussStressFun(solver::NonlinearFEASolver; maxfevals=10^8)

Finite-deformation axial nominal (first Piola) stress for truss problems.
Call as `stress(PseudoDensities(x))`; the returned vector has one entry per
member, with tension positive and compression negative. At the solved
stretched length `l`, `λ = l / L₀` and

    σ_e = ∂W_e(λ) / ∂λ,

using the solver's truss material model (`TrussStVenantKirchhoff` by default).
The design enters through the nonlinear equilibrium displacement; there is no
direct density factor in the nominal stress. The reverse rule pulls the stress
cotangent through `NonlinearDisplacementFun`, so the equilibrium adjoint is
solved once per cotangent.
"""
mutable struct NonlinearTrussStressFun{
    T,Ts<:NonlinearFEASolver,Tu<:NonlinearDisplacementFun
} <: AbstractFunction{T}
    solver::Ts
    disp::Tu
    σ::Vector{T}
    fevals::Int
    maxfevals::Int
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearTrussStressFun)
    return println(io, "TopOpt nonlinear truss stress function")
end

function NonlinearTrussStressFun(solver::NonlinearFEASolver; maxfevals=10^8)
    solver.problem isa TrussProblem || throw(
        ArgumentError(
            "NonlinearTrussStressFun can only be used with TrussProblem. Got $(typeof(solver.problem)).",
        ),
    )
    maxfevals >= 0 ||
        throw(ArgumentError("NonlinearTrussStressFun: maxfevals must be nonnegative."))
    T = eltype(solver.u)
    ncells = getncells(solver.problem.ch.dh.grid)
    disp = NonlinearDisplacementFun(solver; maxfevals)
    return NonlinearTrussStressFun{T,typeof(solver),typeof(disp)}(
        solver, disp, _zeros_vector(T, ncells), 0, Int(maxfevals)
    )
end

function _nonlinear_truss_geometry(problem::TrussProblem, e::Integer, u_vec)
    xdim = TopOptProblems.getdim(problem)
    grid = problem.ch.dh.grid
    nodes = grid.cells[e].nodes
    T = float(promote_type(TopOptProblems.floattype(problem), eltype(u_vec)))
    X1 = grid.nodes[nodes[1]].x
    X2 = grid.nodes[nodes[2]].x
    L0 = norm(T[X2[c] - X1[c] for c in 1:xdim])
    isfinite(L0) && L0 > zero(T) || throw(
        ArgumentError("NonlinearTrussStressFun: bar $e has invalid reference length $L0."),
    )
    cell_dofs = problem.metadata.cell_dofs
    dofs = @view cell_dofs[:, e]
    x1 = T[convert(T, X1[c]) + convert(T, u_vec[dofs[c]]) for c in 1:xdim]
    x2 = T[convert(T, X2[c]) + convert(T, u_vec[dofs[xdim + c]]) for c in 1:xdim]
    lvec = x2 .- x1
    l = norm(lvec)
    isfinite(l) && l > zero(T) || throw(
        ArgumentError(
            "NonlinearTrussStressFun: bar $e has zero or non-finite current length $l."
        ),
    )
    return (xdim=xdim, L0=L0, stretch=l / L0, nvec=lvec ./ l, dofs=dofs)
end

function _nonlinear_truss_stress!(ts::NonlinearTrussStressFun, u, x::PseudoDensities)
    solver = ts.solver
    problem = solver.problem
    u_vec = hasproperty(u, :u) ? u.u : u
    ncells = getncells(problem.ch.dh.grid)
    length(x.x) == ncells || throw(
        DimensionMismatch(
            "NonlinearTrussStressFun: expected $ncells design variables, got $(length(x.x)).",
        ),
    )
    length(u_vec) == length(solver.u) || throw(
        DimensionMismatch(
            "NonlinearTrussStressFun: expected $(length(solver.u)) displacement DOFs, got $(length(u_vec)).",
        ),
    )
    for e in 1:ncells
        geom = _nonlinear_truss_geometry(problem, e, u_vec)
        model_e = TopOpt.FEA._model_for_element(problem, solver.model, e)
        ts.σ[e] = convert(
            eltype(ts.σ), TopOptProblems.truss_axial_force_scalar(model_e, geom.stretch)
        )
    end
    return copy(ts.σ)
end

function (ts::NonlinearTrussStressFun{T})(x::PseudoDensities) where {T}
    ts.fevals >= ts.maxfevals && throw(
        ArgumentError(
            "NonlinearTrussStressFun: maximum number of function evaluations ($(ts.maxfevals)) exceeded.",
        ),
    )
    ts.fevals += 1
    u = ts.disp(x)
    return _nonlinear_truss_stress!(ts, u, x)
end

function (ts::NonlinearTrussStressFun)(x::AbstractVector)
    @warn "A vector input was passed in to the nonlinear truss stress function. It will be assumed to be the filtered, unpenalized and uninterpolated pseudo-densities. Please use the `PseudoDensities` constructor to wrap the input vector to avoid ambiguity."
    return ts(PseudoDensities(x))
end

function ChainRulesCore.rrule(ts::NonlinearTrussStressFun{T}, x::PseudoDensities) where {T}
    ts.fevals >= ts.maxfevals && throw(
        ArgumentError(
            "NonlinearTrussStressFun: maximum number of function evaluations ($(ts.maxfevals)) exceeded.",
        ),
    )
    ts.fevals += 1
    u, disp_pullback = ChainRulesCore.rrule(ts.disp, x)
    σ_val = _nonlinear_truss_stress!(ts, u, x)
    u_vec = copy(u.u)
    solver = ts.solver
    problem = solver.problem
    ncells = getncells(problem.ch.dh.grid)
    return σ_val,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Δ isa AbstractVector || throw(
            ArgumentError(
                "NonlinearTrussStressFun rrule: expected an AbstractVector cotangent, got $(typeof(Δ)).",
            ),
        )
        length(Δ) == ncells || throw(
            DimensionMismatch(
                "NonlinearTrussStressFun rrule: cotangent has length $(length(Δ)); expected $ncells.",
            ),
        )
        gu = _zeros_vector(T, length(u_vec))
        for e in 1:ncells
            Δe = convert(T, Δ[e])
            iszero(Δe) && continue
            geom = _nonlinear_truss_geometry(problem, e, u_vec)
            model_e = TopOpt.FEA._model_for_element(problem, solver.model, e)
            Pprime = TopOptProblems.truss_axial_tangent_scalar(model_e, geom.stretch)
            coef = Δe * convert(T, Pprime) / convert(T, geom.L0)
            for c in 1:(geom.xdim)
                gu[geom.dofs[c]] -= coef * convert(T, geom.nvec[c])
                gu[geom.dofs[geom.xdim + c]] += coef * convert(T, geom.nvec[c])
            end
        end
        inner = disp_pullback(gu)
        gx = inner[2]
        gx isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        return NoTangent(), gx
    end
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
