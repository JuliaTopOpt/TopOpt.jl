"""
    NonlinearSolveRecord{T}

One accepted or retried load-step record in [`NonlinearFEASolver`](@ref).
`load_factor` is the converged load factor, `newton_iters` the Newton
iterations used, `residual_norm` the free-DOF residual norm, and `cutbacks`
the number of step reductions attempted for this load increment.
"""
struct NonlinearSolveRecord{T}
    load_factor::T
    newton_iters::Int
    residual_norm::T
    cutbacks::Int
end

"""
    NonlinearFEASolver(problem; model=nothing, penalty=nothing, xmin=nothing,
        load_steps=10, newton_tol=nothing, newton_maxiter=25, springs=[],
        adaptive_load_steps=true, max_cutbacks=8, min_load_increment=nothing,
        quad_order=default_quad_order(problem), strain_energy_interpolation=nothing)

Newton–Raphson finite-element solver for geometrically nonlinear continuum and
truss problems. The solver uses a total-Lagrangian formulation: the reference
configuration is the problem grid, the displacement `u` is measured from it,
and the constitutive response is supplied by an
[`AbstractHyperelasticModel`](@ref) evaluated at the deformation gradient
`F = I + ∂u/∂X` (continuum) or the bar stretch `λ = l/L₀` (truss).

The design variables `vars` enter through the same SIMP-style density factor
`ρ_e = penalty(density(x_e, xmin))` as the linear solver. The residual is

    R(u, x) = Σ_e ρ_e r₀,e(u_e) + R_spring(u) - λ f_ext(x),

and `K_T = ∂R/∂u` is assembled from the consistent element tangents
`ρ_e ∂r₀,e/∂u_e`. External dead loads (`fixedload` plus penalized body loads)
are not differentiated with respect to material density except through their
body-load weight. Prescribed Dirichlet values are enforced by free-DOF
reduction rather than the linear solver's mean-diagonal trick; inhomogeneous
prescribed values scale with the load factor.

For a `TrussProblem`, `model=nothing` uses a
[`TrussStVenantKirchhoff`](@ref) material with each bar's Young's modulus from
the problem. Passing an explicit model uses that model for every bar. For a
continuum problem, `model=nothing` constructs
[`StVenantKirchhoff`](@ref) from the problem's `E`, `ν`, and plane-stress
setting. The default is `penalty = PowerPenaltyFun(1)` and `xmin = 1/1000`,
matching `FEASolver`.

Load stepping starts with `load_steps` equal increments of the load factor. A
failed Newton step rolls back the load factor; when `adaptive_load_steps=true`
the increment is halved up to `max_cutbacks` times. Failures after that throw a
descriptive `ArgumentError` rather than silently returning an unconverged
state. `springs` is a collection of `(dof, stiffness)` pairs added to the
residual and tangent, useful for stabilizing compliant-mechanism and SAND
models and for modeling elastic supports.

Set `strain_energy_interpolation=true` (or a
[`StrainEnergyInterpolation`](@ref)) to blend the finite-strain element energy
with the linearized energy in low-density elements, avoiding distorted void
elements during large-displacement topology optimization. The switch depends
on the element SIMP density factor and is differentiated in the nonlinear
adjoints.

See [BuhlPetersenSigmund2000](@cite) and [BrunsTortorelli2001](@cite) for
geometrically nonlinear topology optimization and finite-strain analysis
formulations.
"""
mutable struct NonlinearFEASolver{
    T,
    TP<:StiffnessTopOptProblem,
    TM,
    TE<:ElementFEAInfo,
    TCache,
    TMat<:SparseMatrixCSC{T,Int},
    TSEI,
} <: AbstractFEASolver
    problem::TP
    model::TM
    elementinfo::TE
    u::Vector{T}
    vars::Vector{T}
    penalty::AbstractPenalty{T}
    prev_penalty::AbstractPenalty{T}
    xmin::T
    free_dofs::Vector{Int}
    fixed_dofs::Vector{Int}
    fixed_values::Vector{T}
    fixed_load::Vector{T}
    external_load::Vector{T}
    tangent::TMat
    residual::Vector{T}
    springs::Vector{Tuple{Int,T}}
    element_residuals::Vector{Vector{T}}
    element_unpenalized_residuals::Vector{Vector{T}}
    element_residual_design_factors::Vector{Vector{T}}
    element_linear_tangents::Vector{Matrix{T}}
    element_energy_switch::Vector{T}
    element_tangents::Vector{Matrix{T}}
    strain_energy_interpolation::TSEI
    cell_cache::TCache
    converged::Bool
    newton_iters::Int
    load_steps::Int
    load_factor::T
    newton_tol::T
    newton_maxiter::Int
    adaptive_load_steps::Bool
    max_cutbacks::Int
    min_load_increment::T
    history::Vector{NonlinearSolveRecord{T}}
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearFEASolver)
    return println(io, "TopOpt nonlinear finite-element solver")
end

# Explicit return types keep zeros(T, ...) from widening to a union when T is a
# type parameter.
function _nonlinear_zeros_vector(::Type{T}, n::Integer) where {T}
    return zeros(T, Int(n))::Vector{T}
end

function _nonlinear_zeros_matrix(::Type{T}, m::Integer, n::Integer) where {T}
    return zeros(T, Int(m), Int(n))::Matrix{T}
end

function NonlinearFEASolver(
    problem::StiffnessTopOptProblem;
    model=nothing,
    penalty=nothing,
    xmin=nothing,
    load_steps::Integer=10,
    newton_tol=nothing,
    newton_maxiter::Integer=25,
    springs=Tuple{Int,<:Real}[],
    adaptive_load_steps::Bool=true,
    max_cutbacks::Integer=8,
    min_load_increment=nothing,
    quad_order=default_quad_order(problem),
    strain_energy_interpolation=nothing,
)
    load_steps >= 1 || throw(
        ArgumentError("NonlinearFEASolver: load_steps must be positive; got $load_steps."),
    )
    newton_maxiter >= 1 || throw(
        ArgumentError(
            "NonlinearFEASolver: newton_maxiter must be positive; got $newton_maxiter."
        ),
    )
    max_cutbacks >= 0 || throw(
        ArgumentError(
            "NonlinearFEASolver: max_cutbacks must be nonnegative; got $max_cutbacks."
        ),
    )
    _validate_nonlinear_model(problem, model)
    T = TopOptProblems.floattype(problem)
    if penalty === nothing
        penalty_t = PowerPenaltyFun{T}(1)
    elseif penalty isa AbstractPenalty
        penalty_t = _convert_penalty(T, penalty)
    else
        throw(
            ArgumentError(
                "NonlinearFEASolver: penalty must be an AbstractPenalty or nothing, got $(typeof(penalty)).",
            ),
        )
    end
    xmin_t = xmin === nothing ? T(1) / 1000 : convert(T, xmin)
    isfinite(xmin_t) && xmin_t >= zero(T) || throw(
        ArgumentError(
            "NonlinearFEASolver: xmin must be finite and nonnegative; got $xmin."
        ),
    )
    tol_t = newton_tol === nothing ? convert(T, 1e-8) : convert(T, newton_tol)
    isfinite(tol_t) && tol_t > zero(T) || throw(
        ArgumentError(
            "NonlinearFEASolver: newton_tol must be positive and finite; got $newton_tol.",
        ),
    )
    min_inc_t =
        min_load_increment === nothing ? convert(T, 1e-6) : convert(T, min_load_increment)
    isfinite(min_inc_t) && min_inc_t > zero(T) || throw(
        ArgumentError(
            "NonlinearFEASolver: min_load_increment must be positive and finite; got $min_load_increment.",
        ),
    )
    ch = problem.ch
    n = TopOptProblems.ndofs(ch.dh)
    fixed_dofs = copy(ch.prescribed_dofs)
    fixed_values = convert(Vector{T}, copy(ch.inhomogeneities))
    length(fixed_values) == length(fixed_dofs) || throw(
        DimensionMismatch(
            "NonlinearFEASolver: prescribed DOFs and values have lengths $(length(fixed_dofs)) and $(length(fixed_values)).",
        ),
    )
    fixed_set = Set(fixed_dofs)
    free_dofs = Int[d for d in 1:n if !(d in fixed_set)]
    u = _nonlinear_zeros_vector(T, n)
    elementinfo = ElementFEAInfo(problem, quad_order, Val{:Static})
    fixed_load = convert(Vector{T}, copy(elementinfo.fixedload))
    external_load = copy(fixed_load)
    tangent = _raw_sparse_matrix(problem, T)
    spring_vec = Tuple{Int,T}[]
    for (d, k) in springs
        1 <= d <= n ||
            throw(ArgumentError("NonlinearFEASolver: spring DOF $d is outside 1:$n."))
        kt = convert(T, k)
        isfinite(kt) && kt >= zero(T) || throw(
            ArgumentError(
                "NonlinearFEASolver: spring stiffness must be finite and nonnegative; got $k.",
            ),
        )
        push!(spring_vec, (Int(d), kt))
    end
    cell_dofs = problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    nel = size(cell_dofs, 2)
    seei = _normalize_strain_energy_interpolation(strain_energy_interpolation, T)
    if seei !== nothing && problem isa TrussProblem
        throw(
            ArgumentError(
                "NonlinearFEASolver: strain_energy_interpolation is only implemented for continuum problems; got TrussProblem.",
            ),
        )
    end
    element_residuals = [_nonlinear_zeros_vector(T, nloc) for _ in 1:nel]
    element_unpenalized_residuals = [_nonlinear_zeros_vector(T, nloc) for _ in 1:nel]
    element_residual_design_factors = [_nonlinear_zeros_vector(T, nloc) for _ in 1:nel]
    element_linear_tangents = Matrix{T}[]
    element_energy_switch = ones(T, nel)
    element_tangents = [_nonlinear_zeros_matrix(T, nloc, nloc) for _ in 1:nel]
    cell_cache =
        problem isa TrussProblem ? nothing : CellCache(ch.dh, UpdateFlags(; dofs=false))
    if seei !== nothing
        cell_cache isa CellCache || throw(
            ArgumentError(
                "NonlinearFEASolver: strain_energy_interpolation requires a continuum cell cache.",
            ),
        )
        for e in 1:nel
            ue0 = _nonlinear_zeros_vector(T, nloc)
            _, k0 = _unpenalized_element_response(
                problem, model, e, ue0, elementinfo.cellvalues, cell_cache
            )
            push!(element_linear_tangents, Matrix{T}(k0))
        end
    end
    return NonlinearFEASolver{
        T,
        typeof(problem),
        typeof(model),
        typeof(elementinfo),
        typeof(cell_cache),
        typeof(tangent),
        typeof(seei),
    }(
        problem,
        model,
        elementinfo,
        u,
        ones(T, nel),
        penalty_t,
        deepcopy(penalty_t),
        xmin_t,
        free_dofs,
        fixed_dofs,
        fixed_values,
        fixed_load,
        external_load,
        tangent,
        _nonlinear_zeros_vector(T, n),
        spring_vec,
        element_residuals,
        element_unpenalized_residuals,
        element_residual_design_factors,
        element_linear_tangents,
        element_energy_switch,
        element_tangents,
        seei,
        cell_cache,
        false,
        0,
        Int(load_steps),
        zero(T),
        tol_t,
        Int(newton_maxiter),
        adaptive_load_steps,
        Int(max_cutbacks),
        min_inc_t,
        NonlinearSolveRecord{T}[],
    )
end

Utilities.getpenalty(solver::NonlinearFEASolver) = solver.penalty
Utilities.getprevpenalty(solver::NonlinearFEASolver) = solver.prev_penalty
function Utilities.setpenalty!(solver::NonlinearFEASolver, p)
    T = eltype(solver.vars)
    previous = deepcopy(solver.penalty)
    if p isa AbstractPenalty
        solver.penalty = _convert_penalty(T, p)
    elseif p isa Number
        setpenalty!(solver.penalty, convert(T, p))
    else
        throw(
            ArgumentError(
                "setpenalty!: expected an AbstractPenalty or a number, got $(typeof(p))."
            ),
        )
    end
    solver.prev_penalty = previous
    return solver
end

function _default_continuum_model(problem::StiffnessTopOptProblem)
    return TopOptProblems.StVenantKirchhoff(
        TopOptProblems.getE(problem),
        TopOptProblems.getν(problem);
        planestress=TopOptProblems.getplanestress(problem),
    )
end

function _model_for_element(problem::TrussProblem, model, e::Integer)
    model === nothing &&
        return TopOptProblems.TrussStVenantKirchhoff(TopOptProblems.getE(problem)[e])
    return model
end
function _model_for_element(problem::StiffnessTopOptProblem, model, e::Integer)
    model === nothing && return _default_continuum_model(problem)
    return model
end

function _raw_sparse_matrix(problem::StiffnessTopOptProblem, ::Type{T}) where {T}
    K = TopOptProblems.initialize_K(problem)
    raw = K isa Symmetric ? K.data : K
    raw isa SparseMatrixCSC || throw(
        ArgumentError(
            "NonlinearFEASolver requires a sparse tangent matrix; got $(typeof(raw))."
        ),
    )
    return convert(SparseMatrixCSC{T,Int}, copy(raw))
end

function _validate_nonlinear_model(problem::StiffnessTopOptProblem, model)
    if problem isa TrussProblem
        if model !== nothing && !(model isa TopOptProblems.AbstractHyperelasticModel)
            throw(
                ArgumentError(
                    "NonlinearFEASolver: truss model must be nothing or an AbstractHyperelasticModel; got $(typeof(model)).",
                ),
            )
        end
    else
        if model isa TopOptProblems.TrussStVenantKirchhoff
            throw(
                ArgumentError(
                    "NonlinearFEASolver: TrussStVenantKirchhoff is a 1D bar model and cannot be used with a continuum problem.",
                ),
            )
        end
        if model !== nothing && !(model isa TopOptProblems.AbstractHyperelasticModel)
            throw(
                ArgumentError(
                    "NonlinearFEASolver: continuum model must be nothing or an AbstractHyperelasticModel; got $(typeof(model)).",
                ),
            )
        end
    end
    return nothing
end

function _unpenalized_element_response(
    problem::TrussProblem, model, e::Integer, ue::AbstractVector
)
    xdim = TopOptProblems.getdim(problem)
    nloc = 2 * xdim
    length(ue) == nloc || throw(
        DimensionMismatch(
            "Nonlinear truss element $e expects $nloc local DOFs, got $(length(ue))."
        ),
    )
    T = float(promote_type(TopOptProblems.floattype(problem), eltype(ue)))
    dh = TopOptProblems.getdh(problem)
    grid = dh.grid
    cell = grid.cells[e]
    nodes = cell.nodes
    length(nodes) == 2 ||
        throw(ArgumentError("NonlinearFEASolver: truss element $e must have two nodes."))
    X1 = grid.nodes[nodes[1]].x
    X2 = grid.nodes[nodes[2]].x
    L0 = norm(T[X2[c] - X1[c] for c in 1:xdim])
    isfinite(L0) && L0 > zero(T) || throw(
        ArgumentError(
            "NonlinearFEASolver: truss element $e has invalid reference length $L0."
        ),
    )
    A0 = convert(T, getA(problem)[e])
    isfinite(A0) && A0 > zero(T) ||
        throw(ArgumentError("NonlinearFEASolver: truss element $e has invalid area $A0."))
    x1 = [convert(T, X1[c]) + ue[c] for c in 1:xdim]
    x2 = [convert(T, X2[c]) + ue[xdim + c] for c in 1:xdim]
    lvec = x2 .- x1
    l = norm(lvec)
    isfinite(l) && l > zero(T) || throw(
        ArgumentError(
            "NonlinearFEASolver: truss element $e has zero or non-finite current length $l.",
        ),
    )
    stretch = l / L0
    nvec = lvec ./ l
    model_e = _model_for_element(problem, model, e)
    P = TopOptProblems.truss_axial_force_scalar(model_e, stretch)
    Pprime = TopOptProblems.truss_axial_tangent_scalar(model_e, stretch)
    force = A0 * P
    re = _nonlinear_zeros_vector(T, nloc)
    for c in 1:xdim
        re[c] = -force * nvec[c]
        re[xdim + c] = force * nvec[c]
    end
    # M = dN/du₂ = A₀(P'(λ)/L₀ n nᵀ + P/l (I - n nᵀ)); the 2×2 nodal
    # blocks of the symmetric element tangent are [M -M; -M M].
    c_axial = A0 * (Pprime / L0 - P / l)
    c_trans = A0 * (P / l)
    M = Matrix{T}(undef, xdim, xdim)
    for j in 1:xdim, i in 1:xdim
        δij = i == j ? one(T) : zero(T)
        M[i, j] = c_axial * nvec[i] * nvec[j] + c_trans * δij
    end
    ke = _nonlinear_zeros_matrix(T, nloc, nloc)
    for j in 1:xdim, i in 1:xdim
        ke[i, j] = M[i, j]
        ke[i, xdim + j] = -M[i, j]
        ke[xdim + i, j] = -M[i, j]
        ke[xdim + i, xdim + j] = M[i, j]
    end
    return re, ke
end

function _unpenalized_element_response(
    problem::StiffnessTopOptProblem,
    model,
    e::Integer,
    ue::AbstractVector,
    cellvalues::Ferrite.CellValues,
    cell_cache::Ferrite.CellCache,
)
    T = float(promote_type(TopOptProblems.floattype(problem), eltype(ue)))
    dim = TopOptProblems.getdim(problem)
    dim in (2, 3) || throw(
        ArgumentError(
            "NonlinearFEASolver: continuum problems must be 2D or 3D; got dim=$dim."
        ),
    )
    Ferrite.reinit!(cell_cache, e)
    Ferrite.reinit!(cellvalues, cell_cache)
    nbase = Ferrite.getnbasefunctions(cellvalues)
    nloc = dim * nbase
    length(ue) == nloc || throw(
        DimensionMismatch(
            "Nonlinear continuum element $e expects $nloc local DOFs, got $(length(ue)).",
        ),
    )
    re = _nonlinear_zeros_vector(T, nloc)
    ke = _nonlinear_zeros_matrix(T, nloc, nloc)
    model_e = _model_for_element(problem, model, e)
    for q in 1:Ferrite.getnquadpoints(cellvalues)
        dΩ = convert(T, Ferrite.getdetJdV(cellvalues, q))
        grads = [Ferrite.shape_gradient(cellvalues, q, a) for a in 1:nbase]
        F = Matrix{T}(I, dim, dim)
        for a in 1:nbase
            g = grads[a]
            for c in 1:dim, i in 1:dim
                F[c, i] += ue[(a - 1) * dim + c] * convert(T, g[i])
            end
        end
        P, A = TopOptProblems._hyperelastic_derivatives(model_e, F)
        for a in 1:nbase
            gNa = grads[a]
            for c in 1:dim
                row = (a - 1) * dim + c
                acc = zero(T)
                for i in 1:dim
                    acc += convert(T, P[c, i]) * convert(T, gNa[i])
                end
                re[row] += acc * dΩ
                for b in 1:nbase
                    gNb = grads[b]
                    for d in 1:dim
                        col = (b - 1) * dim + d
                        s = zero(T)
                        for i in 1:dim, j in 1:dim
                            # F[c, i] is at column-major index (i-1)*dim + c.
                            s +=
                                convert(T, A[(i - 1) * dim + c, (j - 1) * dim + d]) *
                                convert(T, gNa[i]) *
                                convert(T, gNb[j])
                        end
                        ke[row, col] += s * dΩ
                    end
                end
            end
        end
    end
    return re, ke
end

function _assemble_external_load!(s::NonlinearFEASolver{T}) where {T}
    copyto!(s.external_load, s.fixed_load)
    fes = s.elementinfo.fes
    any_body = any(fe -> any(x -> !iszero(x), fe), fes)
    any_body || return s.external_load
    cell_dofs = s.problem.metadata.cell_dofs
    for e in axes(cell_dofs, 2)
        fe = fes[e]
        any(x -> !iszero(x), fe) || continue
        px = convert(T, TopOptProblems._element_density(s.vars[e], getpenalty(s), s.xmin))
        for l in axes(cell_dofs, 1)
            val = fe[l]
            iszero(val) && continue
            s.external_load[cell_dofs[l, e]] += px * convert(T, val)
        end
    end
    return s.external_load
end

function _solver_element_response(s::NonlinearFEASolver, e::Integer, ue::AbstractVector)
    if s.problem isa TrussProblem
        return _unpenalized_element_response(s.problem, s.model, e, ue)
    else
        return _unpenalized_element_response(
            s.problem, s.model, e, ue, s.elementinfo.cellvalues, s.cell_cache
        )
    end
end

function _nonlinear_element_state(
    solver::NonlinearFEASolver,
    e::Integer,
    ue::AbstractVector,
    xe,
    ::Type{T};
    need_tangent_design_factor::Bool=false,
    penalty=getpenalty(solver),
    xmin=solver.xmin,
) where {T}
    local_ue = T[convert(T, ue[i]) for i in eachindex(ue)]
    px_val, dpx_val = get_ρ_dρ(xe, penalty, xmin)
    px = convert(T, px_val)
    dpx = convert(T, dpx_val)
    if solver.strain_energy_interpolation === nothing
        re0, ke0 = _solver_element_response(solver, e, local_ue)
        return (
            px=px,
            dpx=dpx,
            re0=re0,
            ke0=ke0,
            design_factor=re0,
            tangent_design_factor=ke0,
            gamma=one(T),
        )
    end
    sei = solver.strain_energy_interpolation
    γ_raw, dγ_raw = _strain_energy_switch(px, sei)
    γ = convert(T, γ_raw)
    dγ_dpx = convert(T, dγ_raw)
    re_nl, ke_nl = _solver_element_response(solver, e, γ .* local_ue)
    KL0 = solver.element_linear_tangents[e]
    KL = T === eltype(KL0) ? KL0 : Matrix{T}(KL0)
    rL = KL * local_ue
    γ2 = γ * γ
    one_minus_γ2 = one(T) - γ2
    re0 = γ .* re_nl .+ one_minus_γ2 .* rL
    ke0 = γ2 .* ke_nl .+ one_minus_γ2 .* KL
    dr_dgamma = re_nl .+ γ .* (ke_nl * local_ue) .- (2 * γ) .* rL
    design_factor = re0 .+ (px * dγ_dpx) .* dr_dgamma
    tangent_design_factor = ke0
    if need_tangent_design_factor
        h = convert(T, 1e-6)
        _, ke_nl_plus = _solver_element_response(solver, e, (γ + h) .* local_ue)
        _, ke_nl_minus = _solver_element_response(solver, e, (γ - h) .* local_ue)
        dke_dgamma =
            (2 * γ) .* ke_nl .+ γ2 .* ((ke_nl_plus .- ke_nl_minus) ./ (2h)) .- (2 * γ) .* KL
        tangent_design_factor = ke0 .+ (px * dγ_dpx) .* dke_dgamma
    end
    return (
        px=px,
        dpx=dpx,
        re0=re0,
        ke0=ke0,
        design_factor=design_factor,
        tangent_design_factor=tangent_design_factor,
        gamma=γ,
    )
end

function _assemble_element_tangent!(::Nothing, dofs, ke)
    return nothing
end

function _assemble_element_tangent!(assembler::Ferrite.CSCAssembler, dofs, ke)
    Ferrite.assemble!(assembler, dofs, ke)
    return nothing
end

"""
    _nonlinear_residual_and_tangent!(solver, u, load_factor; assemble_tangent=true)

Evaluate the residual `R = f_int + f_spring - load_factor * f_ext` and, when
requested, the consistent tangent `K_T` at displacement `u` and the solver's
current design `solver.vars`. The per-element residuals/tangents are cached on
the solver (`element_residuals`, `element_unpenalized_residuals`,
`element_tangents`). Prescribed DOFs remain included in the full residual and
tangent; Newton solves only on `solver.free_dofs`.
"""
function _nonlinear_residual_and_tangent!(
    s::NonlinearFEASolver{T}, u::AbstractVector, load_factor; assemble_tangent::Bool=true
) where {T}
    length(u) == length(s.u) || throw(
        DimensionMismatch(
            "_nonlinear_residual_and_tangent!: expected $(length(s.u)) DOFs, got $(length(u)).",
        ),
    )
    cell_dofs = s.problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    Tk = T
    _assemble_external_load!(s)
    r = _nonlinear_zeros_vector(Tk, length(u))
    Kraw = s.tangent
    assemble_tangent && (Kraw.nzval .= 0)
    assembler = assemble_tangent ? Ferrite.start_assemble(Kraw; fillzero=false) : nothing
    for e in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, e]
        ue = Vector{Tk}(undef, nloc)
        for i in 1:nloc
            ue[i] = convert(Tk, u[dofs[i]])
        end
        px_val, dpx_val = get_ρ_dρ(s.vars[e], getpenalty(s), s.xmin)
        px = convert(Tk, px_val)
        dpx = convert(Tk, dpx_val)
        if s.strain_energy_interpolation === nothing
            re0, ke0 = _solver_element_response(s, e, ue)
            design_factor = re0
            s.element_energy_switch[e] = one(Tk)
        else
            sei = s.strain_energy_interpolation
            γ_raw, dγ_raw = _strain_energy_switch(px, sei)
            γ = convert(Tk, γ_raw)
            dγ_dpx = convert(Tk, dγ_raw)
            s.element_energy_switch[e] = γ
            re_nl, ke_nl = _solver_element_response(s, e, γ .* ue)
            KL = s.element_linear_tangents[e]
            rL = KL * ue
            γ2 = γ * γ
            one_minus_γ2 = one(Tk) - γ2
            re0 = γ .* re_nl .+ one_minus_γ2 .* rL
            ke0 = γ2 .* ke_nl .+ one_minus_γ2 .* KL
            dr_dgamma = re_nl .+ γ .* (ke_nl * ue) .- (2 * γ) .* rL
            design_factor = re0 .+ (px * dγ_dpx) .* dr_dgamma
        end
        s.element_unpenalized_residuals[e] .= re0
        s.element_residual_design_factors[e] .= design_factor
        re = px .* re0
        ke = px .* ke0
        s.element_residuals[e] .= re
        s.element_tangents[e] .= ke
        for i in 1:nloc
            r[dofs[i]] += re[i]
        end
        if assemble_tangent
            _assemble_element_tangent!(assembler, dofs, ke)
        end
    end
    for (d, k) in s.springs
        r[d] += k * u[d]
        if assemble_tangent
            Kraw[d, d] += k
        end
    end
    for i in eachindex(r)
        r[i] -= load_factor * s.external_load[i]
    end
    copyto!(s.residual, r)
    return s.residual, s.tangent
end

struct _NonlinearStepFailure <: Exception
    message::String
end
Base.showerror(io::IO, err::_NonlinearStepFailure) = print(io, err.message)

function _solve_reduced_tangent_system(
    Kff::AbstractMatrix{T}, rhs::AbstractVector
) where {T}
    all(isfinite, Kff) ||
        throw(_NonlinearStepFailure("tangent matrix contains non-finite entries"))
    n = size(Kff, 1)
    sparse_path = Kff isa SparseMatrixCSC && n >= 256
    if sparse_path
        Ksym = Kff
        fact = cholesky(Symmetric(Ksym); check=false)
        if issuccess(fact)
            Δ = -(fact \ rhs)
        else
            fact_lu = lu(Ksym; check=false)
            Δ = try
                -(fact_lu \ rhs)
            catch err
                throw(
                    _NonlinearStepFailure(
                        "tangent matrix is singular or factorization failed ($(sprint(showerror, err)))",
                    ),
                )
            end
        end
    else
        A = Matrix(Kff)
        Ksym = Matrix(Symmetric((A .+ transpose(A)) ./ 2))
        fact = cholesky(Symmetric(Ksym); check=false)
        if issuccess(fact)
            Δ = -(fact \ rhs)
        else
            fact_lu = lu(Ksym; check=false)
            Δ = try
                -(fact_lu \ rhs)
            catch err
                throw(
                    _NonlinearStepFailure(
                        "tangent matrix is singular or factorization failed ($(sprint(showerror, err)))",
                    ),
                )
            end
        end
    end
    all(isfinite, Δ) ||
        throw(_NonlinearStepFailure("Newton increment contains non-finite entries"))
    return Δ
end

function _newton_solve_step!(
    s::NonlinearFEASolver{T},
    u::Vector{T},
    load_factor;
    newton_tol::T=s.newton_tol,
    newton_maxiter::Int=s.newton_maxiter,
) where {T}
    u = copy(u)
    for (d, v) in zip(s.fixed_dofs, s.fixed_values)
        u[d] = load_factor * v
    end
    r, K = _nonlinear_residual_and_tangent!(s, u, load_factor)
    free = s.free_dofs
    fscale = max(norm((load_factor .* s.external_load)[free]), one(T))
    tol = newton_tol * fscale
    iters = 0
    converged = norm(r[free]) <= tol
    while !converged && iters < newton_maxiter
        iters += 1
        rfree = collect(r[free])
        norm_r = norm(rfree)
        Kff = K[free, free]
        Δ = _solve_reduced_tangent_system(Kff, rfree)
        α = one(T)
        accepted = false
        u_trial = copy(u)
        r_trial = r
        K_trial = K
        for _ in 1:30
            u_trial .= u
            u_trial[free] .+= α .* Δ
            r_try = try
                _nonlinear_residual_and_tangent!(s, u_trial, load_factor)
            catch err
                err isa ArgumentError || rethrow()
                (α *= T(0.5); nothing)
            end
            if r_try !== nothing
                r_trial, K_trial = r_try
                if all(isfinite, r_trial[free]) && norm(r_trial[free]) < norm_r
                    accepted = true
                    break
                end
            end
            α *= T(0.5)
        end
        accepted || throw(
            _NonlinearStepFailure(
                "Newton line search failed at iteration $iters (residual norm $norm_r at load factor $load_factor)",
            ),
        )
        u .= u_trial
        r = r_trial
        K = K_trial
        converged = norm(r[free]) <= tol
    end
    converged || throw(
        _NonlinearStepFailure(
            "Newton did not converge in $newton_maxiter iterations (residual norm $(norm(r[free])) at load factor $load_factor, tolerance $tol)",
        ),
    )
    r, K = _nonlinear_residual_and_tangent!(s, u, load_factor)
    return u, r, K, iters, norm(r[free])
end

"""
    solve_nonlinear!(solver, load_factor=one(T); initial_u=nothing)

Solve the nonlinear equilibrium `R(u, x) = 0` at the requested `load_factor`
for the solver's current design variables `vars`. Returns `solver`. The
solution, residual, tangent, element caches, convergence flag, iteration
count, and load-step history are stored on `solver`. With adaptive load
stepping, failed steps are rolled back and retried with a halved load
increment.
"""
function solve_nonlinear!(
    s::NonlinearFEASolver{T}, load_factor::Real=one(T); initial_u=nothing
) where {T}
    target = convert(T, load_factor)
    isfinite(target) ||
        throw(ArgumentError("load_factor must be finite; got $load_factor."))
    target != zero(T) ||
        throw(ArgumentError("load_factor must be nonzero; got $load_factor."))
    n = length(s.u)
    u = _nonlinear_zeros_vector(T, n)
    if initial_u !== nothing
        length(initial_u) == n || throw(
            DimensionMismatch(
                "solve_nonlinear!: initial_u has length $(length(initial_u)); expected $n.",
            ),
        )
        copyto!(u, initial_u)
    end
    if s.load_steps < 1
        throw(ArgumentError("load_steps must be positive; got $(s.load_steps)."))
    end
    initial_delta = target / T(s.load_steps)
    delta = initial_delta
    λ = zero(T)
    total_iters = 0
    empty!(s.history)
    cutbacks = 0
    while abs(target - λ) > max(eps(T) * abs(target), T(1e-14))
        remaining = target - λ
        λ_trial = λ + sign(remaining) * min(abs(delta), abs(remaining))
        try
            u_trial, _, _, iters, rnorm = _newton_solve_step!(s, u, λ_trial)
            u = u_trial
            λ = λ_trial
            total_iters += iters
            push!(s.history, NonlinearSolveRecord(λ, iters, rnorm, cutbacks))
            cutbacks = 0
            delta = sign(initial_delta) * min(abs(initial_delta), abs(delta) * T(1.25))
        catch err
            err isa _NonlinearStepFailure || rethrow()
            cutbacks += 1
            if !s.adaptive_load_steps || cutbacks > s.max_cutbacks
                throw(
                    ArgumentError(
                        "NonlinearFEASolver: failed to converge at load factor $λ_trial: $(err.message). Increase load_steps or max_cutbacks.",
                    ),
                )
            end
            next_delta = delta / 2
            abs(next_delta) >= s.min_load_increment || throw(
                ArgumentError(
                    "NonlinearFEASolver: failed to converge at load factor $λ_trial: $(err.message). Load increment fell below min_load_increment=$(s.min_load_increment).",
                ),
            )
            delta = next_delta
        end
    end
    r, K = _nonlinear_residual_and_tangent!(s, u, target)
    copyto!(s.u, u)
    copyto!(s.residual, r)
    s.tangent = K
    s.converged = true
    s.newton_iters = total_iters
    s.load_factor = target
    return s
end

function (s::NonlinearFEASolver{T})() where {T}
    solve_nonlinear!(s, one(T))
    return nothing
end

function (s::NonlinearFEASolver)(load_factor::Real; kwargs...)
    return solve_nonlinear!(s, load_factor; kwargs...)
end

"""
    tangent_matrix(solver::NonlinearFEASolver; free=true)

Return the current consistent tangent stiffness as a dense `Symmetric` matrix,
restricted to the free DOFs when `free=true` (the default). Requires a prior
solve so `solver.tangent` is populated.
"""
function tangent_matrix(s::NonlinearFEASolver; free::Bool=true)
    full = s.tangent
    if free
        dofs = s.free_dofs
        return Symmetric(Matrix(full[dofs, dofs]))
    end
    return Symmetric(Matrix(full))
end

"""
    solve_tangent!(solver::NonlinearFEASolver, lhs, rhs; transpose_tangent=false)

Solve the linearized tangent system `K_T λ = rhs` (or `K_Tᵀ λ = rhs`) on the
free DOFs and write the result into `lhs` (zero on prescribed DOFs). Used by
nonlinear adjoint sensitivities and stability derivatives.
"""
function solve_tangent!(
    solver::NonlinearFEASolver{T}, lhs, rhs; transpose_tangent::Bool=false
) where {T}
    n = length(solver.u)
    length(lhs) == n || throw(
        DimensionMismatch("solve_tangent!: lhs has length $(length(lhs)); expected $n.")
    )
    length(rhs) == n || throw(
        DimensionMismatch("solve_tangent!: rhs has length $(length(rhs)); expected $n.")
    )
    free = solver.free_dofs
    Kff = solver.tangent[free, free]
    all(isfinite, Kff) ||
        throw(ArgumentError("solve_tangent!: tangent matrix contains non-finite entries."))
    rhs_free = collect(rhs[free])
    n = size(Kff, 1)
    sparse_path = Kff isa SparseMatrixCSC && n >= 256
    λ = try
        if sparse_path
            Ksym = transpose_tangent ? sparse(transpose(Kff)) : Kff
            fact = cholesky(Symmetric(Ksym); check=false)
            if issuccess(fact)
                fact \ rhs_free
            else
                fact_lu = lu(Ksym; check=false)
                fact_lu \ rhs_free
            end
        else
            A = transpose_tangent ? transpose(Matrix(Kff)) : Matrix(Kff)
            Ksym = Matrix(Symmetric((A .+ transpose(A)) ./ 2))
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
                "solve_tangent!: tangent matrix is singular or not factorable ($(sprint(showerror, err))).",
            ),
        )
    end
    all(isfinite, λ) || throw(
        ArgumentError("solve_tangent!: tangent solution contains non-finite entries.")
    )
    fill!(lhs, zero(eltype(lhs)))
    for (j, dof) in enumerate(free)
        lhs[dof] = convert(eltype(lhs), λ[j])
    end
    return nothing
end
