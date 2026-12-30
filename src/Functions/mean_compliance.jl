"""
    MeanComplianceFun(problem::MultiLoad, solver::AbstractFEASolver; method=:exact_svd)

Mean compliance over the load cases of a `MultiLoad` problem. Returns the
average compliance across all load cases. The `method` keyword selects the
estimator. Supported values are `:exact`, `:exact_svd`, `:trace`/`:approx`, and
`:approx_svd`/`:svd_trace`.
"""
mutable struct MeanComplianceFun{
    T,TC<:ComplianceFun{T},TM,TS,Tg<:AbstractVector{T},TR<:AbstractMatrix{T}
} <: AbstractFunction{T}
    compliance::TC
    method::TM
    F::TS
    grad::Tg
    rhs_work::TR
    Y::TR
end

function MeanComplianceFun(
    problem::MultiLoad,
    solver::AbstractFEASolver;
    method=:exact_svd,
    sample_once=true,
    nv=nothing,
    V=nothing,
    sample_method=:hutch,
    rtol=nothing,
)
    # MeanComplianceFun is only valid for structural (LinearElasticity) problems
    solver.problem isa StiffnessTopOptProblem || throw(
        ArgumentError(
            "MeanComplianceFun can only be used with StiffnessTopOptProblem (structural mechanics). Got $(typeof(solver.problem))",
        ),
    )
    sample_method = _resolve_sample_method(sample_method)
    if method == :exact
        method = ExactMean(problem.F)
    elseif method == :exact_svd
        method = ExactSVDMean(problem.F; rtol)
    elseif method == :trace || method == :approx
        if V === nothing
            nv = nv === nothing ? 1 : nv
            method = TraceEstimationMean(problem.F, nv, sample_once, sample_method)
        else
            V isa AbstractMatrix || throw(
                ArgumentError(
                    "MeanComplianceFun: V must be an AbstractMatrix, got $(typeof(V))."
                ),
            )
            size(V, 1) == size(problem.F, 2) || throw(
                DimensionMismatch(
                    "MeanComplianceFun(:trace): V has $(size(V, 1)) rows, expected $(size(problem.F, 2)) (load scenarios).",
                ),
            )
            nv = nv === nothing ? size(V, 2) : nv
            _check_nv(nv)
            nv <= size(V, 2) || throw(
                DimensionMismatch(
                    "MeanComplianceFun(:trace): requested nv=$nv exceeds V's $(size(V, 2)) columns.",
                ),
            )
            method = TraceEstimationMean(
                problem.F, copy(view(V, :, 1:nv)), sample_once, sample_method
            )
        end
    elseif method in (:approx_svd, :svd_trace)
        if V === nothing
            nv = nv === nothing ? 1 : nv
            method = TraceEstimationSVDMean(problem.F, nv, sample_once, sample_method; rtol)
        else
            V isa AbstractMatrix || throw(
                ArgumentError(
                    "MeanComplianceFun: V must be an AbstractMatrix, got $(typeof(V))."
                ),
            )
            nv = nv === nothing ? size(V, 2) : nv
            _check_nv(nv)
            nv <= size(V, 2) || throw(
                DimensionMismatch(
                    "MeanComplianceFun(:svd_trace): requested nv=$nv exceeds V's $(size(V, 2)) columns.",
                ),
            )
            method = TraceEstimationSVDMean(
                problem.F, copy(view(V, :, 1:nv)), sample_once, sample_method; rtol
            )
        end
    else
        throw(
            ArgumentError(
                "Unsupported MeanComplianceFun method $(repr(method)); supported methods are :exact, :exact_svd, :trace, :approx, :approx_svd, and :svd_trace.",
            ),
        )
    end
    comp = ComplianceFun(solver)
    T = eltype(comp.grad)
    n = length(solver.u)
    ncols = if method isa ExactMean
        problem.F isa AbstractMatrix ? size(problem.F, 2) : 0
    elseif method isa ExactSVDMean
        size(method.US, 2)
    else
        size(method.V, 2)
    end
    defer_exact_load_check = method isa ExactMean && !(problem.F isa AbstractMatrix)
    if !defer_exact_load_check
        ncols > 0 || throw(
            ArgumentError(
                "MeanComplianceFun: method requires at least one right-hand side."
            ),
        )
    end
    rhs_work = zeros(T, n, ncols)
    Y = zeros(T, n, ncols)
    if method isa ExactMean
        problem.F isa AbstractMatrix && _assign_dense!(rhs_work, problem.F)
    elseif method isa ExactSVDMean
        _assign_dense!(rhs_work, method.US)
    end
    return MeanComplianceFun{
        T,typeof(comp),typeof(method),typeof(problem.F),typeof(comp.grad),typeof(rhs_work)
    }(
        comp, method, problem.F, similar(comp.grad), rhs_work, Y
    )
end

function _assign_dense!(dest::AbstractMatrix, src::AbstractMatrix)
    fill!(dest, zero(eltype(dest)))
    if src isa SparseMatrixCSC
        rows = rowvals(src)
        vals = nonzeros(src)
        for j in axes(src, 2)
            for idx in nzrange(src, j)
                dest[rows[idx], j] = vals[idx]
            end
        end
    else
        copyto!(dest, src)
    end
    return dest
end

function (ec::MeanComplianceFun{T})(x::PseudoDensities)::T where {T}
    solver = ec.compliance.solver
    length(x.x) == length(solver.vars) || throw(
        DimensionMismatch(
            "MeanComplianceFun: expected $(length(solver.vars)) design variables, got $(length(x.x)).",
        ),
    )
    copyto!(solver.vars, x.x)
    return compute_mean_compliance(ec, ec.method, solver.vars, ec.grad)
end
function ChainRulesCore.rrule(ec::MeanComplianceFun, x::PseudoDensities)
    out = ec(x)
    grad = copy(ec.grad)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        return (NoTangent(), Tangent{typeof(x)}(; x=Δ * grad))
    end
end

function _mean_workspaces(ec::MeanComplianceFun{T}, ncols::Int) where {T}
    n = length(ec.compliance.solver.u)
    if size(ec.rhs_work) == (n, ncols)
        return ec.rhs_work, ec.Y
    end
    return zeros(T, n, ncols), zeros(T, n, ncols)
end

function compute_mean_compliance(ec::MeanComplianceFun, ::ExactMean, x, grad)
    ec.F isa AbstractMatrix || throw(
        ArgumentError(
            "MeanComplianceFun: exact mean compliance requires problem.F to be an AbstractMatrix, got $(typeof(ec.F)).",
        ),
    )
    return compute_exact_ec(ec, x, grad, ec.F, size(ec.F, 2))
end
function compute_mean_compliance(ec::MeanComplianceFun, ex::ExactSVDMean, x, grad)
    return compute_exact_ec(ec, x, grad, ex.US, ex.n)
end
function compute_mean_compliance(ec::MeanComplianceFun, ap::TraceEstimationMean, x, grad)
    return compute_approx_ec(ec, x, grad, ap.F, ap.V, size(ap.F, 2))
end
function compute_mean_compliance(ec::MeanComplianceFun, ax::TraceEstimationSVDMean, x, grad)
    return compute_approx_ec(ec, x, grad, ax.US, ax.V, ax.n)
end

function _body_load_vector(solver, x_vec)
    elementinfo = solver.elementinfo
    fes = elementinfo.fes
    T = eltype(solver.u)
    body = zeros(T, length(solver.u))
    _has_body_force(fes) || return body
    cell_dofs = elementinfo.metadata.cell_dofs
    penalty = getpenalty(solver)
    xmin = solver.xmin
    for i in axes(cell_dofs, 2)
        ρe, _ = get_ρ_dρ(x_vec[i], penalty, xmin)
        fe = fes[i]
        for a in axes(fe, 1)
            body[cell_dofs[a, i]] += ρe * fe[a]
        end
    end
    return body
end

function compute_exact_ec(ec, x, grad, F, n)
    F isa AbstractMatrix || throw(
        ArgumentError(
            "compute_exact_ec: load matrix must be an AbstractMatrix, got $(typeof(F))."
        ),
    )
    solver = ec.compliance.solver
    x_vec = x isa PseudoDensities ? x.x : x
    length(x_vec) == length(solver.vars) || throw(
        DimensionMismatch(
            "compute_exact_ec: expected $(length(solver.vars)) design variables, got $(length(x_vec)).",
        ),
    )
    copyto!(solver.vars, x_vec)
    ncols = size(F, 2)
    rhs_work, Y = _mean_workspaces(ec, ncols)
    size(F, 1) == size(rhs_work, 1) || throw(
        DimensionMismatch(
            "compute_exact_ec: load matrix has $(size(F, 1)) rows, expected $(size(rhs_work, 1)) DOFs.",
        ),
    )
    has_body_force = ec.compliance.has_body_force || _has_body_force(solver.elementinfo.fes)
    if has_body_force && ec.method isa ExactSVDMean
        throw(
            ArgumentError(
                "ExactSVDMean does not support nonzero element loads; use method=:exact or zero the element loads.",
            ),
        )
    end
    if has_body_force
        _assign_dense!(rhs_work, F)
        body = _body_load_vector(solver, x_vec)
        rhs_solve = similar(rhs_work)
        for col in axes(rhs_solve, 2)
            for row in axes(rhs_solve, 1)
                rhs_solve[row, col] = rhs_work[row, col] + body[row]
            end
        end
        solver(; rhs=rhs_solve, lhs=Y, assemble_f=false)
    else
        prepared = if ec.method isa ExactMean
            F === ec.method.F
        elseif ec.method isa ExactSVDMean
            F === ec.method.US
        else
            false
        end
        prepared || _assign_dense!(rhs_work, F)
        solver(; rhs=rhs_work, lhs=Y, assemble_f=false)
    end
    return _mean_from_solutions!(ec, Y, n, x_vec, grad)
end

function compute_approx_ec(ec, x, grad, F, V, n)
    nv = size(V, 2)
    nv > 0 || throw(
        ArgumentError(
            "MeanComplianceFun: approximate compliance requires at least one probe column, got nv=0.",
        ),
    )
    solver = ec.compliance.solver
    x_vec = x isa PseudoDensities ? x.x : x
    length(x_vec) == length(solver.vars) || throw(
        DimensionMismatch(
            "compute_approx_ec: expected $(length(solver.vars)) design variables, got $(length(x_vec)).",
        ),
    )
    if ec.compliance.has_body_force || _has_body_force(solver.elementinfo.fes)
        throw(
            ArgumentError(
                "Approximate mean-compliance estimators do not support nonzero element loads; use method=:exact or zero the element loads.",
            ),
        )
    end
    copyto!(solver.vars, x_vec)
    ec.method.sample_once || ec.method.sample_method(V)
    rhs_work, Y = _mean_workspaces(ec, nv)
    size(F, 1) == size(rhs_work, 1) || throw(
        DimensionMismatch(
            "compute_approx_ec: load matrix has $(size(F, 1)) rows, expected $(size(rhs_work, 1)) DOFs.",
        ),
    )
    size(F, 2) == size(V, 1) || throw(
        DimensionMismatch(
            "compute_approx_ec: load matrix has $(size(F, 2)) columns, but probe matrix has $(size(V, 1)) rows.",
        ),
    )
    mul!(rhs_work, F, V)
    solver(; rhs=rhs_work, lhs=Y, assemble_f=false)
    return _mean_from_solutions!(ec, Y, nv * n, x_vec, grad)
end

function _element_matrix_bilinear_energy(Ke, cell_dofs, i, Y, col)
    T = promote_type(eltype(Ke), eltype(Y))
    s = zero(T)
    for w in axes(Ke, 2)
        dw = cell_dofs[w, i]
        yw = Y[dw, col]
        s += Ke[w, w] * yw * yw
        for v in axes(Ke, 1)
            v < w || continue
            s += 2 * Ke[v, w] * Y[cell_dofs[v, i], col] * yw
        end
    end
    return s
end

function _mean_from_solutions!(ec, Y, denom, x, grad)
    solver = ec.compliance.solver
    elementinfo = solver.elementinfo
    cell_dofs = elementinfo.metadata.cell_dofs
    Kes = elementinfo.Kes
    penalty = getpenalty(ec.compliance)
    xmin = solver.xmin
    T = eltype(grad)
    fes = elementinfo.fes
    has_body_force = ec.compliance.has_body_force || _has_body_force(fes)
    invdenom = inv(convert(T, denom))
    obj = zero(T)
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        energy_sum = zero(T)
        load_sum = zero(T)
        for col in axes(Y, 2)
            energy_sum += convert(
                T, _element_matrix_bilinear_energy(Ke, cell_dofs, i, Y, col)
            )
            if has_body_force
                fe = fes[i]
                for v in axes(fe, 1)
                    load_sum += fe[v] * Y[cell_dofs[v, i], col]
                end
            end
        end
        ρe, dρe = get_ρ_dρ(x[i], penalty, xmin)
        grad[i] = dρe * invdenom * (2 * load_sum - energy_sum)
        obj += ρe * energy_sum * invdenom
    end
    return obj
end

Utilities.getpenalty(c::MeanComplianceFun) = getpenalty(getsolver(c.compliance))
@forward_property MeanComplianceFun compliance

"""
    hutch_rand!(x::AbstractArray)

Fill `x` with independent Rademacher (±1) samples, used by the Hutchinson
trace estimator in [`MeanComplianceFun`](@ref).
"""
function hutch_rand!(x::AbstractArray)
    T = eltype(x)
    for i in eachindex(x)
        x[i] = rand(Bool) ? one(T) : -one(T)
    end
    return x
end

function _fill_hadamard!(V::AbstractMatrix)
    nrows, nv = size(V)
    _check_hadamard_shape(nrows, nv)
    T = eltype(V)
    r0 = first(axes(V, 1))
    c0 = first(axes(V, 2))
    for j in axes(V, 2), i in axes(V, 1)
        i0 = Int(i - r0)
        j0 = Int(j - c0)
        V[i, j] = isodd(count_ones(i0 & j0)) ? -one(T) : one(T)
    end
    return V
end

function hadamard3!(V::AbstractMatrix)
    return _fill_hadamard!(V)
end
function hadamard2!(V::AbstractMatrix)
    return _fill_hadamard!(V)
end
"""
    hadamard!(V)

Fill `V` with Hadamard (±1) columns, used by the Hadamard-based trace estimator
in [`MeanComplianceFun`](@ref).
"""
function hadamard!(V::AbstractMatrix)
    return _fill_hadamard!(V)
end

"""
    generate_scenarios(dof::Int, size::Tuple{Int,Int}, f, perturb=() -> (rand() - 0.5))

Generate a sparse load matrix `F` of shape `size` for the single degree of
freedom `dof`, with load magnitudes `f` perturbed by `perturb`. Used to build
the multi-load scenarios of a [`MeanComplianceFun`](@ref) /
[`BlockComplianceFun`](@ref).
"""
function generate_scenarios(dof::Int, size::Tuple{Int,Int}, f, perturb=() -> (rand() - 0.5))
    ndofs, nscenarios = size
    1 <= dof <= ndofs || throw(
        ArgumentError(
            "generate_scenarios: dof=$dof is outside the matrix row range 1:$ndofs."
        ),
    )
    nscenarios >= 0 || throw(
        ArgumentError(
            "generate_scenarios: nscenarios must be non-negative, got $nscenarios."
        ),
    )
    V = [f * (1 + perturb()) for _ in 1:nscenarios]
    I = fill(dof, nscenarios)
    J = collect(1:nscenarios)
    return sparse(I, J, V, ndofs, nscenarios)
end
Nonconvex.NonconvexCore.getdim(f::MeanComplianceFun) = 1
