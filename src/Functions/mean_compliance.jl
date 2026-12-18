"""
    MeanComplianceFun(problem::MultiLoad, solver::AbstractFEASolver; method=:exact_svd)

Mean compliance over the load cases of a `MultiLoad` problem. Returns the
average compliance across all load cases. The `method` keyword selects the
estimator. Supported values are `:exact`, `:exact_svd`, `:trace`/`:approx`, and
`:approx_svd`/`:svd_trace`.
"""
mutable struct MeanComplianceFun{T,TC<:ComplianceFun{T},TM,TS,Tg<:AbstractVector{T}} <:
               AbstractFunction{T}
    compliance::TC
    method::TM
    F::TS
    grad_temp::Tg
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
            Vslice = view(V, :, 1:nv)
            Vstored =
                (_is_hadamard_sampler(sample_method) || sample_once) ? copy(Vslice) : Vslice
            method = TraceEstimationMean(problem.F, Vstored, sample_once, sample_method)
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
            Vslice = view(V, :, 1:nv)
            Vstored =
                (_is_hadamard_sampler(sample_method) || sample_once) ? copy(Vslice) : Vslice
            method = TraceEstimationSVDMean(
                problem.F, Vstored, sample_once, sample_method; rtol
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
    return MeanComplianceFun(comp, method, problem.F, similar(comp.grad))
end

function (ec::MeanComplianceFun{T})(x::PseudoDensities) where {T}
    solver = ec.compliance.solver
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

function compute_mean_compliance(ec::MeanComplianceFun, ::ExactMean, x, grad)
    return compute_exact_ec(ec, x, grad, ec.F, size(ec.F, 2))
end
function compute_exact_ec(ec, x, grad, F, n)
    @unpack compliance, grad_temp = ec
    @unpack cell_comp, solver = compliance
    @unpack elementinfo, u, xmin = solver
    @unpack metadata, Kes = elementinfo
    @unpack cell_dofs = metadata
    penalty = getpenalty(compliance)
    T = eltype(grad)
    obj = zero(T)
    grad .= 0
    for i in axes(F, 2)
        @views solver.rhs .= F[:, i]
        solver(i > 1; assemble_f=false, assemble_K=(i == 1), rhs=solver.rhs)
        u = solver.lhs
        obj += compute_compliance(cell_comp, grad_temp, cell_dofs, Kes, u, x, penalty, xmin)
        grad .+= grad_temp
    end
    obj /= n
    grad ./= n
    return obj
end

function compute_mean_compliance(ec::MeanComplianceFun, ap::TraceEstimationMean, x, grad)
    return compute_approx_ec(ec, x, grad, ap.F, ap.V, size(ap.F, 2))
end
function compute_approx_ec(ec, x, grad, F, V, n)
    nv = size(V, 2)
    nv > 0 || throw(
        ArgumentError(
            "MeanComplianceFun: approximate compliance requires at least one probe column, got nv=0.",
        ),
    )
    @unpack compliance, grad_temp = ec
    @unpack cell_comp, solver = compliance
    @unpack elementinfo, u, xmin = solver
    @unpack metadata, Kes = elementinfo
    @unpack cell_dofs = metadata
    penalty = getpenalty(compliance)
    T = eltype(grad)
    obj = zero(T)
    grad .= 0
    ec.method.sample_once || ec.method.sample_method(V)
    for i in 1:nv
        @views mul!(solver.rhs, F, V[:, i])
        solver(i > 1; assemble_f=false, assemble_K=(i == 1), rhs=solver.rhs)
        invKFv = solver.lhs
        obj += compute_compliance(
            cell_comp, grad_temp, cell_dofs, Kes, invKFv, x, penalty, xmin
        )
        grad .+= grad_temp
    end
    obj /= nv * n
    grad ./= nv * n
    return obj
end

function compute_mean_compliance(ec::MeanComplianceFun, ex::ExactSVDMean, x, grad)
    return compute_exact_ec(ec, x, grad, ex.US, ex.n)
end

function compute_mean_compliance(ec::MeanComplianceFun, ax::TraceEstimationSVDMean, x, grad)
    return compute_approx_ec(ec, x, grad, ax.US, ax.V, ax.n)
end

Utilities.getpenalty(c::MeanComplianceFun) = getpenalty(getsolver(c.compliance))
@forward_property MeanComplianceFun compliance

"""
    hutch_rand!(x::AbstractArray)

Fill `x` with independent Rademacher (±1) samples, used by the Hutchinson
trace estimator in [`MeanComplianceFun`](@ref).
"""
hutch_rand!(x::AbstractArray) = x .= rand.(Ref(-1.0:2.0:1.0))
function hadamard3!(V)
    n, nv = size(V)
    _check_hadamard_shape(n, nv)
    H = ones(Int, 1, 1)
    while size(H, 1) < nv
        H = [H H; H -H]
    end
    H = H[:, 1:nv]
    while size(H, 1) < n
        n1 = nv ÷ 2
        H1 = H[:, 1:n1]
        H2 = H[:, (n1 + 1):nv]
        H = [H1 H2; H1 -H2]
    end
    V .= H[1:n, :]
    return V
end
function hadamard2!(V)
    n, nv = size(V)
    _check_hadamard_shape(n, nv)
    H = ones(Int, 1, 1)
    while size(H, 1) < nv
        H = [H H; H -H]
    end
    H = H[:, 1:nv]
    while size(H, 1) < n
        H = [H; -H]
    end
    V .= H[1:n, :]
    return V
end
"""
    hadamard!(V)

Fill `V` with Hadamard (±1) columns, used by the Hadamard-based trace estimator
in [`MeanComplianceFun`](@ref).
"""
function hadamard!(V)
    n, nv = size(V)
    _check_hadamard_shape(n, nv)
    H = ones(Int, 1, 1)
    while size(H, 1) < nv
        H = [H H; H -H]
    end
    H = H[:, 1:nv]
    H = repeat(H, ceil(Int, n / nv), 1)
    V .= H[1:n, :]
    return V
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
    I = Int[]
    J = Int[]
    V = Float64[]
    V = [f * (1 + perturb()) for s in 1:nscenarios]
    I = [dof for s in 1:nscenarios]
    J = 1:nscenarios
    return sparse(I, J, V, ndofs, nscenarios)
end
Nonconvex.NonconvexCore.getdim(f::MeanComplianceFun) = 1
