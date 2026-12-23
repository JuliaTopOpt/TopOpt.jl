"""
    BlockComplianceFun(problem::MultiLoad, solver::AbstractFEASolver; method=:exact)

Per-load-case compliance vector for a `MultiLoad` problem. Returns a vector of
compliance values, one per load case. The `method` keyword selects the
estimator. Supported values are `:exact`, `:exact_svd`, and `:approx`;
`:trace`, `:approx_svd`, and `:svd_trace` are accepted as approximate aliases.
"""
mutable struct BlockComplianceFun{T,TC<:ComplianceFun{T},TM,TS,Tv<:AbstractVector{T}} <:
               AbstractFunction{T}
    compliance::TC
    method::TM
    F::TS
    val::Tv
    fevals::Int
end
function BlockComplianceFun(
    problem::MultiLoad,
    solver::AbstractFEASolver;
    method=:exact,
    sample_once=true,
    nv=nothing,
    V=nothing,
    sample_method=:hutch,
    rtol=nothing,
)
    # BlockComplianceFun is only valid for structural (LinearElasticity) problems
    solver.problem isa StiffnessTopOptProblem || throw(
        ArgumentError(
            "BlockComplianceFun can only be used with StiffnessTopOptProblem (structural mechanics). Got $(typeof(solver.problem))",
        ),
    )
    comp = ComplianceFun(solver)
    sample_method = _resolve_sample_method(sample_method)
    if method == :exact
        method = ExactDiagonal(problem.F, length(comp.grad))
    elseif method == :exact_svd
        method = ExactSVDDiagonal(problem.F, length(comp.grad); rtol)
    elseif method in (:trace, :approx, :approx_svd, :svd_trace)
        if V === nothing
            nv = nv === nothing ? 1 : nv
            method = DiagonalEstimation(
                problem.F, nv, length(comp.grad), sample_once, sample_method
            )
        else
            V isa AbstractMatrix || throw(
                ArgumentError(
                    "BlockComplianceFun: V must be an AbstractMatrix, got $(typeof(V))."
                ),
            )
            size(V, 1) == size(problem.F, 2) || throw(
                DimensionMismatch(
                    "BlockComplianceFun: V has $(size(V, 1)) rows, expected $(size(problem.F, 2)) (load scenarios).",
                ),
            )
            nv = nv === nothing ? size(V, 2) : nv
            _check_nv(nv)
            nv <= size(V, 2) || throw(
                DimensionMismatch(
                    "BlockComplianceFun: requested nv=$nv exceeds V's $(size(V, 2)) columns.",
                ),
            )
            method = DiagonalEstimation(
                problem.F,
                copy(view(V, :, 1:nv)),
                length(comp.grad),
                sample_once,
                sample_method,
            )
        end
    else
        throw(
            ArgumentError(
                "Unsupported BlockComplianceFun method $(repr(method)); supported methods are :exact, :exact_svd, :approx, :trace, :approx_svd, and :svd_trace.",
            ),
        )
    end
    T = eltype(comp.grad)
    val = similar(comp.grad, T, size(problem.F, 2))
    val .= 0
    return BlockComplianceFun{T,typeof(comp),typeof(method),typeof(problem.F),typeof(val)}(
        comp, method, problem.F, val, 0
    )
end
@forward_property BlockComplianceFun compliance

function (bc::BlockComplianceFun{T})(x::PseudoDensities) where {T}
    solver = bc.compliance.solver
    length(x.x) == length(solver.vars) || throw(
        DimensionMismatch(
            "BlockComplianceFun: expected $(length(solver.vars)) design variables, got $(length(x.x)).",
        ),
    )
    copyto!(solver.vars, x.x)
    bc.fevals += 1
    compute_block_compliance!(bc, bc.method)
    return copy(bc.val) # do not leak the internal buffer
end

function ChainRulesCore.rrule(bc::BlockComplianceFun, x::PseudoDensities)
    out = bc(x)
    method = snapshot_compliance_method(bc.method)
    solver = bc.compliance.solver
    state = _snapshot_solver_state(solver)
    design = state.design
    penalty = state.penalty
    xmin = state.xmin
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        Nonconvex.NonconvexCore.getdim(bc) == length(Δ) || throw(
            DimensionMismatch(
                "BlockComplianceFun rrule: expected dim $(Nonconvex.NonconvexCore.getdim(bc)), got $(length(Δ))",
            ),
        )
        _restore_solver_state!(solver, state)
        newΔ = similar(design, promote_type(eltype(design), eltype(Δ)))
        compute_jtvp!_bc(newΔ, bc, method, Δ, design, penalty, xmin)
        return (NoTangent(), Tangent{typeof(x)}(; x=newΔ))
    end
end

function snapshot_compliance_method(m::ExactDiagonal)
    return ExactDiagonal(m.F, copy(m.Y))
end
function snapshot_compliance_method(m::ExactSVDDiagonal)
    return ExactSVDDiagonal(m.F, m.US, m.V, copy(m.Q))
end
function snapshot_compliance_method(m::DiagonalEstimation)
    return DiagonalEstimation(
        m.F, copy(m.V), copy(m.Y), m.Q, m.rhs_work, m.Vw, m.sample_once, m.sample_method
    )
end

Nonconvex.NonconvexCore.getdim(f::BlockComplianceFun) = length(f.val)
Utilities.getpenalty(c::BlockComplianceFun) = getpenalty(getsolver(c.compliance))

function compute_block_compliance(bc::BlockComplianceFun, m::ExactDiagonal)
    return compute_block_compliance!(bc, m)
end
function compute_block_compliance(bc::BlockComplianceFun, m::ExactSVDDiagonal)
    return compute_block_compliance!(bc, m)
end
function compute_block_compliance(bc::BlockComplianceFun, m::DiagonalEstimation)
    return compute_block_compliance!(bc, m)
end

function compute_block_compliance!(ec::BlockComplianceFun, m::ExactDiagonal)
    return compute_exact_bc!(ec, m.F, m.Y)
end
function compute_exact_bc!(bc::BlockComplianceFun, F, Y)
    solver = bc.compliance.solver
    solver(; rhs=F, lhs=Y, assemble_f=false)
    val = bc.val
    fill!(val, zero(eltype(val)))
    if F isa SparseMatrixCSC
        rows = rowvals(F)
        vals = nonzeros(F)
        for j in axes(F, 2)
            s = zero(eltype(val))
            for idx in nzrange(F, j)
                s += vals[idx] * Y[rows[idx], j]
            end
            val[j] = s
        end
    else
        for j in axes(F, 2)
            s = zero(eltype(val))
            for i in axes(F, 1)
                s += F[i, j] * Y[i, j]
            end
            val[j] = s
        end
    end
    return val
end

function compute_block_compliance!(bc::BlockComplianceFun, m::ExactSVDDiagonal)
    return compute_exact_svd_bc!(bc, m.F, m.US, m.V, m.Q)
end
compute_exact_bc(bc::BlockComplianceFun, F, Y) = compute_exact_bc!(bc, F, Y)
function compute_exact_svd_bc(bc::BlockComplianceFun, F, US, V, Q)
    return compute_exact_svd_bc!(bc, F, US, V, Q)
end
function compute_approx_bc(bc::BlockComplianceFun, F, V, Y)
    return compute_approx_bc(bc, F, V, Y, similar(Y))
end
function compute_exact_svd_bc!(bc, F, US, V, Q)
    solver = bc.compliance.solver
    val = bc.val
    fill!(val, zero(eltype(val)))
    solver(; assemble_f=false, rhs=US, lhs=Q)
    r = size(Q, 2)
    if F isa SparseMatrixCSC
        rows = rowvals(F)
        vals = nonzeros(F)
        for i in axes(F, 2)
            s = zero(eltype(val))
            for idx in nzrange(F, i)
                k = rows[idx]
                fk = vals[idx]
                qdot = zero(eltype(val))
                for j in 1:r
                    qdot += V[i, j] * Q[k, j]
                end
                s += fk * qdot
            end
            val[i] = s
        end
    else
        for i in axes(F, 2)
            s = zero(eltype(val))
            for k in axes(F, 1)
                fk = F[k, i]
                iszero(fk) && continue
                qdot = zero(eltype(val))
                for j in 1:r
                    qdot += V[i, j] * Q[k, j]
                end
                s += fk * qdot
            end
            val[i] = s
        end
    end
    return val
end

function compute_block_compliance!(bc::BlockComplianceFun, m::DiagonalEstimation)
    return compute_approx_bc(bc, m.F, m.V, m.Y, m.rhs_work)
end
function compute_approx_bc(bc, F, V, Y, rhs_work)
    solver = bc.compliance.solver
    nv = size(V, 2)
    nv > 0 || throw(
        ArgumentError(
            "BlockComplianceFun: approximate compliance requires at least one probe column, got nv=0.",
        ),
    )
    bc.method.sample_once || bc.method.sample_method(V)
    mul!(rhs_work, F, V)
    solver(; rhs=rhs_work, lhs=Y, assemble_f=false)
    val = bc.val
    fill!(val, zero(eltype(val)))
    if F isa SparseMatrixCSC
        rows = rowvals(F)
        vals = nonzeros(F)
        for s in axes(F, 2)
            acc = zero(eltype(val))
            for idx in nzrange(F, s)
                k = rows[idx]
                fk = vals[idx]
                qdot = zero(eltype(val))
                for i in 1:nv
                    qdot += V[s, i] * Y[k, i]
                end
                acc += fk * qdot
            end
            val[s] = acc / nv
        end
    else
        for s in axes(F, 2)
            acc = zero(eltype(val))
            for k in axes(F, 1)
                fk = F[k, s]
                iszero(fk) && continue
                qdot = zero(eltype(val))
                for i in 1:nv
                    qdot += V[s, i] * Y[k, i]
                end
                acc += fk * qdot
            end
            val[s] = acc / nv
        end
    end
    return val
end

function _element_pair_energy(Ke, cell_dofs, cellidx, U, col_i, V, col_j)
    T = promote_type(eltype(Ke), eltype(U), eltype(V))
    s = zero(T)
    for w in axes(Ke, 2)
        dw = cell_dofs[w, cellidx]
        uiw = U[dw, col_i]
        viw = V[dw, col_j]
        s += Ke[w, w] * uiw * viw
        for v in axes(Ke, 1)
            v < w || continue
            dv = cell_dofs[v, cellidx]
            s += Ke[v, w] * (U[dv, col_i] * viw + uiw * V[dv, col_j])
        end
    end
    return s
end

function compute_jtvp!_bc(out, bc, method, w)
    solver = bc.compliance.solver
    return compute_jtvp!_bc(out, bc, method, w, solver.vars, getpenalty(bc), solver.xmin)
end

function compute_jtvp!_bc(out, bc, m::ExactDiagonal, w, design, penalty, xmin)
    solver = bc.compliance.solver
    elementinfo = solver.elementinfo
    cell_dofs = elementinfo.metadata.cell_dofs
    Kes = elementinfo.Kes
    T = eltype(out)
    nsc = size(m.Y, 2)
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        _, dρe = get_ρ_dρ(design[i], penalty, xmin)
        acc = zero(T)
        for col in 1:nsc
            wi = w[col]
            iszero(wi) && continue
            energy = _element_pair_energy(Ke, cell_dofs, i, m.Y, col, m.Y, col)
            acc += wi * energy
        end
        out[i] = -dρe * acc
    end
    return out
end

function compute_jtvp!_bc(out, bc, m::ExactSVDDiagonal, w, design, penalty, xmin)
    solver = bc.compliance.solver
    elementinfo = solver.elementinfo
    cell_dofs = elementinfo.metadata.cell_dofs
    Kes = elementinfo.Kes
    V = m.V
    Q = m.Q
    T = promote_type(eltype(out), eltype(V), eltype(Q), eltype(w))
    r = size(Q, 2)
    X = zeros(T, r, r)
    for s in axes(V, 1)
        ws = w[s]
        iszero(ws) && continue
        for i in 1:r
            vi = V[s, i]
            for j in 1:r
                X[i, j] += ws * vi * V[s, j]
            end
        end
    end
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        _, dρe = get_ρ_dρ(design[i], penalty, xmin)
        acc = zero(T)
        for j in 1:r, iq in j:r
            xij = X[iq, j]
            iszero(xij) && continue
            quad = _element_pair_energy(Ke, cell_dofs, i, Q, iq, Q, j)
            acc += (iq == j ? xij : 2 * xij) * quad
        end
        out[i] = -dρe * acc
    end
    return out
end

function compute_jtvp!_bc(out, bc, m::DiagonalEstimation, w, design, penalty, xmin)
    solver = bc.compliance.solver
    elementinfo = solver.elementinfo
    cell_dofs = elementinfo.metadata.cell_dofs
    Kes = elementinfo.Kes
    nv = size(m.V, 2)
    nv > 0 || throw(
        ArgumentError(
            "BlockComplianceFun: approximate compliance pullback requires at least one probe column, got nv=0.",
        ),
    )
    Vw = m.Vw
    for i in 1:nv, s in axes(m.V, 1)
        Vw[s, i] = w[s] * m.V[s, i]
    end
    mul!(m.rhs_work, m.F, Vw)
    if solver isa GenericFEASolver{<:Any,<:Any,DirectSolver}
        solver(true; rhs=m.rhs_work, lhs=m.Q, assemble_K=false, assemble_f=false)
    else
        solver(false; rhs=m.rhs_work, lhs=m.Q, assemble_K=false, assemble_f=false)
    end
    T = eltype(out)
    invnv = inv(convert(T, nv))
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        _, dρe = get_ρ_dρ(design[i], penalty, xmin)
        acc = zero(T)
        for probe in 1:nv
            acc += _element_pair_energy(Ke, cell_dofs, i, m.Q, probe, m.Y, probe)
        end
        out[i] = -(dρe * invnv) * acc
    end
    return out
end
