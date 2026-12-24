function _nonlinear_element_unpenalized(
    solver::NonlinearFEASolver, e::Integer, ue::AbstractVector
)
    if solver.problem isa TrussProblem
        return TopOpt.FEA._unpenalized_element_response(solver.problem, solver.model, e, ue)
    else
        return TopOpt.FEA._unpenalized_element_response(
            solver.problem,
            solver.model,
            e,
            ue,
            solver.elementinfo.cellvalues,
            solver.cell_cache,
        )
    end
end

function _nonlinear_element_design(solver::NonlinearFEASolver, xe)
    return get_ρ(xe, getpenalty(solver), solver.xmin)
end

"""
    ElementResidualFun(solver::NonlinearFEASolver)

Differentiable element internal-residual map for nonlinear SAND. Call as
`residuals = erf(u, x)` where `u` is a full nodal displacement vector (or a
`DisplacementResult`) and `x` is a
`PseudoDensities` design vector. Returns one local residual vector per
element,

    r_e = ρ_e(x_e) r₀,e(u_e),

with the same density interpolation as the nonlinear solver. Other loads and
Dirichlet boundary conditions are added by [`NonlinearResidualFun`](@ref) or
by subtracting a load vector after [`AssembleResidualFun`](@ref). The reverse
rule returns derivatives with respect to both `u` and `x`.
"""
mutable struct ElementResidualFun{T,Ts<:NonlinearFEASolver} <: AbstractFunction{T}
    solver::Ts
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::ElementResidualFun)
    return println(io, "TopOpt nonlinear element residual function")
end

function ElementResidualFun(solver::NonlinearFEASolver)
    return ElementResidualFun{eltype(solver.vars),typeof(solver)}(solver)
end

function (erf::ElementResidualFun{T})(u, x::PseudoDensities) where {T}
    solver = erf.solver
    uvec = hasproperty(u, :u) ? u.u : u
    uvec isa AbstractVector || throw(
        ArgumentError(
            "ElementResidualFun: expected a displacement vector, got $(typeof(u))."
        ),
    )
    cell_dofs = solver.problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    nloc = size(cell_dofs, 1)
    length(x.x) == nel || throw(
        DimensionMismatch(
            "ElementResidualFun: expected $nel design variables, got $(length(x.x))."
        ),
    )
    length(uvec) == length(solver.u) || throw(
        DimensionMismatch(
            "ElementResidualFun: expected $(length(solver.u)) displacement DOFs, got $(length(uvec)).",
        ),
    )
    Tout = promote_type(T, eltype(uvec), eltype(x.x))
    out = Vector{Vector{Tout}}(undef, nel)
    for e in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, e]
        ue = Tout[uvec[dofs[i]] for i in 1:nloc]
        st = TopOpt.FEA._nonlinear_element_state(solver, e, ue, x.x[e], Tout)
        out[e] = [st.px * convert(Tout, st.re0[i]) for i in 1:nloc]
    end
    return out
end

function _element_cotangent(Δ, e::Integer)
    Δ isa ChainRulesCore.AbstractZero && return nothing
    de = ChainRulesCore.unthunk(Δ[e])
    de isa ChainRulesCore.AbstractZero && return nothing
    de isa AbstractVector || throw(
        ArgumentError(
            "ElementResidualFun rrule: expected element-vector cotangents, got $(typeof(de)).",
        ),
    )
    return de
end

function ChainRulesCore.rrule(erf::ElementResidualFun{T}, u, x::PseudoDensities) where {T}
    out = erf(u, x)
    solver = erf.solver
    uvec = hasproperty(u, :u) ? copy(u.u) : copy(u)
    design = copy(x.x)
    penalty = copy(getpenalty(solver))
    xmin = solver.xmin
    cell_dofs = solver.problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    nel = size(cell_dofs, 2)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent()
        Δ isa AbstractVector || throw(
            ArgumentError(
                "ElementResidualFun rrule: expected element cotangents, got $(typeof(Δ)).",
            ),
        )
        Tout = promote_type(T, eltype(uvec), eltype(design))
        gu = _zeros_vector(Tout, length(uvec))
        gradx = _zeros_vector(Tout, nel)
        for e in 1:nel
            de = _element_cotangent(Δ, e)
            de === nothing && continue
            dofs = @view cell_dofs[:, e]
            ue = Tout[uvec[dofs[i]] for i in 1:nloc]
            st = TopOpt.FEA._nonlinear_element_state(
                solver, e, ue, design[e], Tout; penalty, xmin
            )
            acc = zero(Tout)
            for i in 1:nloc
                acc += convert(Tout, de[i]) * convert(Tout, st.design_factor[i])
            end
            gradx[e] = convert(Tout, st.dpx) * acc
            kTde = transpose(st.ke0) * de
            for i in 1:nloc
                gu[dofs[i]] += convert(Tout, st.px) * convert(Tout, kTde[i])
            end
        end
        gu_out = hasproperty(u, :u) ? Tangent{typeof(u)}(; u=gu) : gu
        return NoTangent(), gu_out, Tangent{typeof(x)}(; x=gradx)
    end
end

"""
    ElementTangentFun(solver::NonlinearFEASolver)

Differentiable element consistent-tangent map for nonlinear SAND. Call as
`tangents = etf(u, x)` with the same arguments as [`ElementResidualFun`](@ref).
Returns one local tangent matrix per element,

    k_e = ρ_e(x_e) ∂r₀,e/∂u_e.

The reverse rule differentiates with respect to `u` (the third derivative of
the element potential, evaluated by centered differences of the local tangent)
and with respect to `x`.
"""
mutable struct ElementTangentFun{T,Ts<:NonlinearFEASolver} <: AbstractFunction{T}
    solver::Ts
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::ElementTangentFun)
    return println(io, "TopOpt nonlinear element tangent function")
end

function ElementTangentFun(solver::NonlinearFEASolver)
    return ElementTangentFun{eltype(solver.vars),typeof(solver)}(solver)
end

function (etf::ElementTangentFun{T})(u, x::PseudoDensities) where {T}
    solver = etf.solver
    uvec = hasproperty(u, :u) ? u.u : u
    uvec isa AbstractVector || throw(
        ArgumentError(
            "ElementTangentFun: expected a displacement vector, got $(typeof(u))."
        ),
    )
    cell_dofs = solver.problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    nloc = size(cell_dofs, 1)
    length(x.x) == nel || throw(
        DimensionMismatch(
            "ElementTangentFun: expected $nel design variables, got $(length(x.x))."
        ),
    )
    length(uvec) == length(solver.u) || throw(
        DimensionMismatch(
            "ElementTangentFun: expected $(length(solver.u)) displacement DOFs, got $(length(uvec)).",
        ),
    )
    Tout = promote_type(T, eltype(uvec), eltype(x.x))
    out = Vector{Matrix{Tout}}(undef, nel)
    for e in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, e]
        ue = Tout[uvec[dofs[i]] for i in 1:nloc]
        st = TopOpt.FEA._nonlinear_element_state(solver, e, ue, x.x[e], Tout)
        out[e] = st.px .* Matrix{Tout}(st.ke0)
    end
    return out
end

function _element_matrix_cotangent(Δ, e::Integer, nloc::Int)
    Δ isa ChainRulesCore.AbstractZero && return nothing
    de = ChainRulesCore.unthunk(Δ[e])
    de isa ChainRulesCore.AbstractZero && return nothing
    de isa AbstractMatrix || throw(
        ArgumentError(
            "ElementTangentFun rrule: expected element-matrix cotangents, got $(typeof(de)).",
        ),
    )
    size(de) == (nloc, nloc) || throw(
        DimensionMismatch(
            "ElementTangentFun rrule: element cotangent has size $(size(de)); expected ($nloc, $nloc).",
        ),
    )
    return de
end

function ChainRulesCore.rrule(etf::ElementTangentFun{T}, u, x::PseudoDensities) where {T}
    out = etf(u, x)
    solver = etf.solver
    uvec = hasproperty(u, :u) ? copy(u.u) : copy(u)
    design = copy(x.x)
    penalty = copy(getpenalty(solver))
    xmin = solver.xmin
    cell_dofs = solver.problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    nel = size(cell_dofs, 2)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent()
        Δ isa AbstractVector || throw(
            ArgumentError(
                "ElementTangentFun rrule: expected element cotangents, got $(typeof(Δ)).",
            ),
        )
        Tout = promote_type(T, eltype(uvec), eltype(design))
        gu = _zeros_vector(Tout, length(uvec))
        gradx = _zeros_vector(Tout, nel)
        h = convert(Tout, cbrt(eps(Float64)))
        for e in 1:nel
            de = _element_matrix_cotangent(Δ, e, nloc)
            de === nothing && continue
            dofs = @view cell_dofs[:, e]
            ue = Tout[uvec[dofs[i]] for i in 1:nloc]
            st = TopOpt.FEA._nonlinear_element_state(
                solver,
                e,
                ue,
                design[e],
                Tout;
                penalty,
                xmin,
                need_tangent_design_factor=true,
            )
            accx = zero(Tout)
            for j in 1:nloc, i in 1:nloc
                accx +=
                    convert(Tout, de[i, j]) * convert(Tout, st.tangent_design_factor[i, j])
            end
            gradx[e] = convert(Tout, st.dpx) * accx
            any(z -> !iszero(z), de) || continue
            for l in 1:nloc
                uep = copy(ue)
                uem = copy(ue)
                uep[l] += h
                uem[l] -= h
                stp = TopOpt.FEA._nonlinear_element_state(
                    solver, e, uep, design[e], Tout; penalty, xmin
                )
                stm = TopOpt.FEA._nonlinear_element_state(
                    solver, e, uem, design[e], Tout; penalty, xmin
                )
                acc = zero(Tout)
                for j in 1:nloc, i in 1:nloc
                    acc +=
                        convert(Tout, de[i, j]) *
                        (convert(Tout, stp.ke0[i, j]) - convert(Tout, stm.ke0[i, j])) /
                        (2h)
                end
                gu[dofs[l]] += convert(Tout, st.px) * acc
            end
        end
        gu_out = hasproperty(u, :u) ? Tangent{typeof(u)}(; u=gu) : gu
        return NoTangent(), gu_out, Tangent{typeof(x)}(; x=gradx)
    end
end

"""
    AssembleResidualFun(problem)

Assemble a vector of element residual vectors into a global residual vector,
mirroring [`AssembleKFun`](@ref). Call as `R = arf(residuals)`. The reverse
rule gathers the global cotangent onto each element's local DOFs.
"""
mutable struct AssembleResidualFun{T,Tp<:StiffnessTopOptProblem,TV<:AbstractVector{T}} <:
               AbstractFunction{T}
    problem::Tp
    residual::TV
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::AssembleResidualFun)
    return println(io, "TopOpt nonlinear global residual assembly function")
end

function AssembleResidualFun(problem::StiffnessTopOptProblem)
    T = TopOptProblems.floattype(problem)
    n = ndofs(problem.ch.dh)
    return AssembleResidualFun{T,typeof(problem),Vector{T}}(problem, _zeros_vector(T, n))
end

function (arf::AssembleResidualFun{T})(
    residuals::AbstractVector{<:AbstractVector}
) where {T}
    problem = arf.problem
    cell_dofs = problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    nel = size(cell_dofs, 2)
    length(residuals) == nel || throw(
        DimensionMismatch(
            "AssembleResidualFun: expected $nel element residual vectors, got $(length(residuals)).",
        ),
    )
    Tout = T
    for r in residuals
        Tout = promote_type(Tout, eltype(r))
    end
    out = _zeros_vector(Tout, ndofs(problem.ch.dh))
    for e in axes(cell_dofs, 2)
        re = residuals[e]
        length(re) == nloc || throw(
            DimensionMismatch(
                "AssembleResidualFun: element $e residual has length $(length(re)); expected $nloc.",
            ),
        )
        for i in 1:nloc
            out[cell_dofs[i, e]] += convert(Tout, re[i])
        end
    end
    return out
end

function ChainRulesCore.rrule(
    arf::AssembleResidualFun{T}, residuals::AbstractVector{<:AbstractVector}
) where {T}
    out = arf(residuals)
    problem = arf.problem
    cell_dofs = problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    nel = size(cell_dofs, 2)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Δ isa AbstractVector || throw(
            ArgumentError(
                "AssembleResidualFun rrule: expected a vector cotangent, got $(typeof(Δ)).",
            ),
        )
        Tout = promote_type(eltype(out), eltype(Δ))
        Δres = Vector{Vector{Tout}}(undef, nel)
        for e in 1:nel
            re = Vector{Tout}(undef, nloc)
            for i in 1:nloc
                re[i] = convert(Tout, Δ[cell_dofs[i, e]])
            end
            Δres[e] = re
        end
        return NoTangent(), Δres
    end
end

"""
    AssembleTangentFun(problem)

Assemble a vector of element tangent matrices into a global sparse matrix,
using the same assembly and reverse rule as [`AssembleKFun`](@ref). Call as
`K = atf(tangents)`.
"""
struct AssembleTangentFun{T,Tp<:StiffnessTopOptProblem,TK<:AssembleKFun} <:
       AbstractFunction{T}
    problem::Tp
    ak::TK
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::AssembleTangentFun)
    return println(io, "TopOpt nonlinear global tangent assembly function")
end

function AssembleTangentFun(problem::StiffnessTopOptProblem)
    ak = AssembleKFun(problem)
    return AssembleTangentFun{eltype(ak.K),typeof(problem),typeof(ak)}(problem, ak)
end

function (atf::AssembleTangentFun)(Kes::AbstractVector{<:AbstractMatrix})
    return atf.ak(Kes)
end

function ChainRulesCore.rrule(
    atf::AssembleTangentFun, Kes::AbstractVector{<:AbstractMatrix}
)
    val, pb = ChainRulesCore.rrule(atf.ak, Kes)
    return val, Δ -> begin
        grads = pb(Δ)
        return NoTangent(), grads[2]
    end
end

function _nonlinear_external_load(
    solver::NonlinearFEASolver, design::AbstractVector, ::Type{T}
) where {T}
    f = Vector{T}(undef, length(solver.fixed_load))
    for i in eachindex(f)
        f[i] = convert(T, solver.fixed_load[i])
    end
    fes = solver.elementinfo.fes
    any(fe -> any(x -> !iszero(x), fe), fes) || return f
    cell_dofs = solver.problem.metadata.cell_dofs
    penalty = getpenalty(solver)
    xmin = solver.xmin
    for e in axes(cell_dofs, 2)
        fe = fes[e]
        any(x -> !iszero(x), fe) || continue
        px = convert(T, get_ρ(design[e], penalty, xmin))
        for l in axes(cell_dofs, 1)
            val = fe[l]
            iszero(val) && continue
            f[cell_dofs[l, e]] += px * convert(T, val)
        end
    end
    return f
end

function _expand_sand_state(
    solver::NonlinearFEASolver, u, reduced::Bool, load_factor, ::Type{T}
) where {T}
    n = length(solver.u)
    if reduced
        free = solver.free_dofs
        length(u) == length(free) || throw(
            DimensionMismatch(
                "Nonlinear SAND state has length $(length(u)); expected $(length(free)) free DOFs.",
            ),
        )
        full = _zeros_vector(T, n)
        for (j, dof) in enumerate(free)
            full[dof] = convert(T, u[j])
        end
        for (dof, value) in zip(solver.fixed_dofs, solver.fixed_values)
            full[dof] = convert(T, load_factor) * convert(T, value)
        end
        return full
    else
        length(u) == n || throw(
            DimensionMismatch(
                "Nonlinear SAND full state has length $(length(u)); expected $n DOFs."
            ),
        )
        return T[convert(T, u[i]) for i in 1:n]
    end
end

function _nonlinear_residual_call(rf, u, x::PseudoDensities)
    T = eltype(rf.load_factor)
    solver = rf.solver
    cell_dofs = solver.problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    nloc = size(cell_dofs, 1)
    length(x.x) == nel || throw(
        DimensionMismatch(
            "NonlinearResidualFun: expected $nel design variables, got $(length(x.x))."
        ),
    )
    Tout = promote_type(T, eltype(u), eltype(x.x))
    u_full = _expand_sand_state(solver, u, rf.reduced, rf.load_factor, Tout)
    r = _zeros_vector(Tout, length(u_full))
    for e in axes(cell_dofs, 2)
        dofs = @view cell_dofs[:, e]
        ue = Tout[u_full[dofs[i]] for i in 1:nloc]
        st = TopOpt.FEA._nonlinear_element_state(solver, e, ue, x.x[e], Tout)
        for i in 1:nloc
            r[dofs[i]] += st.px * convert(Tout, st.re0[i])
        end
    end
    for (d, k) in solver.springs
        r[d] += convert(Tout, k) * u_full[d]
    end
    f_ext = _nonlinear_external_load(solver, x.x, Tout)
    for i in eachindex(r)
        r[i] -= convert(Tout, rf.load_factor) * f_ext[i]
    end
    return rf.reduced ? r[solver.free_dofs] : r
end

function _nonlinear_full_tangent(
    solver::NonlinearFEASolver, u_full::AbstractVector, design::AbstractVector
)
    cell_dofs = solver.problem.metadata.cell_dofs
    nloc = size(cell_dofs, 1)
    nel = size(cell_dofs, 2)
    n = length(u_full)
    Tout = promote_type(eltype(u_full), eltype(design))
    for r in solver.element_unpenalized_residuals
        Tout = promote_type(Tout, eltype(r))
    end
    K = _zeros_matrix(Tout, n, n)
    for e in 1:nel
        dofs = @view cell_dofs[:, e]
        ue = Tout[u_full[dofs[i]] for i in 1:nloc]
        st = TopOpt.FEA._nonlinear_element_state(solver, e, ue, design[e], Tout)
        for j in 1:nloc, i in 1:nloc
            K[dofs[i], dofs[j]] += st.px * convert(Tout, st.ke0[i, j])
        end
    end
    for (d, k) in solver.springs
        K[d, d] += convert(Tout, k)
    end
    return K
end

"""
    NonlinearResidualFun(solver::NonlinearFEASolver; reduced=true, load_factor=1.0)

Differentiable global nonlinear residual for NAND/SAND workflows. With
`reduced=true` (default), the state argument contains only the free DOFs and
the prescribed Dirichlet values are inserted at `load_factor * solver.fixed_values`
before assembling the full residual; the returned vector is restricted to the
free DOFs. With `reduced=false`, `u` is a full DOF vector and the full residual
is returned. Both argument orders `(u, x)` and `(x, u)` are accepted when `x` is
a `PseudoDensities` wrapper. The residual includes internal element
forces, springs, and external dead loads (fixed loads plus penalized body loads).
"""
mutable struct NonlinearResidualFun{T,Ts<:NonlinearFEASolver} <: AbstractFunction{T}
    solver::Ts
    reduced::Bool
    load_factor::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearResidualFun)
    return println(io, "TopOpt nonlinear global residual function")
end

function NonlinearResidualFun(
    solver::NonlinearFEASolver; reduced::Bool=true, load_factor::Real=1.0
)
    T = eltype(solver.vars)
    lf = convert(T, load_factor)
    isfinite(lf) ||
        throw(ArgumentError("NonlinearResidualFun: load_factor must be finite."))
    return NonlinearResidualFun{T,typeof(solver)}(solver, reduced, lf)
end

function (rf::NonlinearResidualFun)(u, x::PseudoDensities)
    return _nonlinear_residual_call(rf, u, x)
end
function (rf::NonlinearResidualFun)(x::PseudoDensities, u)
    return rf(u, x)
end
function (::NonlinearResidualFun)(::PseudoDensities, ::PseudoDensities)
    return _two_pseudo_densities_error("NonlinearResidualFun")
end

function ChainRulesCore.rrule(rf::NonlinearResidualFun{T}, u, x::PseudoDensities) where {T}
    out = _nonlinear_residual_call(rf, u, x)
    solver = rf.solver
    cell_dofs = solver.problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    nloc = size(cell_dofs, 1)
    uvec = copy(u)
    design = copy(x.x)
    penalty = copy(getpenalty(solver))
    xmin = solver.xmin
    free = solver.free_dofs
    n = length(solver.u)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent()
        Δ isa AbstractVector || throw(
            ArgumentError(
                "NonlinearResidualFun rrule: expected a vector cotangent, got $(typeof(Δ)).",
            ),
        )
        Tout = promote_type(T, eltype(uvec), eltype(design), eltype(Δ))
        u_full = _expand_sand_state(solver, uvec, rf.reduced, rf.load_factor, Tout)
        Δfull = _zeros_vector(Tout, n)
        if rf.reduced
            length(Δ) == length(free) || throw(
                DimensionMismatch(
                    "NonlinearResidualFun rrule: cotangent has length $(length(Δ)); expected $(length(free)).",
                ),
            )
            for (j, dof) in enumerate(free)
                Δfull[dof] = convert(Tout, Δ[j])
            end
        else
            length(Δ) == n || throw(
                DimensionMismatch(
                    "NonlinearResidualFun rrule: cotangent has length $(length(Δ)); expected $n.",
                ),
            )
            for i in 1:n
                Δfull[i] = convert(Tout, Δ[i])
            end
        end
        Kfull = _nonlinear_full_tangent(solver, u_full, design)
        gu = if rf.reduced
            Kff = Kfull[free, free]
            transpose(Kff) * Δfull[free]
        else
            transpose(Kfull) * Δfull
        end
        gradx = _zeros_vector(Tout, nel)
        fes = solver.elementinfo.fes
        for e in 1:nel
            dofs = @view cell_dofs[:, e]
            ue = Tout[u_full[dofs[i]] for i in 1:nloc]
            st = TopOpt.FEA._nonlinear_element_state(
                solver, e, ue, design[e], Tout; penalty, xmin
            )
            acc = zero(Tout)
            for i in 1:nloc
                eff =
                    convert(Tout, st.design_factor[i]) -
                    convert(Tout, rf.load_factor) * convert(Tout, fes[e][i])
                acc += Δfull[dofs[i]] * eff
            end
            gradx[e] = convert(Tout, st.dpx) * acc
        end
        gu_out = hasproperty(u, :u) ? Tangent{typeof(u)}(; u=gu) : gu
        return NoTangent(), gu_out, Tangent{typeof(x)}(; x=gradx)
    end
end

"""
    NonlinearTangentFun(solver::NonlinearFEASolver; reduced=true, load_factor=1.0)

Differentiable global consistent tangent `K_T = ∂R/∂u` for nonlinear SAND,
including springs and the same free-DOF reduction convention as
[`NonlinearResidualFun`](@ref). Returns a dense symmetric matrix. The reverse
rule propagates cotangents to both the state and the design using
[`ElementTangentFun`](@ref)'s derivative information.
"""
mutable struct NonlinearTangentFun{T,Ts<:NonlinearFEASolver} <: AbstractFunction{T}
    solver::Ts
    reduced::Bool
    load_factor::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearTangentFun)
    return println(io, "TopOpt nonlinear global tangent function")
end

function NonlinearTangentFun(
    solver::NonlinearFEASolver; reduced::Bool=true, load_factor::Real=1.0
)
    T = eltype(solver.vars)
    lf = convert(T, load_factor)
    isfinite(lf) || throw(ArgumentError("NonlinearTangentFun: load_factor must be finite."))
    return NonlinearTangentFun{T,typeof(solver)}(solver, reduced, lf)
end

function _nonlinear_tangent_call(tf, u, x::PseudoDensities)
    T = eltype(tf.load_factor)
    solver = tf.solver
    cell_dofs = solver.problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    length(x.x) == nel || throw(
        DimensionMismatch(
            "NonlinearTangentFun: expected $nel design variables, got $(length(x.x))."
        ),
    )
    Tout = promote_type(T, eltype(u), eltype(x.x))
    u_full = _expand_sand_state(solver, u, tf.reduced, tf.load_factor, Tout)
    K = _nonlinear_full_tangent(solver, u_full, x.x)
    return tf.reduced ? K[solver.free_dofs, solver.free_dofs] : K
end

function (tf::NonlinearTangentFun)(u, x::PseudoDensities)
    return _nonlinear_tangent_call(tf, u, x)
end
function (tf::NonlinearTangentFun)(x::PseudoDensities, u)
    return tf(u, x)
end
function (::NonlinearTangentFun)(::PseudoDensities, ::PseudoDensities)
    return _two_pseudo_densities_error("NonlinearTangentFun")
end

function ChainRulesCore.rrule(tf::NonlinearTangentFun{T}, u, x::PseudoDensities) where {T}
    out = _nonlinear_tangent_call(tf, u, x)
    solver = tf.solver
    cell_dofs = solver.problem.metadata.cell_dofs
    nel = size(cell_dofs, 2)
    nloc = size(cell_dofs, 1)
    uvec = copy(u)
    design = copy(x.x)
    penalty = copy(getpenalty(solver))
    xmin = solver.xmin
    free = solver.free_dofs
    n = length(solver.u)
    return out,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent()
        Δmat = Matrix(Δ)
        Tout = promote_type(T, eltype(uvec), eltype(design), eltype(Δmat))
        u_full = _expand_sand_state(solver, uvec, tf.reduced, tf.load_factor, Tout)
        Δfull = _zeros_matrix(Tout, n, n)
        if tf.reduced
            size(Δmat) == (length(free), length(free)) || throw(
                DimensionMismatch(
                    "NonlinearTangentFun rrule: cotangent has size $(size(Δmat)); expected ($(length(free)), $(length(free))).",
                ),
            )
            for (j, dj) in enumerate(free), (i, di) in enumerate(free)
                Δfull[di, dj] = convert(Tout, Δmat[i, j])
            end
        else
            size(Δmat) == (n, n) || throw(
                DimensionMismatch(
                    "NonlinearTangentFun rrule: cotangent has size $(size(Δmat)); expected ($n, $n).",
                ),
            )
            for j in 1:n, i in 1:n
                Δfull[i, j] = convert(Tout, Δmat[i, j])
            end
        end
        gu_full = _zeros_vector(Tout, n)
        gradx = _zeros_vector(Tout, nel)
        h = convert(Tout, cbrt(eps(Float64)))
        for e in 1:nel
            dofs = @view cell_dofs[:, e]
            ue = Tout[u_full[dofs[i]] for i in 1:nloc]
            st = TopOpt.FEA._nonlinear_element_state(
                solver,
                e,
                ue,
                design[e],
                Tout;
                penalty,
                xmin,
                need_tangent_design_factor=true,
            )
            accx = zero(Tout)
            for j in 1:nloc, i in 1:nloc
                accx +=
                    Δfull[dofs[i], dofs[j]] * convert(Tout, st.tangent_design_factor[i, j])
            end
            gradx[e] = convert(Tout, st.dpx) * accx
            any(z -> !iszero(z), Δfull[dofs, dofs]) || continue
            for l in 1:nloc
                uep = copy(ue)
                uem = copy(ue)
                uep[l] += h
                uem[l] -= h
                stp = TopOpt.FEA._nonlinear_element_state(
                    solver, e, uep, design[e], Tout; penalty, xmin
                )
                stm = TopOpt.FEA._nonlinear_element_state(
                    solver, e, uem, design[e], Tout; penalty, xmin
                )
                acc = zero(Tout)
                for j in 1:nloc, i in 1:nloc
                    acc +=
                        Δfull[dofs[i], dofs[j]] *
                        (convert(Tout, stp.ke0[i, j]) - convert(Tout, stm.ke0[i, j])) /
                        (2h)
                end
                gu_full[dofs[l]] += convert(Tout, st.px) * acc
            end
        end
        gu = tf.reduced ? gu_full[free] : gu_full
        gu_out = hasproperty(u, :u) ? Tangent{typeof(u)}(; u=gu) : gu
        return NoTangent(), gu_out, Tangent{typeof(x)}(; x=gradx)
    end
end

"""
    NonlinearSANDProblem(solver::NonlinearFEASolver; load_factor=1.0)

Free-DOF reduced SAND view of a nonlinear FEASolver. The optimization state is
`(x, u_free)`, with the prescribed Dirichlet values inserted from
`solver.fixed_values` (scaled by `load_factor`). Calling the object returns the
reduced residual; `sand_tangent` returns the reduced consistent tangent; and
`expand_state` expands `u_free` to the full DOF vector. The underlying
`residual_fun` and `tangent_fun` fields expose the differentiable functions
directly for composition with Nonconvex/Zygote or augmented-Lagrangian drivers.
"""
struct NonlinearSANDProblem{
    T,S<:NonlinearFEASolver{T},TR<:NonlinearResidualFun,TT<:NonlinearTangentFun
}
    solver::S
    residual_fun::TR
    tangent_fun::TT
    free_dofs::Vector{Int}
    fixed_dofs::Vector{Int}
    fixed_values::Vector{T}
    load_factor::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::NonlinearSANDProblem)
    return println(io, "TopOpt nonlinear SAND problem")
end

function NonlinearSANDProblem(solver::NonlinearFEASolver; load_factor::Real=1.0)
    T = eltype(solver.vars)
    lf = convert(T, load_factor)
    isfinite(lf) ||
        throw(ArgumentError("NonlinearSANDProblem: load_factor must be finite."))
    rf = NonlinearResidualFun(solver; reduced=true, load_factor=lf)
    tf = NonlinearTangentFun(solver; reduced=true, load_factor=lf)
    return NonlinearSANDProblem{T,typeof(solver),typeof(rf),typeof(tf)}(
        solver,
        rf,
        tf,
        copy(solver.free_dofs),
        copy(solver.fixed_dofs),
        copy(solver.fixed_values),
        lf,
    )
end

function (p::NonlinearSANDProblem)(x::PseudoDensities, u_free)
    return p.residual_fun(u_free, x)
end
function (p::NonlinearSANDProblem)(u_free, x::PseudoDensities)
    return p.residual_fun(u_free, x)
end
function (::NonlinearSANDProblem)(::PseudoDensities, ::PseudoDensities)
    return _two_pseudo_densities_error("NonlinearSANDProblem")
end

"""
    sand_residual(problem::NonlinearSANDProblem, x, u_free)
    sand_residual(problem, u_free, x)

Evaluate the reduced nonlinear equilibrium residual for design `x` and reduced
state `u_free`.
"""
function sand_residual(p::NonlinearSANDProblem, x::PseudoDensities, u_free)
    return p.residual_fun(u_free, x)
end
function sand_residual(p::NonlinearSANDProblem, u_free, x::PseudoDensities)
    return p.residual_fun(u_free, x)
end
function sand_residual(p::NonlinearSANDProblem, ::PseudoDensities, ::PseudoDensities)
    return _two_pseudo_densities_error("sand_residual")
end

"""
    sand_tangent(problem::NonlinearSANDProblem, x, u_free)
    sand_tangent(problem, u_free, x)

Evaluate the reduced consistent tangent stiffness for design `x` and reduced
state `u_free`.
"""
function sand_tangent(p::NonlinearSANDProblem, x::PseudoDensities, u_free)
    return p.tangent_fun(u_free, x)
end
function sand_tangent(p::NonlinearSANDProblem, u_free, x::PseudoDensities)
    return p.tangent_fun(u_free, x)
end
function sand_tangent(p::NonlinearSANDProblem, ::PseudoDensities, ::PseudoDensities)
    return _two_pseudo_densities_error("sand_tangent")
end

"""
    expand_state(problem::NonlinearSANDProblem, u_free)

Insert `u_free` into the full displacement vector and fill prescribed DOFs
with `problem.load_factor * problem.fixed_values`.
"""
function expand_state(p::NonlinearSANDProblem, u_free)
    T = promote_type(eltype(p.fixed_values), eltype(u_free))
    full = _zeros_vector(T, length(p.solver.u))
    length(u_free) == length(p.free_dofs) || throw(
        DimensionMismatch(
            "expand_state: expected $(length(p.free_dofs)) free DOFs, got $(length(u_free)).",
        ),
    )
    for (j, dof) in enumerate(p.free_dofs)
        full[dof] = convert(T, u_free[j])
    end
    for (dof, value) in zip(p.fixed_dofs, p.fixed_values)
        full[dof] = convert(T, p.load_factor) * convert(T, value)
    end
    return full
end
