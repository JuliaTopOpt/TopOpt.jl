struct ElementStiffnessMatrix{T<:Real,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    Ke::M
end
Base.length(x::ElementStiffnessMatrix) = length(x.Ke)
Base.size(x::ElementStiffnessMatrix, i...) = size(x.Ke, i...)
Base.getindex(x::ElementStiffnessMatrix, i::Integer...) = x.Ke[i...]
Base.getindex(x::ElementStiffnessMatrix, i::CartesianIndex) = x.Ke[i]
Base.:*(x::ElementStiffnessMatrix, y::Number) = ElementStiffnessMatrix(x.Ke * y)

"""
    ElementKFun(solver::AbstractFEASolver)

Element-wise stiffness matrices from the input design variables. Applies the
penalty and interpolation, then computes each element stiffness matrix via
quadrature. Useful in buckling-constrained optimization.

Call as `Kes = kesf(PseudoDensities(x))`. Returns a vector of symmetric
matrices, one per element.
"""
mutable struct ElementKFun{
    T,
    Ts<:AbstractFEASolver,
    TK1<:AbstractVector{<:AbstractMatrix{T}},
    TK2<:AbstractVector{<:AbstractMatrix{T}},
    Tp<:AbstractPenalty{T},
} <: AbstractFunction{T}
    solver::Ts
    Kes::TK1
    Kes_0::TK2 # un-interpolated
    penalty::Tp
    xmin::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::ElementKFun)
    return println(io, "TopOpt element stiffness matrix construction function")
end

function ElementKFun(solver::AbstractFEASolver)
    @unpack elementinfo = solver
    dh = solver.problem.ch.dh
    penalty = getpenalty(solver)
    xmin = solver.xmin
    # Fill (rather than replace) `solver.vars` so the element type matches and
    # any external references to the array stay valid.
    fill!(solver.vars, one(eltype(solver.vars)))
    # trigger Ke construction
    solver()
    Kes_solver = solver.elementinfo.Kes

    _Ke1 = rawmatrix(Kes_solver[1])
    mat_type = _Ke1 isa Symmetric ? typeof(_Ke1.data) : typeof(_Ke1)
    Kes = mat_type[]
    Kes_0 = mat_type[]
    for (cellidx, _) in enumerate(CellIterator(dh))
        _Ke = rawmatrix(Kes_solver[cellidx])
        Ke0 = _Ke isa Symmetric ? _Ke.data : _Ke
        Ke = similar(Ke0)
        push!(Kes_0, Ke0)
        push!(Kes, Ke)
    end

    return ElementKFun(solver, Kes, Kes_0, penalty, xmin)
end

function _element_k(ek::ElementKFun, xe::Number, ci::Integer, penalty, xmin)
    if PENALTY_BEFORE_INTERPOLATION
        px = density(penalty(xe), xmin)
    else
        px = penalty(density(xe, xmin))
    end
    return px * ek.Kes_0[ci]
end

function (ek::ElementKFun)(xe::Number, ci::Integer)
    solver = ek.solver
    return _element_k(ek, xe, ci, getpenalty(solver), solver.xmin)
end

function (ek::ElementKFun{T})(x::PseudoDensities) where {T}
    @unpack solver, Kes = ek
    ncells = getncells(solver.problem.ch.dh.grid)
    ncells == length(x) ||
        throw(DimensionMismatch("ElementKFun: expected $(ncells) cells, got $(length(x))"))
    penalty = getpenalty(solver)
    xmin = solver.xmin
    for ci in eachindex(x)
        Kes[ci] = _element_k(ek, x.x[ci], ci, penalty, xmin)
    end
    return copy(Kes)
end

function ChainRulesCore.rrule(ek::ElementKFun, x::PseudoDensities)
    @unpack solver, Kes = ek
    ncells = getncells(solver.problem.ch.dh.grid)
    ncells == length(x.x) || throw(
        DimensionMismatch(
            "ElementKFun rrule: expected $(ncells) cells, got $(length(x.x))"
        ),
    )
    design = copy(x.x)
    penalty = copy(getpenalty(solver))
    xmin = solver.xmin
    Kes = ek(x)

    """
    g(F(x)), where F = ElementKFun

    Want: dg/dK_e_ij -> dg/dx_e

    dg/dx_e = sum_i'j' dg/dK_e_i'j' * dK_e_i'j'/dx_e
            = Delta[e][i,j] * dK_e_i'j'/dx_e
    """
    function pullback_fn(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Δx = similar(design)
        for ci in eachindex(design)
            ek_cell_fn = xe -> vec(_element_k(ek, xe, ci, penalty, xmin))
            jac_cell = ForwardDiff.derivative(ek_cell_fn, design[ci])
            Δx[ci] = jac_cell' * vec(Δ[ci])
        end
        return NoTangent(), Tangent{typeof(x)}(; x=Δx)
    end
    return Kes, pullback_fn
end
