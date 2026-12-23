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
penalty and interpolation to the unpenalized base element matrices stored in
`solver.elementinfo.Kes`.

Call as `Kes = kesf(PseudoDensities(x))`. Returns a fresh vector of element
matrices, one per element. The current solver penalty and `xmin` are read on
every call; the constructor does not modify the solver design variables or
solve the FEA system.
"""
mutable struct ElementKFun{
    T,Ts<:AbstractFEASolver,TK<:AbstractVector{<:AbstractMatrix{T}}
} <: AbstractFunction{T}
    solver::Ts
    Kes::TK # reusable workspace buffers; calls return fresh copies
    Kes_0::TK # un-interpolated base element matrices
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::ElementKFun)
    return println(io, "TopOpt element stiffness matrix construction function")
end

function ElementKFun(solver::AbstractFEASolver)
    dh = solver.problem.ch.dh
    ncells = getncells(dh.grid)
    Kes_solver = solver.elementinfo.Kes
    length(Kes_solver) == ncells || throw(
        DimensionMismatch(
            "ElementKFun: solver elementinfo has $(length(Kes_solver)) element matrices, expected $ncells.",
        ),
    )
    ncells > 0 || throw(ArgumentError("ElementKFun: solver problem has no elements."))
    raw0 = rawmatrix(Kes_solver[1])
    Ke0 = raw0 isa Symmetric ? raw0.data : raw0
    T = float(eltype(Ke0))
    if eltype(Ke0) != T
        throw(
            ArgumentError(
                "ElementKFun: element matrices must have a floating-point eltype, got $(eltype(Ke0)).",
            ),
        )
    end
    mat_type = typeof(copy(Ke0))
    Kes_0 = Vector{mat_type}(undef, ncells)
    Kes = Vector{mat_type}(undef, ncells)
    for cellidx in 1:ncells
        _Ke = rawmatrix(Kes_solver[cellidx])
        base = _Ke isa Symmetric ? _Ke.data : _Ke
        k0 = copy(base)
        Kes_0[cellidx] = k0
        Kes[cellidx] = copy(k0)
    end
    return ElementKFun{T,typeof(solver),typeof(Kes_0)}(solver, Kes, Kes_0)
end

function _element_k_scalar(ek::ElementKFun, xe::Number, ci::Integer, penalty, xmin)
    px = get_ρ(xe, penalty, xmin)
    return px * ek.Kes_0[ci]
end

function _element_k(ek::ElementKFun, xe::Number, ci::Integer, penalty, xmin)
    return _element_k_scalar(ek, xe, ci, penalty, xmin)
end

function (ek::ElementKFun)(xe::Number, ci::Integer)
    solver = ek.solver
    1 <= ci <= length(ek.Kes_0) || throw(BoundsError(ek.Kes_0, ci))
    return _element_k(ek, xe, ci, getpenalty(solver), solver.xmin)
end

function (ek::ElementKFun{T})(x::PseudoDensities) where {T}
    solver = ek.solver
    ncells = length(ek.Kes_0)
    ncells == length(x.x) ||
        throw(DimensionMismatch("ElementKFun: expected $ncells cells, got $(length(x.x))"))
    penalty = getpenalty(solver)
    xmin = solver.xmin
    out = Vector{eltype(ek.Kes)}(undef, ncells)
    for ci in eachindex(ek.Kes_0)
        px = get_ρ(x.x[ci], penalty, xmin)
        src = ek.Kes_0[ci]
        dst = ek.Kes[ci]
        if dst isa Matrix || dst isa MMatrix
            for idx in eachindex(dst, src)
                dst[idx] = px * src[idx]
            end
            out[ci] = copy(dst)
        else
            val = px * src
            ek.Kes[ci] = val
            out[ci] = val
        end
    end
    return out
end

function ChainRulesCore.rrule(ek::ElementKFun{T}, x::PseudoDensities) where {T}
    solver = ek.solver
    ncells = length(ek.Kes_0)
    ncells == length(x.x) || throw(
        DimensionMismatch("ElementKFun rrule: expected $ncells cells, got $(length(x.x))"),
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
            Δci = Δ[ci]
            acc = if Δci isa ChainRulesCore.AbstractZero
                zero(T)
            else
                Δci isa AbstractMatrix || throw(
                    ArgumentError(
                        "ElementKFun rrule: expected matrix cotangents, got $(typeof(Δci)).",
                    ),
                )
                K0 = ek.Kes_0[ci]
                size(Δci) == size(K0) || throw(
                    DimensionMismatch(
                        "ElementKFun rrule: cotangent size $(size(Δci)) does not match element matrix size $(size(K0)).",
                    ),
                )
                s = zero(promote_type(T, eltype(Δci)))
                for idx in eachindex(K0)
                    s += Δci[idx] * K0[idx]
                end
                s
            end
            _, dρ_dx = get_ρ_dρ(design[ci], penalty, xmin)
            Δx[ci] = dρ_dx * acc
        end
        return NoTangent(), Tangent{typeof(x)}(; x=Δx)
    end
    return Kes, pullback_fn
end
