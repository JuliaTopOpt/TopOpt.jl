using Base: @propagate_inbounds
using ..TopOpt.TopOptProblems: getdh, getE, getν, getdensity, gettypes, _allocate_weights
using LinearAlgebra: norm
using Ferrite: getdim, getrefshape, reference_shape_value
using ChainRulesCore

"""
Generate element stiffness matrices
"""
function make_Kes_and_fes(problem::TrussProblem, quad_order=1; cellvolumes=nothing)
    return make_Kes_and_fes(problem, quad_order, Val{:Static}; cellvolumes=cellvolumes)
end

function make_Kes_and_fes(
    problem::TrussProblem, ::Type{Val{mat_type}}; cellvolumes=nothing
) where {mat_type}
    return make_Kes_and_fes(problem, 1, Val{mat_type}; cellvolumes=cellvolumes)
end

function make_Kes_and_fes(
    problem::TrussProblem{xdim,T}, quad_order, ::Type{Val{mat_type}}; cellvolumes=nothing
) where {xdim,T,mat_type}
    dh = getdh(problem)
    Es = getE(problem)
    # ν = getν(problem)
    # ρ = getdensity(problem)
    As = getA(problem)

    # * Shape functions and quadrature rule
    refshape = Ferrite.getrefshape(
        _base_interpolation(dh.subdofhandlers[1].field_interpolations[1])
    )
    # Lagrange{refshape, geom_order}()
    interpolation_space = Lagrange{refshape,1}()
    ξdim = Ferrite.getrefdim(refshape)
    quadrature_rule = QuadratureRule{refshape}(quad_order)
    cellvalues = GenericCellScalarValues(T, quadrature_rule, interpolation_space; xdim=xdim)

    # * A Line element's faces are not meaningful in truss problems
    # placeholder to make type right
    facevalues = FacetValues(FacetQuadratureRule{refshape}(quad_order), interpolation_space)

    # * Calculate element stiffness matrices
    n_basefuncs = getnbasefunctions(cellvalues)
    Kesize = xdim * n_basefuncs
    MatrixType, VectorType = gettypes(T, Val{mat_type}, Val{Kesize})
    Kes, weights = _make_Kes_and_weights(
        dh,
        Tuple{MatrixType,VectorType},
        Val{n_basefuncs},
        Val{xdim * n_basefuncs},
        Es,
        As,
        quadrature_rule,
        cellvalues;
        cellvolumes=cellvolumes,
    )

    # ! distributed load, not used in a truss problem
    # dloads = _make_dloads(weights, problem, facevalues)

    return Kes, weights, cellvalues, facevalues #dloads, 
end

############################

"""
    GenericCellScalarValues{ξdim,xdim,T<:Real,refshape<:AbstractRefShape} <: CellScalarValues{xdim,T,refshape}

`GenericCellScalarValues` is a generalization of the `Ferrite.CellScalarValues` to separate the reference domain
dimension `ξdim` and the node coordinate dimension `xdim`. While in most of the solid mechanics cases `ξdim = xdim`,
in a truss element (line element with nodes in 2D or 3D), `xdim = 2` or `3` and `ξdim = 1`. 

**Arguments:**
* `ξdim` : reference domain dimension
* `xdim` : node coordinate dimension
"""
struct GenericCellScalarValues{ξdim,xdim,T,refshape} <: AbstractCellValues
    N::Matrix{T}
    dNdx::Matrix{Vec{xdim,T}}
    dNdξ::Matrix{Vec{ξdim,T}}
    detJdV::Vector{T}
    M::Matrix{T}
    dMdξ::Matrix{Vec{ξdim,T}}
    qr_weights::Vector{T}
end

const TrussCellScalarValues = GenericCellScalarValues

function GenericCellScalarValues(
    quad_rule::QuadratureRule,
    func_interpol::Interpolation,
    geom_interpol::Interpolation=func_interpol,
)
    return TrussCellScalarValues(Float64, quad_rule, func_interpol, geom_interpol)
end

function GenericCellScalarValues(
    ::Type{T},
    quad_rule::QuadratureRule{shape},
    func_interpol::Interpolation,
    geom_interpol::Interpolation=func_interpol;
    xdim=Ferrite.getrefdim(shape),
) where {T,shape<:Ferrite.AbstractRefShape}
    Ferrite.getrefdim(getrefshape(func_interpol)) ==
    Ferrite.getrefdim(getrefshape(geom_interpol)) || throw(
        DimensionMismatch(
            "TrussCellScalarValues: func_interpol and geom_interpol must have the same refdim",
        ),
    )
    getrefshape(func_interpol) == getrefshape(geom_interpol) == shape || throw(
        DimensionMismatch(
            "TrussCellScalarValues: func_interpol and geom_interpol must both be $shape"
        ),
    )
    ξdim = Ferrite.getrefdim(shape)
    n_qpoints = length(getweights(quad_rule))
    # * Function interpolation
    n_func_basefuncs = getnbasefunctions(func_interpol)
    N = fill(zero(T) * T(NaN), n_func_basefuncs, n_qpoints)
    dNdx = fill(zero(Vec{xdim,T}) * T(NaN), n_func_basefuncs, n_qpoints)
    dNdξ = fill(zero(Vec{ξdim,T}) * T(NaN), n_func_basefuncs, n_qpoints)
    # * Geometry interpolation
    n_geom_basefuncs = getnbasefunctions(geom_interpol)
    M = fill(zero(T) * T(NaN), n_geom_basefuncs, n_qpoints)
    dMdξ = fill(zero(Vec{ξdim,T}) * T(NaN), n_geom_basefuncs, n_qpoints)
    for (qp, ξ) in enumerate(quad_rule.points)
        for i in 1:n_func_basefuncs
            dNdξ[i, qp], N[i, qp] = Ferrite.gradient(
                ξ -> reference_shape_value(func_interpol, ξ, i), ξ, :all
            )
        end
        for i in 1:n_geom_basefuncs
            dMdξ[i, qp], M[i, qp] = Ferrite.gradient(
                ξ -> reference_shape_value(geom_interpol, ξ, i), ξ, :all
            )
        end
    end
    detJdV = fill(T(NaN), n_qpoints)
    return GenericCellScalarValues{ξdim,xdim,T,shape}(
        N, dNdx, dNdξ, detJdV, M, dMdξ, quad_rule.weights
    )
end

# common values
using Ferrite: getnbasefunctions, getngeobasefunctions, getnquadpoints, getweights
Ferrite.getnbasefunctions(cv::GenericCellScalarValues) = size(cv.N, 1)
Ferrite.getngeobasefunctions(cv::GenericCellScalarValues) = size(cv.M, 1)
Ferrite.getnquadpoints(cv::GenericCellScalarValues) = length(cv.qr_weights)
getn_scalarbasefunctions(cv::GenericCellScalarValues) = size(cv.N, 1)
@propagate_inbounds function shape_gradient(
    cv::GenericCellScalarValues, q_point::Int, base_func::Int
)
    return cv.dNdx[base_func, q_point]
end
Ferrite.getdetJdVs(cv::GenericCellScalarValues) = cv.detJdV
@propagate_inbounds function getdetJdV(cv::GenericCellScalarValues, q_point::Int)
    return cv.detJdV[q_point]
end

############################

"""
    pinv(::Tensor{order, dim})

Compute the pseudo-inverse of a Vector tensor.
"""
function pinv(t::Vec{dim,T}) where {dim,T}
    return LinearAlgebra.Transpose{T,Vec{dim,T}}(t / sum(t .^ 2))
end
function ChainRulesCore.rrule(::typeof(pinv), t::Vec{dim,T}) where {dim,T}
    s = sum(t .^ 2)
    TT = LinearAlgebra.Transpose{T,Vec{dim,T}}
    return TT(t / s), Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        # f(t) = tᵀ/s with s = Σᵢ tᵢ² has pullback ṫ = Δ̄/s − 2 t (Δ̄⋅t)/s².
        # The cotangent Δ̄ of the row-vector output may be a `Transpose`
        # (possibly of a plain vector); normalize it to a `Vec` so the
        # result has the natural `Transpose{T,Vec}` cotangent type.
        Δv = Δ isa LinearAlgebra.Transpose ? parent(Δ) : vec(Δ)
        v = Vec{dim,T}(Tuple(collect(Δv)))
        d = dot(v, t)
        return nothing, TT(v / s - 2 * d / s^2 * t)
    end
end

############################

"""
    Kes, weights = _make_Kes_and_weights(dof_handler, Tuple{MatrixType, VectorType}, Val{n_basefuncs}, Val{dim*n_basefuncs}, Es, As, quadrature_rule, cellvalues)

`weights` : a vector of `xdim*n_basefuncs` vectors, element_id => self-weight load vector, in truss elements, they are all zeros.
"""
function _make_Kes_and_weights(
    dh::DofHandler,
    ::Type{Tuple{MatrixType,VectorType}},
    ::Type{Val{n_basefuncs}},
    ::Type{Val{Kesize}},
    Es,
    As,
    quadrature_rule,
    cellvalues::GenericCellScalarValues{ξdim,xdim,T,refshape};
    cellvolumes=nothing,
) where {ξdim,xdim,T,refshape,MatrixType<:AbstractMatrix{T},VectorType,n_basefuncs,Kesize}
    n_basefuncs == 2 || throw(
        ArgumentError(
            "truss element assembly supports two-node linear bars only; got $n_basefuncs basis functions.",
        ),
    )
    grid = dh.grid
    cells = grid.cells
    nel = length(cells)
    cellvolumes !== nothing && length(cellvolumes) == nel ||
        cellvolumes === nothing ||
        throw(
            DimensionMismatch(
                "truss assembly: expected $nel cell volume entries, got $(length(cellvolumes)).",
            ),
        )
    Kes = Symmetric{T,MatrixType}[]
    sizehint!(Kes, nel)
    weights = _allocate_weights(VectorType, T, nel, Kesize)
    Ke_0 = Matrix{T}(undef, Kesize, Kesize)
    dx = Vector{T}(undef, xdim)
    for k in 1:nel
        cell = cells[k]
        nodes = cell.nodes
        length(nodes) == 2 || throw(
            ArgumentError(
                "truss assembly: expected 2 nodes per cell, got $(length(nodes))."
            ),
        )
        x1 = grid.nodes[nodes[1]].x
        x2 = grid.nodes[nodes[2]].x
        length_sq = zero(T)
        for d in 1:xdim
            dx[d] = x2[d] - x1[d]
            length_sq += abs2(dx[d])
        end
        L = sqrt(length_sq)
        isfinite(L) && L > zero(T) || throw(
            ArgumentError(
                "truss assembly: element $k has zero or non-finite length (L=$L)."
            ),
        )
        A = As[k]
        E = Es[k]
        EA_L = E * A / L
        fill!(Ke_0, zero(T))
        for j in 1:xdim, i in 1:xdim
            val = EA_L * (dx[i] / L) * (dx[j] / L)
            Ke_0[i, j] += val
            Ke_0[xdim + i, xdim + j] += val
            Ke_0[i, xdim + j] -= val
            Ke_0[xdim + i, j] -= val
        end
        if cellvolumes !== nothing
            cellvolumes[k] = L * A
        end
        if MatrixType <: SizedMatrix # Work around because full constructor errors
            push!(Kes, Symmetric(SizedMatrix{Kesize,Kesize,T}(Ke_0)))
        else
            push!(Kes, Symmetric(MatrixType(Ke_0)))
        end
    end
    return Kes, weights
end

@inline function truss_reinit!(
    cv::GenericCellScalarValues{ξdim,xdim,T}, ci::Ferrite.CellCache, crossec::T
) where {ξdim,xdim,T}
    return truss_reinit!(cv, ci.coords, crossec)
end

"""
Reinit a cell for a truss element, using the nodal coordinates `x`, cross section `crossec`
"""
function truss_reinit!(
    cv::GenericCellScalarValues{ξdim,xdim,T}, x::AbstractVector{Vec{xdim,T}}, crossec::T
) where {ξdim,xdim,T}
    n_geom_basefuncs = getngeobasefunctions(cv)
    n_func_basefuncs = getn_scalarbasefunctions(cv)
    length(x) == n_geom_basefuncs || throw(
        DimensionMismatch(
            "truss_reinit!: expected $(n_geom_basefuncs) nodal coordinates, got $(length(x))",
        ),
    )
    for i in eachindex(cv.qr_weights)
        w = cv.qr_weights[i]
        dxdξ = zero(Tensor{1,xdim})
        for j in 1:n_geom_basefuncs
            # in a truss element, x_j ∈ R, dMdξ_j ∈ R, ξ ∈ R
            # cv.dMdξ[j, i] is a 1-1 tensor here
            dxdξ += x[j] * cv.dMdξ[j, i][1]
        end
        # detJ = √(J' J), J = dxdξ ∈ R(n x 1)
        detJ = norm(dxdξ)
        detJ > 0.0 || throw(ArgumentError("det(J) is not positive: det(J) = $(detJ)"))
        cv.detJdV[i] = detJ * w * crossec
        Jinv = pinv(dxdξ)
        for j in 1:n_func_basefuncs
            # cv.dNdξ[j, i] is a 1-1 tensor here
            cv.dNdx[j, i] = cv.dNdξ[j, i][1] * Jinv'
        end
    end
end
