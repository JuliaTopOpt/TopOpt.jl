"""
    struct ElementFEAInfo{dim, T}
        Kes::AbstractVector{<:AbstractMatrix{T}}
        fes::AbstractVector{<:AbstractVector{T}}
        fixedload::AbstractVector{T}
        cellvolumes::AbstractVector{T}
        cellvalues::CellValues{dim, T}
        facevalues::FacetValues{<:Any, T}
        metadata::Metadata
        cells
    end

An instance of the `ElementFEAInfo` type stores element information such as:
- `Kes`: the element stiffness matrices,
- `fes`: the element load vectors,
- `cellvolumes`: the element volumes,
- `cellvalues` and `facevalues`: two `Ferrite` types that facilitate cell and face iteration and queries.
- `metadata`: that stores degree of freedom (dof) to node mapping, dof to cell mapping, etc.
- `cells`: the cell connectivities.
"""
struct ElementFEAInfo{
    dim,
    T,
    TK<:AbstractVector{<:AbstractMatrix{T}},
    Tf1<:AbstractVector{<:AbstractVector{T}},
    Tf2<:AbstractVector{T},
    Tc1<:AbstractVector{T},
    Tc2<:Ferrite.AbstractCellValues,
    Tf3<:Ferrite.AbstractFacetValues,
    Tm<:Metadata,
    Tc3<:Any,
}
    Kes::TK
    fes::Tf1
    fixedload::Tf2
    cellvolumes::Tc1
    cellvalues::Tc2
    facevalues::Tf3
    metadata::Tm
    cells::Tc3
end

function ElementFEAInfo{dim,T}(
    Kes::TK,
    fes::Tf1,
    fixedload::Tf2,
    cellvolumes::Tc1,
    cellvalues::Tc2,
    facevalues::Tf3,
    metadata::Tm,
    cells::Tc3,
) where {dim,T,TK,Tf1,Tf2,Tc1,Tc2,Tf3,Tm,Tc3}
    return ElementFEAInfo{dim,T,TK,Tf1,Tf2,Tc1,Tc2,Tf3,Tm,Tc3}(
        Kes, fes, fixedload, cellvolumes, cellvalues, facevalues, metadata, cells
    )
end

function Base.show(io::Base.IO, ::MIME"text/plain", efeainfo::ElementFEAInfo)
    return print(
        io,
        "ElementFEAInfo: Kes |$(length(efeainfo.Kes))|, fes |$(length(efeainfo.fes))|, fixedload |$(length(efeainfo.fixedload))|, cells |$(length(efeainfo.cells))|",
    )
end

"""
    ElementFEAInfo(sp, quad_order=default_quad_order(sp), ::Type{Val{mat_type}}=Val{:Static}) where {mat_type}

Constructs an instance of `ElementFEAInfo` from a topology optimization problem `sp` using a Gaussian quadrature order of `quad_order`. When omitted, `quad_order` is the exact default order for the element order: 2 for linear elements and 3 for quadratic elements. The element matrix and vector types will be:
1. `SMatrix` and `SVector` if `mat_type` is `:SMatrix` or `:Static`, the default,
2. `MMatrix` and `MVector` if `mat_type` is `:MMatrix`, or
3. `Matrix` and `Vector` otherwise.

The static matrices and vectors are more performant and GPU-compatible therefore they are used by default.
"""
function ElementFEAInfo(
    sp::AbstractTopOptProblem,
    quad_order=_default_quad_order(sp),
    (::Type{Val{mat_type}})=Val{:Static},
) where {mat_type}
    cellvolumes = zeros(floattype(sp), getncells(getdh(sp).grid))
    Kes, weights, dloads, cellvalues, facevalues = make_Kes_and_fes(
        sp, quad_order, Val{mat_type}; cellvolumes=cellvolumes
    )
    element_Kes = convert(
        Vector{<:ElementMatrix},
        Kes;
        bc_dofs=sp.ch.prescribed_dofs,
        dof_cells=sp.metadata.dof_cells,
    )
    fixedload = _compute_fixedload(sp, dloads, floattype(sp))
    cells = sp.ch.dh.grid.cells
    return ElementFEAInfo{getdim(sp),floattype(sp)}(
        element_Kes,
        weights,
        fixedload,
        cellvolumes,
        cellvalues,
        facevalues,
        sp.metadata,
        cells,
    )
end

# Default fixed load computation for stiffness problems
# Body forces (self-weight) are in weights and get penalized during assembly
# Concentrated loads from make_cload and distributed loads from dloads are NOT penalized
function _compute_fixedload(sp::AbstractTopOptProblem, dloads, ::Type{T}) where {T}
    fixedload = zeros(T, ndofs(sp.ch.dh))
    _add_cload!(fixedload, sp)
    assemble_f!(fixedload, sp, dloads)
    return fixedload
end

"""
    struct GlobalFEAInfo{T, TK<:AbstractMatrix{T}, Tf<:AbstractVector{T}}
        K::TK
        f::Tf
        cholK
        qrK
    end

An instance of `GlobalFEAInfo` hosts the global stiffness matrix `K`, the load
vector `f`, and lazily computed factorizations of `K`. `cholK` and `qrK` are
`nothing` until a direct solver factors the matrix. Any change to `K` (in
particular `assemble!`) invalidates both factorizations.
"""
mutable struct GlobalFEAInfo{T,TK<:AbstractMatrix{T},Tf<:AbstractVector{T}}
    K::TK
    f::Tf
    cholK::Union{Nothing,Factorization{T}}
    qrK::Union{Nothing,Factorization{T}}
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::GlobalFEAInfo)
    return println(io, "TopOpt global FEA information")
end

"""
    GlobalFEAInfo(sp::AbstractTopOptProblem)

Constructs an instance of `GlobalFEAInfo` where the field `K` is a sparse matrix with the correct size and sparsity pattern for the problem instance `sp`. The field `f` is a dense vector of the appropriate size. The values in `K` and `f` are meaningless though and require calling the function `assemble!` to update.
"""
function GlobalFEAInfo(sp::StiffnessTopOptProblem)
    K = initialize_K(sp)
    f = initialize_f(sp)
    return GlobalFEAInfo(K, f)
end

function GlobalFEAInfo(sp::HeatTransferTopOptProblem)
    K = initialize_K(sp)
    f = initialize_f(sp)
    return GlobalFEAInfo(K, f)
end

"""
    GlobalFEAInfo(K, f)

Constructs an instance of `GlobalFEAInfo` with global stiffness matrix `K` and load vector `f`.
The factorizations start out empty (`nothing`) and are populated on demand by a direct solver.
"""
function GlobalFEAInfo(K::AbstractMatrix, f::AbstractVector)
    return GlobalFEAInfo{eltype(K),typeof(K),typeof(f)}(K, f, nothing, nothing)
end

function _invalidate_factorization!(info::GlobalFEAInfo)
    info.cholK = nothing
    info.qrK = nothing
    return info
end

"""
    get_cell_volumes(sp::AbstractTopOptProblem, cellvalues)

Calculates an approximation of the element volumes by approximating the volume integral of 1 over each element using Gaussian quadrature. `cellvalues` is a `Ferrite` struct that facilitates the computation of the integral. To initialize `cellvalues` for an element with index `cell`, `Ferrite.reinit!(cellvalues, cell)` can be called. Calling `Ferrite.getdetJdV(cellvalues, q_point)` then computes the value of the determinant of the Jacobian of the geometric basis functions at the point `q_point` in the reference element. The sum of such values for all integration points is the volume approximation.
"""
function get_cell_volumes(sp::AbstractTopOptProblem, cellvalues::Ferrite.CellValues)
    dh = sp.ch.dh
    T = floattype(sp)
    cellvolumes = zeros(T, getncells(dh.grid))
    cell_cache = CellCache(dh, UpdateFlags(; dofs=false))
    for i in 1:getncells(dh.grid)
        reinit!(cell_cache, i)
        reinit!(cellvalues, cell_cache)
        cellvolumes[i] = sum(
            Ferrite.getdetJdV(cellvalues, q_point) for
            q_point in 1:Ferrite.getnquadpoints(cellvalues)
        )
    end
    return cellvolumes
end
