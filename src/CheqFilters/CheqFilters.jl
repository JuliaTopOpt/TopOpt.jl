module CheqFilters

using ..Utilities, Ferrite
using ..FEA, Statistics
using ..TopOpt: TopOpt, ElementFEAInfo, PseudoDensities
using ..TopOpt: PENALTY_BEFORE_INTERPOLATION
using ..TopOpt.Utilities: get_ρ_dρ
using Parameters: @unpack
using SparseArrays, LinearAlgebra
using ForwardDiff
using Nonconvex: Nonconvex
using ChainRulesCore

export AbstractCheqFilter,
    SensFilterFun,
    DensityFilterFun,
    ProjectedDensityFilterFun,
    MorphologyFilterFun,
    BilateralDensityFilterFun,
    AbstractFilterKernel,
    TwoStageKernel,
    ConeKernel,
    GaussianKernel,
    ConstantKernel,
    HelmholtzKernel,
    HelmholtzFilterOperator,
    filter_kernel,
    element_weight_matrix,
    design_dependent,
    AbstractSensFilter,
    AbstractDensityFilter,
    gradient!

"""
    AbstractCheqFilter

Abstract type for chequerboard filters. Subtypes: `AbstractSensFilter`,
`AbstractDensityFilter`.
"""
abstract type AbstractCheqFilter end
"""
    AbstractSensFilter

Abstract type for sensitivity filters, which smooth the gradient of the
objective/constraint with respect to the design.
"""
abstract type AbstractSensFilter <: AbstractCheqFilter end
"""
    AbstractDensityFilter

Abstract type for density filters, which smooth the design variables
themselves before they enter the objective/constraint.
"""
abstract type AbstractDensityFilter <: AbstractCheqFilter end

"""
    gradient!(out, filter, dy)

Apply the filter's adjoint linear operator to `dy`, writing the result into
`out`. For `DensityFilterFun` this is the transpose Jacobian (the pullback of
`y = P x`); for `SensFilterFun` it is the smoothing operator applied to the
sensitivity vector in the pullback.
"""
function gradient! end

struct FilterMetadata{TC1,TC2,TC3,T,TO}
    cell_neighbouring_nodes::TC1
    cell_node_weights::TC2
    node_cell_weights::TC3
    rmin::T
    operator::TO
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::FilterMetadata)
    return println(io, "TopOpt filter metadata")
end

function FilterMetadata(cell_neighbouring_nodes, cell_node_weights)
    neigh = if cell_neighbouring_nodes isa RaggedArray
        cell_neighbouring_nodes
    else
        RaggedArray(cell_neighbouring_nodes)
    end
    weights = if cell_node_weights isa RaggedArray
        cell_node_weights
    else
        RaggedArray(cell_node_weights)
    end
    T = eltype(weights.values)
    return FilterMetadata(neigh, weights, T[], zero(T), nothing)
end

function FilterMetadata(::Type{T}, ::Type{TI}) where {T,TI}
    cell_neighbouring_nodes = Vector{TI}[]
    cell_node_weights = Vector{T}[]
    return FilterMetadata(
        RaggedArray(cell_neighbouring_nodes), RaggedArray(cell_node_weights)
    )
end

function _node_cell_weights(elementinfo, node_cells)
    cellvolumes = elementinfo.cellvolumes
    T = eltype(cellvolumes)
    nnodes = length(node_cells.offsets) - 1
    weights = zeros(T, nnodes)
    for n in 1:nnodes
        s = zero(T)
        r = node_cells.offsets[n]:(node_cells.offsets[n + 1] - 1)
        for i in r
            c = node_cells.values[i][1]
            s += cellvolumes[c]
        end
        weights[n] = s
    end
    return weights
end

function _build_filter_matrix(elementinfo, metadata::FilterMetadata)
    cell_neigh = metadata.cell_neighbouring_nodes
    weights_norm = metadata.cell_node_weights
    cellvolumes = elementinfo.cellvolumes
    node_cells = elementinfo.metadata.node_cells
    T = promote_type(eltype(cellvolumes), eltype(weights_norm.values))
    nel = length(cellvolumes)
    nnodes = length(node_cells.offsets) - 1
    if length(cell_neigh.offsets) != nel + 1
        throw(
            DimensionMismatch(
                "FilterMetadata has $(length(cell_neigh.offsets) - 1) cells, expected $nel."
            ),
        )
    end
    if length(cell_neigh.values) != length(weights_norm.values)
        throw(
            DimensionMismatch(
                "FilterMetadata neighbour and weight tables have different lengths: $(length(cell_neigh.values)) vs $(length(weights_norm.values)).",
            ),
        )
    end
    b_nnz = length(cell_neigh.values)
    if b_nnz == 0
        throw(
            ArgumentError(
                "DensityFilterFun: no neighbouring nodes were found within the " *
                "filter radius `rmin` for any element. `rmin` is likely smaller " *
                "than the mesh element size; increase `rmin` (it must be expressed " *
                "in the same units as the mesh coordinates).",
            ),
        )
    end

    node_cell_weights = if length(metadata.node_cell_weights) == nnodes
        metadata.node_cell_weights
    else
        _node_cell_weights(elementinfo, node_cells)
    end
    a_nnz = length(node_cells.values)
    if a_nnz == 0
        throw(
            ArgumentError(
                "DensityFilterFun: the node→cell adjacency is empty, so no filter " *
                "can be built. This indicates a problem with the mesh connectivity.",
            ),
        )
    end

    B_I = Vector{Int}(undef, b_nnz)
    B_J = Vector{Int}(undef, b_nnz)
    B_V = Vector{T}(undef, b_nnz)
    idx = 0
    for i in 1:nel
        r = cell_neigh.offsets[i]:(cell_neigh.offsets[i + 1] - 1)
        for k in r
            idx += 1
            B_I[idx] = i
            B_J[idx] = Int(cell_neigh.values[k])
            B_V[idx] = convert(T, weights_norm.values[k])
        end
    end
    B = sparse(B_I, B_J, B_V, nel, nnodes)

    A_I = Vector{Int}(undef, a_nnz)
    A_J = Vector{Int}(undef, a_nnz)
    A_V = Vector{T}(undef, a_nnz)
    idx = 0
    any_nonzero = false
    for n in 1:nnodes
        w = node_cell_weights[n]
        r = node_cells.offsets[n]:(node_cells.offsets[n + 1] - 1)
        for k in r
            c = node_cells.values[k][1]
            idx += 1
            A_I[idx] = n
            A_J[idx] = Int(c)
            val = w > zero(w) ? convert(T, cellvolumes[c]) / convert(T, w) : zero(T)
            A_V[idx] = val
            any_nonzero |= !iszero(val)
        end
    end
    any_nonzero || throw(
        ArgumentError(
            "DensityFilterFun: the node→cell adjacency is empty, so no filter " *
            "can be built. This indicates a problem with the mesh connectivity.",
        ),
    )
    A = sparse(A_I, A_J, A_V, nnodes, nel)
    P = B * A
    dropzeros!(P)

    iso_I = Int[]
    iso_J = Int[]
    iso_V = T[]
    for i in 1:nel
        r = cell_neigh.offsets[i]:(cell_neigh.offsets[i + 1] - 1)
        if isempty(r)
            push!(iso_I, i)
            push!(iso_J, i)
            push!(iso_V, one(T))
        end
    end
    isempty(iso_I) || (P = P + sparse(iso_I, iso_J, iso_V, nel, nel))
    return P
end

function FilterMetadata(solver, rmin::Real, ::Type{TI}) where {TI}
    problem = solver.problem
    elementinfo = solver.elementinfo
    neigh_ra, raw_weights = _neighbour_flat(problem, rmin, TI)
    T = eltype(raw_weights.values)
    rmin_t = convert(T, rmin)
    rmin_t > 0 || throw(ArgumentError("Filter radius rmin must be positive, got $rmin."))
    offsets = raw_weights.offsets
    vals = raw_weights.values
    for i in 1:(length(offsets) - 1)
        r = offsets[i]:(offsets[i + 1] - 1)
        s = zero(T)
        for k in r
            s += vals[k]
        end
        if s > zero(T)
            inv_s = inv(s)
            for k in r
                vals[k] *= inv_s
            end
        end
    end
    node_cell_weights = _node_cell_weights(elementinfo, problem.metadata.node_cells)
    metadata = FilterMetadata(neigh_ra, raw_weights, node_cell_weights, rmin_t, nothing)
    operator = _build_filter_matrix(elementinfo, metadata)
    return FilterMetadata(
        metadata.cell_neighbouring_nodes,
        metadata.cell_node_weights,
        metadata.node_cell_weights,
        metadata.rmin,
        operator,
    )
end

function _neighbour_flat(problem, rmin::Real, ::Type{TI}) where {TI}
    dh = problem.ch.dh
    grid = dh.grid
    @unpack node_cells = problem.metadata
    T = promote_type(typeof(float(rmin)), eltype(first(grid.nodes).x))
    rmin_t = convert(T, rmin)
    rmin_t > 0 || throw(ArgumentError("Filter radius rmin must be positive, got $rmin."))

    nel = getncells(grid)
    nnodes = getnnodes(grid)
    cell_stamp = zeros(Int, nel)
    node_stamp = zeros(Int, nnodes)
    stamps = 0
    queue = TI[]
    sizehint!(queue, 16)
    offsets = Vector{Int}(undef, nel + 1)
    offsets[1] = 1
    node_values = TI[]
    node_weights = T[]
    sizehint!(node_values, nel * 4)
    sizehint!(node_weights, nel * 4)

    for (cellidx, cell) in enumerate(CellIterator(dh))
        current_cell_id = Ferrite.cellid(cell)
        stamps += 1
        empty!(queue)
        push!(queue, convert(TI, current_cell_id))
        cell_stamp[current_cell_id] = stamps
        qhead = 1

        center = Node(mean(cell.coords).data)
        while qhead <= length(queue)
            cell_id = Int(queue[qhead])
            qhead += 1
            for n in grid.cells[cell_id].nodes
                node = getnodes(grid, n)
                dist = norm(node.x - center.x)
                if dist < rmin_t && node_stamp[n] != stamps
                    node_stamp[n] = stamps
                    push!(node_values, convert(TI, n))
                    push!(node_weights, max(rmin_t - dist, zero(T)))
                    for c in node_cells[n]
                        next_cell_id = c[1]
                        if cell_stamp[next_cell_id] != stamps
                            cell_stamp[next_cell_id] = stamps
                            push!(queue, convert(TI, next_cell_id))
                        end
                    end
                end
            end
        end
        offsets[cellidx + 1] = length(node_values) + 1
    end
    return RaggedArray(offsets, node_values), RaggedArray(offsets, node_weights)
end

function get_neighbour_info(problem, rmin::Real)
    TI = eltype(problem.metadata.node_cells.offsets)
    neigh_ra, weights_ra = _neighbour_flat(problem, rmin, TI)
    nel = length(neigh_ra.offsets) - 1
    all_neighbouring_nodes = Vector{Vector{TI}}(undef, nel)
    all_node_weights = Vector{Vector{eltype(weights_ra.values)}}(undef, nel)
    for i in 1:nel
        all_neighbouring_nodes[i] = collect(neigh_ra[i])
        all_node_weights[i] = collect(weights_ra[i])
    end
    return all_neighbouring_nodes, all_node_weights
end

function _validate_filter_metadata(solver, metadata, rmin_t)
    metadata isa FilterMetadata || throw(
        ArgumentError(
            "Filter constructors expect `metadata::FilterMetadata`, got $(typeof(metadata)).",
        ),
    )
    nel = length(solver.elementinfo.cellvolumes)
    length(metadata.cell_neighbouring_nodes.offsets) == nel + 1 || throw(
        DimensionMismatch(
            "Supplied FilterMetadata describes $(length(metadata.cell_neighbouring_nodes.offsets) - 1) cells, expected $nel for this solver.",
        ),
    )
    if !iszero(metadata.rmin) && metadata.rmin != rmin_t
        throw(
            ArgumentError(
                "Supplied FilterMetadata was built for rmin=$(metadata.rmin), but rmin=$rmin_t was requested.",
            ),
        )
    end
    return metadata
end

include("kernels.jl")
include("helmholtz.jl")
include("sens_filter.jl")
include("density_filter.jl")
include("morphology.jl")

end
