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
    AbstractSensFilter,
    AbstractDensityFilter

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

struct FilterMetadata{TC1,TC2}
    cell_neighbouring_nodes::TC1
    cell_node_weights::TC2
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::FilterMetadata)
    return println(io, "TopOpt filter metadata")
end

function FilterMetadata(::Type{T}, ::Type{TI}) where {T,TI}
    cell_neighbouring_nodes = Vector{TI}[]
    cell_node_weights = Vector{T}[]

    return FilterMetadata(cell_neighbouring_nodes, cell_node_weights)
end

function FilterMetadata(solver, rmin::Real, ::Type{TI}) where {TI}
    problem = solver.problem
    cell_neighbouring_nodes, cell_node_weights = get_neighbour_info(problem, rmin)
    return FilterMetadata(
        RaggedArray(cell_neighbouring_nodes), RaggedArray(cell_node_weights)
    )
end

function get_neighbour_info(problem, rmin::Real)
    dh = problem.ch.dh
    grid = dh.grid
    @unpack node_cells = problem.metadata
    TI = eltype(node_cells.offsets)
    T = promote_type(typeof(float(rmin)), eltype(first(grid.nodes).x))
    rmin_t = convert(T, rmin)
    rmin_t > 0 || throw(ArgumentError("Filter radius rmin must be positive, got $rmin."))

    all_neighbouring_nodes = Vector{TI}[]
    all_node_weights = Vector{T}[]
    sizehint!(all_neighbouring_nodes, getncells(grid))
    sizehint!(all_node_weights, getncells(grid))

    cells_to_traverse = TI[]
    neighbouring_nodes = TI[]
    node_weights = T[]
    visited_cells = Set{Int}()
    visited_nodes = Set{TI}()
    for cell in CellIterator(dh)
        # Ferrite ≥ 1.7 stores the id in a resizeable buffer; use the
        # `cellid(::CellCache)` accessor (the `.cellid` field is a Vector).
        current_cell_id = Ferrite.cellid(cell)

        empty!(cells_to_traverse)
        empty!(visited_cells)
        empty!(visited_nodes)
        empty!(neighbouring_nodes)
        empty!(node_weights)

        center = Node(mean(cell.coords).data)

        push!(cells_to_traverse, current_cell_id)
        push!(visited_cells, current_cell_id)
        while !isempty(cells_to_traverse)
            # Takes first element and removes it -> breadth first traversal
            cell_id = popfirst!(cells_to_traverse)
            for n in grid.cells[cell_id].nodes
                node = getnodes(grid, n)
                dist = norm(node.x - center.x)
                if dist < rmin_t && !(n in visited_nodes)
                    # A node shared by several cells would otherwise be added
                    # once per visited cell, inflating its weight in the
                    # density/sensitivity filters relative to corner nodes.
                    push!(visited_nodes, n)
                    push!(neighbouring_nodes, n)
                    push!(node_weights, max(rmin_t - dist, zero(T)))
                    n_cells = node_cells[n]
                    for c in n_cells
                        next_cell_id = c[1]
                        if !(next_cell_id in visited_cells)
                            push!(cells_to_traverse, next_cell_id)
                            push!(visited_cells, next_cell_id)
                        end
                    end
                end
            end
        end
        push!(all_neighbouring_nodes, copy(neighbouring_nodes))
        push!(all_node_weights, copy(node_weights))
    end

    return all_neighbouring_nodes, all_node_weights
end

include("sens_filter.jl")
include("density_filter.jl")

end
