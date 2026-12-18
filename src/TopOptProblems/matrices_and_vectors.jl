# Helper to get the base scalar interpolation whether the stored interpolation is
# already scalar or a VectorizedInterpolation (e.g. ip^dim for vector fields).
_base_interpolation(ip::Ferrite.ScalarInterpolation) = ip
_base_interpolation(ip::Ferrite.VectorizedInterpolation) = ip.ip

function gettypes(
    ::Type{T}, # number type
    ::Type{Val{:Static}}, # matrix type
    ::Type{Val{Kesize}}, # matrix size
) where {T,Kesize}
    return SMatrix{Kesize,Kesize,T,Kesize^2}, SVector{Kesize,T}
end
function gettypes(
    ::Type{T}, # number type
    ::Type{Val{:SMatrix}}, # matrix type
    ::Type{Val{Kesize}}, # matrix size
) where {T,Kesize}
    return SMatrix{Kesize,Kesize,T,Kesize^2}, SVector{Kesize,T}
end
function gettypes(
    ::Type{T}, # number type
    ::Type{Val{:MMatrix}}, # matrix type
    ::Type{Val{Kesize}}, # matrix size
) where {T,Kesize}
    return MMatrix{Kesize,Kesize,T,Kesize^2}, MVector{Kesize,T}
end
function gettypes(
    ::Type{BigFloat}, # number type
    ::Type{Val{:Static}}, # matrix type
    ::Type{Val{Kesize}}, # matrix size
) where {Kesize}
    return SizedMatrix{Kesize,Kesize,BigFloat,Kesize^2}, SizedVector{Kesize,BigFloat}
end
function gettypes(
    ::Type{BigFloat}, # number type
    ::Type{Val{:SMatrix}}, # matrix type
    ::Type{Val{Kesize}}, # matrix size
) where {Kesize}
    return SizedMatrix{Kesize,Kesize,BigFloat,Kesize^2}, SizedVector{Kesize,BigFloat}
end
function gettypes(
    ::Type{BigFloat}, # number type
    ::Type{Val{:MMatrix}}, # matrix type
    ::Type{Val{Kesize}}, # matrix size
) where {Kesize}
    return SizedMatrix{Kesize,Kesize,BigFloat,Kesize^2}, SizedVector{Kesize,BigFloat}
end
function gettypes(
    ::Type{T}, # number type
    ::Any, # matrix type
    ::Any, # matrix size
) where {T}
    return Matrix{T}, Vector{T}
end

# Common fallbacks for all problem types
function initialize_K(sp::AbstractTopOptProblem)
    T = floattype(sp)
    return Symmetric(allocate_matrix(SparseMatrixCSC{T,Int}, sp.ch.dh))
end
initialize_f(sp::AbstractTopOptProblem) = zeros(floattype(sp), ndofs(sp.ch.dh))

function make_Kes_and_fes(problem::StiffnessTopOptProblem, quad_order=2)
    return make_Kes_and_fes(problem, quad_order, Val{:Static})
end
function make_Kes_and_fes(
    problem::StiffnessTopOptProblem, ::Type{Val{mat_type}}
) where {mat_type}
    return make_Kes_and_fes(problem, 2, Val{mat_type})
end
function make_Kes_and_fes(
    problem::StiffnessTopOptProblem, quad_order, ::Type{Val{mat_type}}
) where {mat_type}
    T = floattype(problem)
    dim = getdim(problem)
    dh = getdh(problem)
    E = getE(problem)
    ν = getν(problem)
    ρ = getdensity(problem)

    interpolation_space = _base_interpolation(dh.subdofhandlers[1].field_interpolations[1])
    refshape = Ferrite.getrefshape(interpolation_space)

    λ = E * ν / ((1 + ν) * (1 - 2 * ν))
    μ = E / (2 * (1 + ν))
    δ(i, j) = i == j ? T(1) : T(0)
    g(i, j, k, l) = λ * δ(i, j) * δ(k, l) + μ * (δ(i, k) * δ(j, l) + δ(i, l) * δ(j, k))
    C = SymmetricTensor{4,dim}(g)

    # Shape functions and quadrature rule.
    # Use the field interpolation stored on the DofHandler. This preserves
    # non-Lagrange spaces such as the 20-node serendipity hexahedron and passes
    # the same interpolation as the geometric mapping for isoparametric
    # elements.
    quadrature_rule = QuadratureRule{refshape}(quad_order)
    cellvalues = CellValues(quadrature_rule, interpolation_space, interpolation_space)
    facevalues = FacetValues(
        FacetQuadratureRule{refshape}(quad_order), interpolation_space, interpolation_space
    )

    # Calculate element stiffness matrices
    n_basefuncs = getnbasefunctions(cellvalues)

    Kesize = dim * n_basefuncs
    MatrixType, VectorType = gettypes(T, Val{mat_type}, Val{Kesize})
    Kes, weights = _make_Kes_and_weights(
        dh,
        Tuple{MatrixType,VectorType},
        Val{n_basefuncs},
        Val{dim * n_basefuncs},
        C,
        ρ,
        quadrature_rule,
        cellvalues,
    )
    dloads = _make_dloads(weights, problem, facevalues)

    return Kes, weights, dloads, cellvalues, facevalues
end

const g = [0.0, -9.81, 0.0] # N/kg or m/s^2; y is upward, so gravity points down

# Element stiffness matrices are StaticArrays
# `weights` : a vector of `xdim` vectors, element_id => self-weight load vector
function _make_Kes_and_weights(
    dh::DofHandler{dim},
    ::Type{Tuple{MatrixType,VectorType}},
    ::Type{Val{n_basefuncs}},
    ::Type{Val{Kesize}},
    C::SymmetricTensor{4,dim,T},
    ρ,
    quadrature_rule,
    cellvalues::CellValues,
) where {dim,T,MatrixType<:StaticArray,VectorType,n_basefuncs,Kesize}
    # Calculate element stiffness matrices
    nel = getncells(dh.grid)
    body_force = ρ .* g # Force per unit volume
    Kes = Symmetric{T,MatrixType}[]
    sizehint!(Kes, nel)
    weights = [zeros(VectorType) for i in 1:nel]
    Ke_e = zeros(T, dim, dim)
    fe = zeros(T, Kesize)
    Ke_0 = Matrix{T}(undef, Kesize, Kesize)
    celliterator = CellIterator(dh)
    for (k, cell) in enumerate(celliterator)
        Ke_0 .= 0
        reinit!(cellvalues, cell)
        fe = weights[k]
        for q_point in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)
            for b in 1:n_basefuncs
                ∇ϕb = shape_gradient(cellvalues, q_point, b)
                ϕb = shape_value(cellvalues, q_point, b)
                for d2 in 1:dim
                    fe = @set fe[(b - 1) * dim + d2] += ϕb * body_force[d2] * dΩ
                    for a in 1:n_basefuncs
                        ∇ϕa = shape_gradient(cellvalues, q_point, a)
                        Ke_e .= dotdot(∇ϕa, C, ∇ϕb) * dΩ
                        for d1 in 1:dim
                            #if dim*(b-1) + d2 >= dim*(a-1) + d1
                            Ke_0[dim * (a - 1) + d1, dim * (b - 1) + d2] += Ke_e[d1, d2]
                            #end
                        end
                    end
                end
            end
        end
        weights[k] = fe
        if MatrixType <: SizedMatrix # Work around because full constructor errors
            push!(Kes, Symmetric(SizedMatrix{Kesize,Kesize,T}(Ke_0)))
        else
            push!(Kes, Symmetric(MatrixType(Ke_0)))
        end
    end
    return Kes, weights
end
# # Fallback
# function _make_Kes_and_weights(
#     dh::DofHandler,
#     ::Type{Tuple{MatrixType,VectorType}},
#     ::Type{Val{n_basefuncs}},
#     ::Type{Val{Kesize}},
#     C,
#     ρ,
#     quadrature_rule,
#     cellvalues,
# ) where {dim,N,T,MatrixType,VectorType,n_basefuncs,Kesize}
#     # Calculate element stiffness matrices
#     nel = getncells(dh.grid)
#     body_force = ρ .* g # Force per unit volume
#     Kes = let Kesize = Kesize, nel = nel
#         [Symmetric(zeros(T, Kesize, Kesize), :U) for i in 1:nel]
#     end
#     weights = let Kesize = Kesize, nel = nel
#         [zeros(T, Kesize) for i in 1:nel]
#     end
#     Ke_e = zeros(T, dim, dim)
#     celliterator = CellIterator(dh)
#     for (k, cell) in enumerate(celliterator)
#         reinit!(cellvalues, cell)
#         fe = weights[k]
#         for q_point in 1:getnquadpoints(cellvalues)
#             dΩ = getdetJdV(cellvalues, q_point)
#             for b in 1:n_basefuncs
#                 ∇ϕb = shape_gradient(cellvalues, q_point, b)
#                 ϕb = shape_value(cellvalues, q_point, b)
#                 for d2 in 1:dim
#                     fe[(b - 1) * dim + d2] += ϕb * body_force[d2] * dΩ
#                     for a in 1:n_basefuncs
#                         ∇ϕa = shape_gradient(cellvalues, q_point, a)
#                         Ke_e .= dotdot(∇ϕa, C, ∇ϕb) * dΩ
#                         for d1 in 1:dim
#                             #if dim*(b-1) + d2 >= dim*(a-1) + d1
#                             Kes[k].data[dim * (a - 1) + d1, dim * (b - 1) + d2] += Ke_e[
#                                 d1, d2
#                             ]
#                             #end
#                         end
#                     end
#                 end
#             end
#         end
#     end
#     return Kes, weights
# end

"""
    _make_dloads(fes, problem, facevalues)

Assemble distributed loads for boundary (face) loads.

For structural problems: returns boundary traction/pressure loads.
For heat transfer problems: returns zeros (no boundary distributed heat sources).
"""
function _make_dloads(
    fes, problem::StiffnessTopOptProblem, facetvalues::Ferrite.FacetValues
)
    dim = getdim(problem)
    N = nnodespercell(problem)
    T = floattype(problem)
    dloads = deepcopy(fes)
    eltype(dloads) <: StaticArray ||
        throw(ArgumentError("Expected dloads to be StaticArrays for stiffness problems."))
    for i in eachindex(dloads)
        if eltype(dloads) <: SArray
            dloads[i] = zero(eltype(dloads))
        else
            dloads[i] .= 0
        end
    end
    pressuredict = getpressuredict(problem)
    dh = getdh(problem)
    grid = dh.grid
    cell_coords = zeros(Ferrite.Vec{dim,T}, N)
    n_basefuncs = getnbasefunctions(facetvalues)
    for k in keys(pressuredict)
        t = -pressuredict[k] # traction = negative the pressure
        faceset = getfacesets(problem)[k]
        for (cellid, faceid) in faceset
            fe = dloads[cellid]
            getcoordinates!(cell_coords, grid, cellid)
            reinit!(facetvalues, cell_coords, faceid)
            for q_point in 1:getnquadpoints(facetvalues)
                dΓ = getdetJdV(facetvalues, q_point) # Facet area
                normal = getnormal(facetvalues, q_point) # Normal vector at quad point
                for i in 1:n_basefuncs
                    ϕ = shape_value(facetvalues, q_point, i) # Shape function value
                    for d in 1:dim
                        if fe isa SArray
                            fe = @set fe[(i - 1) * dim + d] += ϕ * t * normal[d] * dΓ
                        else
                            fe[(i - 1) * dim + d] += ϕ * t * normal[d] * dΓ
                        end
                    end
                end
            end
            dloads[cellid] = fe
        end
    end

    return dloads
end

# For heat transfer: surface heat flux (Neumann BC)
# Heat flux q is positive INTO the domain (heat source on boundary)
# Heat flux is NOT penalized - it's an external boundary condition
function _make_dloads(
    fes, problem::HeatTransferTopOptProblem, facetvalues::Ferrite.FacetValues
)
    dim = getdim(problem)
    N = nnodespercell(problem)
    T = floattype(problem)
    # Initialize with zeros
    dloads = deepcopy(fes)
    for i in eachindex(dloads)
        if eltype(dloads) <: SArray
            dloads[i] = zero(eltype(dloads))
        else
            dloads[i] .= 0
        end
    end

    heatfluxdict = getheatfluxdict(problem)
    if isempty(heatfluxdict)
        return dloads
    end

    dh = getdh(problem)
    grid = dh.grid
    cell_coords = zeros(Ferrite.Vec{dim,T}, N)
    n_basefuncs = getnbasefunctions(facetvalues)

    for (faceset_name, q) in heatfluxdict
        # q is heat flux (W/m²), positive = heat INTO domain
        # For thermal: fe[i] = ∫ ϕi * q dΓ
        faceset = getfacesets(problem)[faceset_name]
        for (cellid, faceid) in faceset
            fe = dloads[cellid]
            getcoordinates!(cell_coords, grid, cellid)
            reinit!(facetvalues, cell_coords, faceid)
            for q_point in 1:getnquadpoints(facetvalues)
                dΓ = getdetJdV(facetvalues, q_point)  # Facet area
                for i in 1:n_basefuncs
                    ϕ = shape_value(facetvalues, q_point, i)  # Shape function value
                    if fe isa SArray
                        # fe is a scalar for heat transfer (temperature DOF)
                        fe = @set fe[i] += ϕ * q * dΓ
                    else
                        fe[i] += ϕ * q * dΓ
                    end
                end
            end
            dloads[cellid] = fe
        end
    end

    return dloads
end

"""
    make_cload(problem)

Assemble a sparse vector for concentrated loads (point loads / point heat sources).
"""
function make_cload(problem::StiffnessTopOptProblem)
    T = floattype(problem)
    dim = getdim(problem)
    cloads = getcloaddict(problem)
    dh = getdh(problem)
    metadata = getmetadata(problem)
    node_dofs = metadata.node_dofs
    nnodes = size(node_dofs, 2)
    size(node_dofs, 1) >= dim || throw(
        ArgumentError(
            "make_cload: node_dofs has $(size(node_dofs, 1)) rows per node; expected at least $dim.",
        ),
    )
    inds = Int[]
    vals = T[]
    for nodeidx in keys(cloads)
        1 <= nodeidx <= nnodes || throw(
            ArgumentError(
                "make_cload: node index $nodeidx is outside the grid node range 1:$nnodes.",
            ),
        )
        load = cloads[nodeidx]
        length(load) == dim || throw(
            DimensionMismatch(
                "make_cload: expected a $dim-component load vector for node $nodeidx, got length $(length(load)).",
            ),
        )
        for dofidx in 1:dim
            force = load[dofidx]
            if force != 0
                dof = node_dofs[dofidx, nodeidx]
                dof != 0 || throw(
                    ArgumentError(
                        "make_cload: DOF $dofidx of node $nodeidx is not present in node_dofs.",
                    ),
                )
                push!(inds, dof)
                push!(vals, force)
            end
        end
    end
    return sparsevec(inds, vals, ndofs(dh))
end

# For heat transfer: concentrated heat sources (point sources).
# `getcloaddict` returns `Dict{node_index => [heat_source_value]}` (a 1-element
# vector, matching the structural format). The temperature DOF of node `n` is
# `node_dofs[1, n]` because the temperature field is scalar (1 DOF per node).
# Point heat sources are NOT penalized — they are external inputs.
function make_cload(problem::HeatTransferTopOptProblem)
    T = floattype(problem)
    dh = getdh(problem)
    metadata = getmetadata(problem)
    node_dofs = metadata.node_dofs
    nnodes = size(node_dofs, 2)
    cloads = getcloaddict(problem)
    inds = Int[]
    vals = T[]
    for nodeidx in keys(cloads)
        1 <= nodeidx <= nnodes || throw(
            ArgumentError(
                "make_cload: node index $nodeidx is outside the grid node range 1:$nnodes.",
            ),
        )
        load = cloads[nodeidx]
        length(load) == 1 || throw(
            DimensionMismatch(
                "make_cload: expected a scalar heat source (wrapped in a 1-element vector) for node $nodeidx, got length $(length(load)).",
            ),
        )
        value = only(load)
        if value != 0
            dof = node_dofs[1, nodeidx]
            dof != 0 || throw(
                ArgumentError(
                    "make_cload: temperature DOF of node $nodeidx is not present in node_dofs.",
                ),
            )
            push!(inds, dof)
            push!(vals, value)
        end
    end
    return sparsevec(inds, vals, ndofs(dh))
end

# ============================================================================
# Heat Transfer Problem Element Matrices
# ============================================================================

"""
    make_Kes_and_fes(problem::HeatTransferTopOptProblem, quad_order=2)

Compute element conductivity matrices and heat source vectors for heat transfer.

CRITICAL: Heat source q is NOT penalized during assembly.
- Conductivity: Ke[a,b] = ∫ k · ∇ϕa · ∇ϕb dΩ  (penalized: k(ρ) = ρ^p · k_0)
- Heat source: fe[b] = ∫ ϕb · q dΩ  (NOT penalized: q is external input)

This is the key mathematical difference from structural mechanics where body forces
are penalized (self-weight depends on density). Heat source is an external input
and should remain constant regardless of material density.

For thermal compliance minimization:
- J = Q^T T (total heat generated × average temperature)
- dJ/dx_e = -T_e^T Ke T_e · dρ_e/dx_e
"""
function make_Kes_and_fes(
    problem::HeatTransferTopOptProblem{dim,T}, quad_order, ::Type{Val{mat_type}}
) where {dim,T,mat_type}
    dh = getdh(problem)
    k = getk(problem)

    # Shape functions for the scalar temperature field. Use the interpolation
    # actually stored on the DofHandler so quadratic problems build quadratic
    # cell/facet values (hardcoding order 1 breaks celltype=:Quadratic problems).
    # Pass the interpolation as both function and geometric mapping because
    # TopOpt uses isoparametric elements; Ferrite defaults the geometric
    # mapping to linear Lagrange, which mismatches quadratic cell nodes.
    interpolation_space = _base_interpolation(dh.subdofhandlers[1].field_interpolations[1])
    refshape = Ferrite.getrefshape(interpolation_space)
    quadrature_rule = QuadratureRule{refshape}(quad_order)
    cellvalues = CellValues(quadrature_rule, interpolation_space, interpolation_space)
    facetvalues = FacetValues(
        FacetQuadratureRule{refshape}(quad_order), interpolation_space, interpolation_space
    )

    # Calculate element conductivity matrices
    n_basefuncs = getnbasefunctions(cellvalues)
    Kesize = n_basefuncs  # scalar field: one DOF per node

    MatrixType, VectorType = gettypes(T, Val{mat_type}, Val{Kesize})
    Kes, weights = _make_Kes_and_weights_heat(
        dh,
        Tuple{MatrixType,VectorType},
        Val{n_basefuncs},
        Val{Kesize},
        k,
        quadrature_rule,
        cellvalues,
    )
    # No body forces in heat transfer - weights is zeros
    # Surface heat flux is computed via _make_dloads (NOT penalized)
    dloads = _make_dloads(weights, problem, facetvalues)

    return Kes, weights, dloads, cellvalues, facetvalues
end

# Element conductivity matrices for heat transfer (scalar field)
# No body forces in heat transfer - weights should be zeros
# Surface heat flux is computed separately via _make_dloads
function _make_Kes_and_weights_heat(
    dh::DofHandler{dim},
    ::Type{Tuple{MatrixType,VectorType}},
    ::Type{Val{n_basefuncs}},
    ::Type{Val{Kesize}},
    k::T,
    quadrature_rule,
    cellvalues::CellValues,
) where {dim,T,MatrixType<:StaticArray,VectorType,n_basefuncs,Kesize}
    MatrixType <: SizedMatrix && throw(
        ArgumentError(
            "SizedMatrix not supported for heat transfer problems with StaticArrays."
        ),
    )
    nel = getncells(dh.grid)
    Kes = Symmetric{T,MatrixType}[]
    sizehint!(Kes, nel)
    # No body forces in heat transfer - weights should be zeros
    weights = [zeros(VectorType) for i in 1:nel]
    Ke_0 = Matrix{T}(undef, Kesize, Kesize)

    celliterator = CellIterator(dh)
    for (cell_idx, cell) in enumerate(celliterator)
        Ke_0 .= 0
        reinit!(cellvalues, cell)

        for q_point in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)
            for b in 1:n_basefuncs
                ∇ϕb = shape_gradient(cellvalues, q_point, b)

                for a in 1:n_basefuncs
                    ∇ϕa = shape_gradient(cellvalues, q_point, a)
                    # Conductivity matrix: Ke[a,b] = ∫ k · ∇ϕa · ∇ϕb dΩ
                    Ke_0[a, b] += k * dot(∇ϕa, ∇ϕb) * dΩ
                end
            end
        end
        # push!(Kes, Symmetric(SizedMatrix{Kesize, Kesize, T}(Ke_0)))
        push!(Kes, Symmetric(MatrixType(Ke_0)))
    end
    return Kes, weights
end

# Fallback for non-static arrays
# function _make_Kes_and_weights_heat(
#     dh::DofHandler,
#     ::Type{Tuple{MatrixType, VectorType}},
#     ::Type{Val{n_basefuncs}},
#     ::Type{Val{Kesize}},
#     k::T,
#     quadrature_rule,
#     cellvalues,
# ) where {dim, N, T, MatrixType, VectorType, n_basefuncs, Kesize}
#     nel = getncells(dh.grid)
#     Kes = [Symmetric(zeros(T, Kesize, Kesize), :U) for i in 1:nel]
#     # No body forces in heat transfer - weights should be zeros
#     weights = [zeros(T, Kesize) for i in 1:nel]
#     Ke_e = zero(T)

#     celliterator = CellIterator(dh)
#     for (cell_idx, cell) in enumerate(celliterator)
#         reinit!(cellvalues, cell)
#         for q_point in 1:getnquadpoints(cellvalues)
#             dΩ = getdetJdV(cellvalues, q_point)
#             for b in 1:n_basefuncs
#                 ∇ϕb = shape_gradient(cellvalues, q_point, b)
#                 for a in 1:n_basefuncs
#                     ∇ϕa = shape_gradient(cellvalues, q_point, a)
#                     Ke_e = k * dot(∇ϕa, ∇ϕb) * dΩ
#                     Kes[cell_idx].data[a, b] += Ke_e
#                 end
#             end
#         end
#     end
#     return Kes, weights
# end
