# Helper to get the base scalar interpolation whether the stored interpolation is
# already scalar or a VectorizedInterpolation (e.g. ip^dim for vector fields).
_base_interpolation(ip::Ferrite.ScalarInterpolation) = ip
_base_interpolation(ip::Ferrite.VectorizedInterpolation) = ip.ip

function _default_quad_order(sp::AbstractTopOptProblem)
    return getgeomorder(sp) == 2 ? 3 : 2
end

@inline function _element_density(x, penalty, xmin)
    if PENALTY_BEFORE_INTERPOLATION
        return density(penalty(x), xmin)
    else
        return penalty(density(x, xmin))
    end
end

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
    ::Type{T}, # number type
    ::Any, # matrix type
    ::Any, # matrix size
) where {T}
    return Matrix{T}, Vector{T}
end

function _allocate_weights(::Type{VT}, ::Type{T}, nel::Int, n::Int) where {VT,T}
    if VT <: StaticArray
        return [zero(VT) for _ in 1:nel]
    else
        return [zeros(T, n) for _ in 1:nel]
    end
end
function _zero_element_vectors(fes)
    if isempty(fes)
        return copy(fes)
    end
    if eltype(fes) <: StaticArray
        return [zero(eltype(fes)) for _ in eachindex(fes)]
    else
        return [fill!(similar(v), zero(eltype(v))) for v in fes]
    end
end
function _store_load_vector!(dloads, cellid, buf)
    fe = dloads[cellid]
    if fe isa StaticArray
        dloads[cellid] = typeof(fe)(buf)
    else
        copyto!(fe, buf)
    end
    return nothing
end
function _read_load_vector!(buf, fe)
    for j in eachindex(buf)
        buf[j] = fe[j]
    end
    return buf
end

# Common fallbacks for all problem types
function initialize_K(sp::AbstractTopOptProblem)
    T = floattype(sp)
    return Symmetric(allocate_matrix(SparseMatrixCSC{T,Int}, sp.ch.dh))
end
initialize_f(sp::AbstractTopOptProblem) = zeros(floattype(sp), ndofs(sp.ch.dh))

function make_Kes_and_fes(problem::StiffnessTopOptProblem; cellvolumes=nothing)
    return make_Kes_and_fes(
        problem, _default_quad_order(problem), Val{:Static}; cellvolumes=cellvolumes
    )
end
function make_Kes_and_fes(problem::StiffnessTopOptProblem, quad_order; cellvolumes=nothing)
    return make_Kes_and_fes(problem, quad_order, Val{:Static}; cellvolumes=cellvolumes)
end
function make_Kes_and_fes(
    problem::StiffnessTopOptProblem, ::Type{Val{mat_type}}; cellvolumes=nothing
) where {mat_type}
    return make_Kes_and_fes(
        problem, _default_quad_order(problem), Val{mat_type}; cellvolumes=cellvolumes
    )
end
function make_Kes_and_fes(
    problem::StiffnessTopOptProblem, quad_order, ::Type{Val{mat_type}}; cellvolumes=nothing
) where {mat_type}
    T = floattype(problem)
    dim = getdim(problem)
    dh = getdh(problem)
    E = getE(problem)
    ν = getν(problem)
    ρ = getdensity(problem)

    interpolation_space = _base_interpolation(dh.subdofhandlers[1].field_interpolations[1])
    refshape = Ferrite.getrefshape(interpolation_space)

    planestress = getplanestress(problem)
    λ = planestress ? E * ν / (1 - ν^2) : E * ν / ((1 + ν) * (1 - 2 * ν))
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
        cellvalues;
        cellvolumes=cellvolumes,
    )
    dloads = _make_dloads(weights, problem, facevalues)

    return Kes, weights, dloads, cellvalues, facevalues
end

const g = [0.0, -9.81, 0.0] # N/kg or m/s^2; y is upward, so gravity points down

# Element stiffness matrices are StaticArrays for the default :Static/:SMatrix
# matrix types and dense Matrix/Vector otherwise.
# `weights` : a vector of element self-weight load vectors.
function _make_Kes_and_weights(
    dh::DofHandler{dim},
    ::Type{Tuple{MatrixType,VectorType}},
    ::Type{Val{n_basefuncs}},
    ::Type{Val{Kesize}},
    C::SymmetricTensor{4,dim,T},
    ρ,
    quadrature_rule,
    cellvalues::CellValues;
    cellvolumes=nothing,
) where {dim,T,MatrixType<:AbstractMatrix{T},VectorType,n_basefuncs,Kesize}
    nel = getncells(dh.grid)
    gravity = ntuple(d -> d == 2 ? -T(9.81) : zero(T), dim)
    body_force = ntuple(d -> T(ρ) * gravity[d], dim)
    has_body_force = any(x -> !iszero(x), body_force)

    Kes = Symmetric{T,MatrixType}[]
    sizehint!(Kes, nel)
    weights = _allocate_weights(VectorType, T, nel, Kesize)
    Ke_0 = Matrix{T}(undef, Kesize, Kesize)
    fe_buf = has_body_force ? zeros(T, Kesize) : T[]
    GradT = Ferrite.shape_gradient_type(cellvalues)
    ValT = Ferrite.shape_value_type(cellvalues)
    grads = Vector{GradT}(undef, n_basefuncs)
    vals = has_body_force ? Vector{ValT}(undef, n_basefuncs) : ValT[]
    cell_cache = CellCache(dh, UpdateFlags(; dofs=false))

    for k in 1:nel
        fill!(Ke_0, zero(T))
        has_body_force && fill!(fe_buf, zero(T))
        reinit!(cell_cache, k)
        reinit!(cellvalues, cell_cache)
        volume = zero(T)
        for q_point in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)
            volume += dΩ
            for b in 1:n_basefuncs
                grads[b] = shape_gradient(cellvalues, q_point, b)
                if has_body_force
                    vals[b] = shape_value(cellvalues, q_point, b)
                end
            end
            if has_body_force
                for b in 1:n_basefuncs
                    ϕb = vals[b]
                    for d2 in 1:dim
                        fe_buf[(b - 1) * dim + d2] += ϕb * body_force[d2] * dΩ
                    end
                end
            end
            for b in 1:n_basefuncs
                ∇ϕb = grads[b]
                col_offset = (b - 1) * dim
                for a in 1:b
                    ∇ϕa = grads[a]
                    Kloc = dotdot(∇ϕa, C, ∇ϕb)
                    row_offset = (a - 1) * dim
                    if a == b
                        for d2 in 1:dim, d1 in 1:dim
                            Ke_0[row_offset + d1, col_offset + d2] += Kloc[d1, d2] * dΩ
                        end
                    else
                        for d2 in 1:dim, d1 in 1:dim
                            Ke_0[row_offset + d1, col_offset + d2] += Kloc[d1, d2] * dΩ
                            Ke_0[col_offset + d1, row_offset + d2] += Kloc[d2, d1] * dΩ
                        end
                    end
                end
            end
        end
        if has_body_force
            _store_load_vector!(weights, k, fe_buf)
        end
        if cellvolumes !== nothing
            cellvolumes[k] = volume
        end
        if MatrixType <: SizedMatrix # Work around because full constructor errors
            push!(Kes, Symmetric(SizedMatrix{Kesize,Kesize,T}(Ke_0)))
        else
            push!(Kes, Symmetric(MatrixType(Ke_0)))
        end
    end
    return Kes, weights
end

"""
    _make_dloads(fes, problem, facevalues)

Assemble distributed loads for boundary (face) loads.

For structural problems: returns boundary traction/pressure loads.
For heat transfer problems: returns boundary heat flux loads.
"""
function _make_dloads(
    fes, problem::StiffnessTopOptProblem, facetvalues::Ferrite.FacetValues
)
    dim = getdim(problem)
    N = nnodespercell(problem)
    T = floattype(problem)
    dloads = _zero_element_vectors(fes)
    pressuredict = getpressuredict(problem)
    dh = getdh(problem)
    grid = dh.grid
    cell_coords = zeros(Ferrite.Vec{dim,T}, N)
    n_basefuncs = getnbasefunctions(facetvalues)
    ndof_pc = dim * n_basefuncs
    buf = zeros(T, ndof_pc)
    facesets = getfacesets(problem)
    for k in keys(pressuredict)
        t = -pressuredict[k] # traction = negative the pressure
        iszero(t) && continue
        faceset = facesets[k]
        for (cellid, faceid) in faceset
            _read_load_vector!(buf, dloads[cellid])
            getcoordinates!(cell_coords, grid, cellid)
            reinit!(facetvalues, cell_coords, faceid)
            for q_point in 1:getnquadpoints(facetvalues)
                dΓ = getdetJdV(facetvalues, q_point) # Facet area
                normal = getnormal(facetvalues, q_point) # Normal vector at quad point
                for i in 1:n_basefuncs
                    ϕ = shape_value(facetvalues, q_point, i) # Shape function value
                    for d in 1:dim
                        buf[(i - 1) * dim + d] += ϕ * t * normal[d] * dΓ
                    end
                end
            end
            _store_load_vector!(dloads, cellid, buf)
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
    dloads = _zero_element_vectors(fes)
    heatfluxdict = getheatfluxdict(problem)
    convectiondict = getconvectiondict(problem)
    (isempty(heatfluxdict) && isempty(convectiondict)) && return dloads

    dh = getdh(problem)
    grid = dh.grid
    cell_coords = zeros(Ferrite.Vec{dim,T}, N)
    n_basefuncs = getnbasefunctions(facetvalues)
    buf = zeros(T, n_basefuncs)
    facesets = getfacesets(problem)

    for (faceset_name, q) in heatfluxdict
        iszero(q) && continue
        faceset = facesets[faceset_name]
        for (cellid, faceid) in faceset
            _read_load_vector!(buf, dloads[cellid])
            getcoordinates!(cell_coords, grid, cellid)
            reinit!(facetvalues, cell_coords, faceid)
            for q_point in 1:getnquadpoints(facetvalues)
                dΓ = getdetJdV(facetvalues, q_point)  # Facet area
                for i in 1:n_basefuncs
                    ϕ = shape_value(facetvalues, q_point, i)  # Shape function value
                    buf[i] += ϕ * q * dΓ
                end
            end
            _store_load_vector!(dloads, cellid, buf)
        end
    end

    # Convective (Robin) boundary load: ∫ ϕ h T∞ dΓ. This is an external
    # thermal load and is not penalized by the material density.
    for (faceset_name, (h, Tinf)) in convectiondict
        (iszero(h) || iszero(Tinf)) && continue
        ambient_flux = h * Tinf
        faceset = facesets[faceset_name]
        for (cellid, faceid) in faceset
            _read_load_vector!(buf, dloads[cellid])
            getcoordinates!(cell_coords, grid, cellid)
            reinit!(facetvalues, cell_coords, faceid)
            for q_point in 1:getnquadpoints(facetvalues)
                dΓ = getdetJdV(facetvalues, q_point)
                for i in 1:n_basefuncs
                    ϕ = shape_value(facetvalues, q_point, i)
                    buf[i] += ϕ * ambient_flux * dΓ
                end
            end
            _store_load_vector!(dloads, cellid, buf)
        end
    end

    return dloads
end

"""
    assemble_convection_matrix(problem::HeatTransferTopOptProblem; quad_order=...)

Assemble the constant Robin boundary conductance matrix
`K_conv = ∫ h N^T N dΓ` over all facesets in `getconvectiondict(problem)`.
The matrix is independent of the material density. Returns a sparse matrix
of size `(ndofs, ndofs)` with zero nonzeros when no convection is defined.
"""
function assemble_convection_matrix(
    problem::HeatTransferTopOptProblem{dim,T}; quad_order=_default_quad_order(problem)
) where {dim,T}
    convectiondict = getconvectiondict(problem)
    dh = getdh(problem)
    n = ndofs(dh)
    isempty(convectiondict) && return spzeros(T, n, n)

    grid = dh.grid
    facesets = getfacesets(problem)
    interpolation_space = _base_interpolation(dh.subdofhandlers[1].field_interpolations[1])
    refshape = Ferrite.getrefshape(interpolation_space)
    quadrature_rule = FacetQuadratureRule{refshape}(quad_order)
    facetvalues = FacetValues(quadrature_rule, interpolation_space, interpolation_space)

    n_basefuncs = getnbasefunctions(facetvalues)
    cell_coords = zeros(Ferrite.Vec{dim,T}, nnodespercell(problem))
    global_dofs = zeros(Int, ndofs_per_cell(dh))
    I = Int[]
    J = Int[]
    V = T[]

    for (faceset_name, (h, _)) in convectiondict
        iszero(h) && continue
        haskey(facesets, faceset_name) || throw(
            ArgumentError(
                "Unknown faceset $(repr(faceset_name)) in convection. Available facesets: $(collect(keys(facesets))).",
            ),
        )
        faceset = facesets[faceset_name]
        for (cellid, faceid) in faceset
            getcoordinates!(cell_coords, grid, cellid)
            reinit!(facetvalues, cell_coords, faceid)
            celldofs!(global_dofs, dh, cellid)
            size(global_dofs, 1) >= n_basefuncs || throw(
                DimensionMismatch(
                    "Convection assembly: cell has $(size(global_dofs, 1)) DOFs but facet has $n_basefuncs basis functions.",
                ),
            )
            K_face = zeros(T, n_basefuncs, n_basefuncs)
            for q_point in 1:getnquadpoints(facetvalues)
                dΓ = getdetJdV(facetvalues, q_point)
                for i in 1:n_basefuncs
                    ϕ_i = shape_value(facetvalues, q_point, i)
                    for j in 1:n_basefuncs
                        ϕ_j = shape_value(facetvalues, q_point, j)
                        K_face[i, j] += ϕ_i * ϕ_j * h * dΓ
                    end
                end
            end
            for i in 1:n_basefuncs, j in 1:n_basefuncs
                push!(I, global_dofs[i])
                push!(J, global_dofs[j])
                push!(V, K_face[i, j])
            end
        end
    end

    return sparse(I, J, V, n, n)
end

function _cload_entries(problem::StiffnessTopOptProblem)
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
    sizehint!(inds, length(cloads) * dim)
    sizehint!(vals, length(cloads) * dim)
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
    return inds, vals
end

"""
    make_cload(problem)

Assemble a sparse vector for concentrated loads (point loads / point heat sources).
"""
function make_cload(problem::StiffnessTopOptProblem)
    dh = getdh(problem)
    inds, vals = _cload_entries(problem)
    return sparsevec(inds, vals, ndofs(dh))
end

# For heat transfer: concentrated heat sources (point sources).
# `getcloaddict` returns `Dict{node_index => [heat_source_value]}` (a 1-element
# vector, matching the structural format). The temperature DOF of node `n` is
# `node_dofs[1, n]` because the temperature field is scalar (1 DOF per node).
# Point heat sources are NOT penalized — they are external inputs.
function _cload_entries(problem::HeatTransferTopOptProblem)
    T = floattype(problem)
    dh = getdh(problem)
    metadata = getmetadata(problem)
    node_dofs = metadata.node_dofs
    nnodes = size(node_dofs, 2)
    cloads = getcloaddict(problem)
    inds = Int[]
    vals = T[]
    sizehint!(inds, length(cloads))
    sizehint!(vals, length(cloads))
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
    return inds, vals
end
function _cload_entries(problem::HeatConductionProblem)
    T = floattype(problem)
    dh = getdh(problem)
    metadata = getmetadata(problem)
    node_dofs = metadata.node_dofs
    nnodes = size(node_dofs, 2)
    cloads = problem.cloaddict
    inds = Int[]
    vals = T[]
    sizehint!(inds, length(cloads))
    sizehint!(vals, length(cloads))
    for (nodeidx, value) in cloads
        1 <= nodeidx <= nnodes || throw(
            ArgumentError(
                "make_cload: node index $nodeidx is outside the grid node range 1:$nnodes.",
            ),
        )
        if !iszero(value)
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
    return inds, vals
end
function make_cload(problem::HeatTransferTopOptProblem)
    dh = getdh(problem)
    inds, vals = _cload_entries(problem)
    return sparsevec(inds, vals, ndofs(dh))
end

function _add_cload!(f::AbstractVector{T}, problem::AbstractTopOptProblem) where {T}
    dh = getdh(problem)
    length(f) == ndofs(dh) || throw(
        DimensionMismatch(
            "add_cload!: expected a load vector of length $(ndofs(dh)), got $(length(f)).",
        ),
    )
    inds, vals = _cload_entries(problem)
    for i in eachindex(inds, vals)
        dof = inds[i]
        1 <= dof <= length(f) || throw(BoundsError(f, dof))
        f[dof] += vals[i]
    end
    return f
end

# ============================================================================
# Heat Transfer Problem Element Matrices
# ============================================================================

"""
    make_Kes_and_fes(problem::HeatTransferTopOptProblem, quad_order=default_quad_order(problem))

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
function make_Kes_and_fes(problem::HeatTransferTopOptProblem; cellvolumes=nothing)
    return make_Kes_and_fes(
        problem, _default_quad_order(problem), Val{:Static}; cellvolumes=cellvolumes
    )
end
function make_Kes_and_fes(
    problem::HeatTransferTopOptProblem, quad_order; cellvolumes=nothing
)
    return make_Kes_and_fes(problem, quad_order, Val{:Static}; cellvolumes=cellvolumes)
end
function make_Kes_and_fes(
    problem::HeatTransferTopOptProblem, ::Type{Val{mat_type}}; cellvolumes=nothing
) where {mat_type}
    return make_Kes_and_fes(
        problem, _default_quad_order(problem), Val{mat_type}; cellvolumes=cellvolumes
    )
end
function make_Kes_and_fes(
    problem::HeatTransferTopOptProblem{dim,T},
    quad_order,
    ::Type{Val{mat_type}};
    cellvolumes=nothing,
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
        cellvalues;
        cellvolumes=cellvolumes,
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
    cellvalues::CellValues;
    cellvolumes=nothing,
) where {dim,T,MatrixType<:AbstractMatrix{T},VectorType,n_basefuncs,Kesize}
    nel = getncells(dh.grid)
    Kes = Symmetric{T,MatrixType}[]
    sizehint!(Kes, nel)
    weights = _allocate_weights(VectorType, T, nel, Kesize)
    Ke_0 = Matrix{T}(undef, Kesize, Kesize)
    GradT = Ferrite.shape_gradient_type(cellvalues)
    grads = Vector{GradT}(undef, n_basefuncs)
    cell_cache = CellCache(dh, UpdateFlags(; dofs=false))

    for cell_idx in 1:nel
        fill!(Ke_0, zero(T))
        reinit!(cell_cache, cell_idx)
        reinit!(cellvalues, cell_cache)
        volume = zero(T)
        for q_point in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)
            volume += dΩ
            for b in 1:n_basefuncs
                grads[b] = shape_gradient(cellvalues, q_point, b)
            end
            for b in 1:n_basefuncs
                ∇ϕb = grads[b]
                for a in 1:b
                    val = k * dot(grads[a], ∇ϕb) * dΩ
                    Ke_0[a, b] += val
                    if a != b
                        Ke_0[b, a] += val
                    end
                end
            end
        end
        if cellvolumes !== nothing
            cellvolumes[cell_idx] = volume
        end
        if MatrixType <: SizedMatrix # Work around because full constructor errors
            push!(Kes, Symmetric(SizedMatrix{Kesize,Kesize,T}(Ke_0)))
        else
            push!(Kes, Symmetric(MatrixType(Ke_0)))
        end
    end
    return Kes, weights
end
