"""
    assemble(problem, elementinfo, vars, penalty, xmin; apply_inhomogeneous=true)

Assemble the global stiffness matrix and load vector of `problem` from the
element information and design variables, returning a [`GlobalFEAInfo`](@ref).
"""
function assemble(
    problem::AbstractTopOptProblem,
    elementinfo::ElementFEAInfo,
    vars=ones(floattype(problem), getncells(getdh(problem).grid)),
    penalty=PowerPenaltyFun(floattype(problem)(3.0)),
    xmin=floattype(problem)(0.001);
    apply_inhomogeneous::Bool=true,
)
    globalinfo = GlobalFEAInfo(problem)
    assemble!(
        globalinfo,
        problem,
        elementinfo,
        vars,
        penalty,
        xmin;
        apply_inhomogeneous=apply_inhomogeneous,
    )
    return globalinfo
end

# Assembly for all problem types
# For structural: fes contains body forces (penalized), fixedload contains concentrated/distributed loads (not penalized)
# For heat transfer: fes is zeros (no body forces), fixedload contains heat source (not penalized)
#
# Note: ρ should be a full density vector (length = nel) with values already accounting for
# black (density=1) and white (density=xmin) elements. Use FixedElementProjectorFun to map
# free variables to full densities.
_penalize_element_load(::StiffnessTopOptProblem) = true
_penalize_element_load(::HeatTransferTopOptProblem) = false

function assemble!(
    globalinfo::GlobalFEAInfo,
    problem::AbstractTopOptProblem,
    elementinfo::ElementFEAInfo,
    ρ=ones(floattype(problem), getncells(getdh(problem).grid)),
    penalty=PowerPenaltyFun(floattype(problem)(3.0)),
    xmin=floattype(problem)(0.001);
    assemble_f=true,
    apply_inhomogeneous::Bool=true,
)
    ch = problem.ch
    dh = ch.dh
    K, f = globalinfo.K, globalinfo.f
    Kes, fes = elementinfo.Kes, elementinfo.fes
    length(ρ) == length(Kes) || throw(
        DimensionMismatch(
            "assemble!: expected $(length(Kes)) design variables, got $(length(ρ))."
        ),
    )
    cell_dofs = elementinfo.metadata.cell_dofs
    size(cell_dofs, 2) == length(Kes) || throw(
        DimensionMismatch(
            "assemble!: cell_dofs has $(size(cell_dofs, 2)) cells but elementinfo has $(length(Kes)).",
        ),
    )

    _K = K isa Symmetric ? K.data : K
    _K isa SparseMatrixCSC || throw(
        ArgumentError(
            "assemble!: GlobalFEAInfo.K must be a SparseMatrixCSC (optionally wrapped in Symmetric); dense global matrices are not supported.",
        ),
    )
    _K.nzval .= 0
    # Ferrite 1.x's `start_assemble(K, f)` zeroes both `K` and `f` by default
    # (`fillzero=true`). `K` is zeroed explicitly above, and `f` is seeded with
    # the non-penalized fixed load (concentrated/distributed loads) below, so we
    # disable `fillzero` to avoid clobbering `f` before the element assembly loop.
    if assemble_f
        f .= elementinfo.fixedload
    else
        fill!(f, zero(eltype(f)))
    end
    has_element_load = assemble_f && any(fe -> any(x -> !iszero(x), fe), fes)
    assembler = Ferrite.start_assemble(
        _K, f; fillzero=false, maxcelldofs_hint=size(cell_dofs, 1)
    )

    penalize_load = _penalize_element_load(problem)
    for i in axes(cell_dofs, 2)
        _Ke = rawmatrix(Kes[i])
        size(_Ke, 1) == size(cell_dofs, 1) || throw(
            DimensionMismatch(
                "assemble!: element $i has matrix size $(size(_Ke)) but cell_dofs has $(size(cell_dofs, 1)) local DOFs.",
            ),
        )
        Ke = _Ke isa Symmetric ? _Ke.data : _Ke
        px = _element_density(ρ[i], penalty, xmin)
        Ke = px * Ke
        dofs = @view cell_dofs[:, i]
        if has_element_load
            fe = fes[i]
            if penalize_load
                fe = px * fe
            end
            Ferrite.assemble!(assembler, dofs, Ke, fe)
        else
            Ferrite.assemble!(assembler, dofs, Ke)
        end
    end

    # Add the constant Robin boundary conductance before applying Dirichlet
    # conditions so the constrained system includes the convective term.
    _add_convection_matrix!(_K, elementinfo)

    # Apply boundary conditions. With `apply_inhomogeneous=false` this solves
    # the homogeneous (tangent/adjoint) system with zero prescribed values.
    apply!(_K, f, ch, !apply_inhomogeneous)
    _invalidate_factorization!(globalinfo)

    return nothing
end

function _add_convection_matrix!(K::AbstractMatrix, elementinfo::ElementFEAInfo)
    R = elementinfo.convectionmatrix
    nnz(R) == 0 && return K
    K isa SparseMatrixCSC || throw(
        ArgumentError(
            "assemble!: convection assembly requires a SparseMatrixCSC global matrix; got $(typeof(K)).",
        ),
    )
    size(R) == size(K) || throw(
        DimensionMismatch(
            "assemble!: convection matrix has size $(size(R)); expected $(size(K))."
        ),
    )
    rows = rowvals(R)
    vals = nonzeros(R)
    for col in axes(R, 2)
        for ptr in nzrange(R, col)
            K[rows[ptr], col] += vals[ptr]
        end
    end
    return K
end

function assemble_f(
    problem::AbstractTopOptProblem,
    elementinfo::ElementFEAInfo,
    vars::AbstractVector,
    penalty,
    xmin=floattype(problem)(1) / 1000,
)
    f = get_f(problem, vars)
    assemble_f!(f, problem, elementinfo, vars, penalty, xmin)
    return f
end
function get_f(problem::AbstractTopOptProblem, vars::AbstractVector)
    length(vars) == getncells(problem) || throw(
        DimensionMismatch(
            "get_f: expected $(getncells(problem)) design variables, got $(length(vars)).",
        ),
    )
    return zeros(floattype(problem), ndofs(problem.ch.dh))
end

"""
    assemble_f!(f, problem, elementinfo, ρ, penalty, xmin)

Assemble the global load vector `f` in place from the element load vectors and
concentrated/distributed loads.
"""
function assemble_f!(
    f::AbstractVector,
    problem::AbstractTopOptProblem,
    elementinfo::ElementFEAInfo,
    ρ::AbstractVector,
    penalty,
    xmin,
)
    fes = elementinfo.fes
    length(f) == length(elementinfo.fixedload) || throw(
        DimensionMismatch(
            "assemble_f!: expected a load vector of length $(length(elementinfo.fixedload)), got $(length(f)).",
        ),
    )
    length(ρ) == length(fes) || throw(
        DimensionMismatch(
            "assemble_f!: expected $(length(fes)) design variables, got $(length(ρ))."
        ),
    )

    metadata = elementinfo.metadata

    update_f!(
        f,
        fes,
        elementinfo.fixedload,
        metadata.dof_cells,
        ρ,
        penalty,
        xmin;
        penalize=_penalize_element_load(problem),
        cell_dofs=metadata.cell_dofs,
    )
    return f
end

function update_f!(
    f::AbstractVector,
    fes,
    fixedload,
    dof_cells,
    ρ::AbstractVector,
    penalty,
    xmin;
    penalize::Bool=true,
    cell_dofs=nothing,
)
    Base.require_one_based_indexing(f)
    length(f) == length(fixedload) || throw(
        DimensionMismatch(
            "update_f!: expected a load vector of length $(length(fixedload)), got $(length(f)).",
        ),
    )
    length(ρ) == length(fes) || throw(
        DimensionMismatch(
            "update_f!: expected $(length(fes)) design variables, got $(length(ρ))."
        ),
    )

    if cell_dofs !== nothing
        size(cell_dofs, 2) == length(fes) || throw(
            DimensionMismatch(
                "update_f!: cell_dofs has $(size(cell_dofs, 2)) cells but fes has length $(length(fes)).",
            ),
        )
        copyto!(f, fixedload)
        has_load = any(fe -> any(x -> !iszero(x), fe), fes)
        has_load || return nothing
        n_local = size(cell_dofs, 1)
        for cellidx in eachindex(fes)
            fe = fes[cellidx]
            any(x -> !iszero(x), fe) || continue
            px = if penalize
                _element_density(ρ[cellidx], penalty, xmin)
            else
                one(eltype(f))
            end
            for localidx in 1:n_local
                val = fe[localidx]
                iszero(val) && continue
                dof = cell_dofs[localidx, cellidx]
                f[dof] += px * val
            end
        end
        return nothing
    end

    length(dof_cells.offsets) == length(f) + 1 || throw(
        DimensionMismatch(
            "update_f!: dof_cells describes $(length(dof_cells.offsets) - 1) DOFs but f has length $(length(f)).",
        ),
    )
    dof_cells.offsets[1] == 1 || throw(
        ArgumentError(
            "update_f!: dof_cells.offsets must be one-based (got first offset $(dof_cells.offsets[1])).",
        ),
    )
    px_values = if penalize
        Vector{eltype(f)}(undef, length(fes))
    else
        nothing
    end
    if px_values !== nothing
        for i in eachindex(fes)
            px_values[i] = _element_density(ρ[i], penalty, xmin)
        end
    end
    for dofidx in eachindex(f)
        f[dofidx] = fixedload[dofidx]
        r = dof_cells.offsets[dofidx]:(dof_cells.offsets[dofidx + 1] - 1)
        for i in r
            cellidx, localidx = dof_cells.values[i]
            val = fes[cellidx][localidx]
            iszero(val) && continue
            if penalize
                f[dofidx] += px_values[cellidx] * val
            else
                f[dofidx] += val
            end
        end
    end

    return nothing
end

function assemble_f!(f::AbstractVector, problem, dloads)
    length(f) == ndofs(getdh(problem)) || throw(
        DimensionMismatch(
            "assemble_f!: expected a load vector of length $(ndofs(getdh(problem))), got $(length(f)).",
        ),
    )
    metadata = problem.metadata
    dof_cells = metadata.dof_cells
    update_f!(f, dof_cells, dloads)
    return f
end

function update_f!(f::AbstractVector, dof_cells, dloads)
    Base.require_one_based_indexing(f)
    length(dof_cells.offsets) == length(f) + 1 || throw(
        DimensionMismatch(
            "update_f!: dof_cells describes $(length(dof_cells.offsets) - 1) DOFs but f has length $(length(f)).",
        ),
    )
    dof_cells.offsets[1] == 1 || throw(
        ArgumentError(
            "update_f!: dof_cells.offsets must be one-based (got first offset $(dof_cells.offsets[1])).",
        ),
    )
    length(dof_cells.offsets) >= 2 &&
    dof_cells.offsets[end] - 1 == length(dof_cells.values) || throw(
        DimensionMismatch(
            "update_f!: dof_cells offsets end at $(dof_cells.offsets[end] - 1) but values has length $(length(dof_cells.values)).",
        ),
    )
    isempty(dloads) && return nothing
    has_load = any(fe -> any(x -> !iszero(x), fe), dloads)
    has_load || return nothing
    for dofidx in eachindex(f)
        r = dof_cells.offsets[dofidx]:(dof_cells.offsets[dofidx + 1] - 1)
        for i in r
            cellidx, localidx = dof_cells.values[i]
            f[dofidx] += dloads[cellidx][localidx]
        end
    end
    return nothing
end
