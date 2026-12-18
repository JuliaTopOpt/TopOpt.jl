"""
    assemble(problem, elementinfo, vars, penalty, xmin)

Assemble the global stiffness matrix and load vector of `problem` from the
element information and design variables, returning a [`GlobalFEAInfo`](@ref).
"""
function assemble(
    problem::AbstractTopOptProblem,
    elementinfo::ElementFEAInfo,
    vars=ones(floattype(problem), getncells(getdh(problem).grid)),
    penalty=PowerPenaltyFun(floattype(problem)(3.0)),
    xmin=floattype(problem)(0.001),
)
    globalinfo = GlobalFEAInfo(problem)
    assemble!(globalinfo, problem, elementinfo, vars, penalty, xmin)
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

    _K = K isa Symmetric ? K.data : K
    _K.nzval .= 0
    # Ferrite 1.x's `start_assemble(K, f)` zeroes both `K` and `f` by default
    # (`fillzero=true`). `K` is zeroed explicitly above, and `f` is seeded with
    # the non-penalized fixed load (concentrated/distributed loads) below, so we
    # disable `fillzero` to avoid clobbering `f` before the element assembly loop.
    if assemble_f
        f .= elementinfo.fixedload
    else
        f .= 0
    end
    assembler = Ferrite.start_assemble(_K, f; fillzero=false)

    global_dofs = zeros(Int, ndofs_per_cell(dh))

    celliterator = CellIterator(dh)
    for (i, cell) in enumerate(celliterator)
        # get global_dofs for cell#i
        celldofs!(global_dofs, dh, i)
        fe = fes[i]
        _Ke = rawmatrix(Kes[i])
        Ke = _Ke isa Symmetric ? _Ke.data : _Ke

        # Apply density interpolation
        if PENALTY_BEFORE_INTERPOLATION
            px = density(penalty(ρ[i]), xmin)
        else
            px = penalty(density(ρ[i], xmin))
        end
        Ke = px * Ke
        if assemble_f
            if _penalize_element_load(problem)
                fe = px * fe
            end
            Ferrite.assemble!(assembler, global_dofs, Ke, fe)
        else
            Ferrite.assemble!(assembler, global_dofs, Ke)
        end
    end

    #* apply boundary condition
    apply!(_K, f, ch)
    _invalidate_factorization!(globalinfo)

    return nothing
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

    dof_cells = elementinfo.metadata.dof_cells

    update_f!(
        f,
        fes,
        elementinfo.fixedload,
        dof_cells,
        ρ,
        penalty,
        xmin;
        penalize=_penalize_element_load(problem),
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
)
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
    for dofidx in eachindex(f)
        f[dofidx] = fixedload[dofidx]
        r = dof_cells.offsets[dofidx]:(dof_cells.offsets[dofidx + 1] - 1)
        for i in r
            cellidx, localidx = dof_cells.values[i]
            if penalize
                px = if PENALTY_BEFORE_INTERPOLATION
                    density(penalty(ρ[cellidx]), xmin)
                else
                    penalty(density(ρ[cellidx], xmin))
                end
                f[dofidx] += px * fes[cellidx][localidx]
            else
                f[dofidx] += fes[cellidx][localidx]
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
    length(dof_cells.offsets) == length(f) + 1 || throw(
        DimensionMismatch(
            "update_f!: dof_cells describes $(length(dof_cells.offsets) - 1) DOFs but f has length $(length(f)).",
        ),
    )
    for dofidx in eachindex(f)
        r = dof_cells.offsets[dofidx]:(dof_cells.offsets[dofidx + 1] - 1)
        for i in r
            cellidx, localidx = dof_cells.values[i]
            f[dofidx] += dloads[cellidx][localidx]
        end
    end
    return nothing
end

#=
function update_f!(f::CuVector, dof_cells, dloads)
    args = (f, dof_cells.offsets, dof_cells.values, dloads)
    callkernel(dev, assemble_kernel2, args)
    CUDAdrv.synchronize(ctx)

    return
end

function assemble_kernel2(f, dof_cells_offsets, dof_cells_values, dloads)
    i = @thread_global_index()
    offset = @total_threads()
    @inbounds while i <= length(f)
        r = dof_cells_offsets[i] : dof_cells_offsets[i+1]-1
        for i in r
            cellidx, localidx = dof_cells_values[i]
            f[i] += dloads[cellidx][localidx]
        end
        i += offset
    end
    return
end
=#
