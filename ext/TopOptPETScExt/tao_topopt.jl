function _petsc_allgatherv_local(values::AbstractVector{T}, comm) where {T}
    local_values = collect(T, values)
    counts = vec(MPI.Allgather(Int[length(local_values)], comm))
    total = sum(counts)
    out = Vector{T}(undef, total)
    if total > 0
        MPI.Allgatherv!(local_values, MPI.VBuffer(out, counts), comm)
    end
    return out
end

function _petsc_topopt_tao_constraint_data(prob, constraints, mask_fn, total_cells::Int)
    T = eltype(prob.density)
    regions, _ = _petsc_region_constraints(prob, constraints, mask_fn)
    ncon = 1 + length(regions)
    counts = vec(MPI.Allgather(Int[length(prob.density)], prob.comm))
    global_n = sum(counts)
    # The first row is the global volume fraction constraint; remaining rows are regions.
    local_weights = Matrix{T}(undef, length(prob.density), ncon)
    for e in eachindex(prob.density)
        local_weights[e, 1] = inv(T(total_cells))
        for (k, region) in enumerate(regions)
            local_weights[e, k + 1] = region.mask[e] ? inv(T(region.cell_count)) : zero(T)
        end
    end
    # Gather each constraint's local derivative row in rank order so it matches
    # PETSc's distributed design-vector column layout.
    rows = Int[]
    cols = Int[]
    vals = T[]
    # `Allgatherv!` works on flat vectors; use one collective per constraint row
    # to keep the layout simple and robust across MPI implementations.
    for c in 1:ncon
        local_row = Vector{T}(undef, length(prob.density))
        for e in eachindex(prob.density)
            local_row[e] = local_weights[e, c]
        end
        full_row = _petsc_allgatherv_local(local_row, prob.comm)
        rank = MPI.Comm_rank(prob.comm)
        if rank == 0
            for (j, value) in enumerate(full_row)
                iszero(value) && continue
                push!(rows, c)
                push!(cols, j)
                push!(vals, value)
            end
        end
    end
    J = if MPI.Comm_rank(prob.comm) == 0
        sparse(rows, cols, vals, ncon, global_n)
    else
        spzeros(T, 0, global_n)
    end
    region_targets = T[region.fraction for region in regions]
    return ncon, J, region_targets
end

function _petsc_topopt_tao_constraints(
    prob, x, volume_fraction::T, region_targets::Vector{T}, regions
) where {T}
    rank = MPI.Comm_rank(prob.comm)
    values = T[]
    local_sum = sum(x)
    global_volume = MPI.Allreduce(local_sum, +, prob.comm) / T(prod(prob.nels))
    if rank == 0
        push!(values, global_volume - volume_fraction)
    end
    for (region, target) in zip(regions, region_targets)
        local_region = zero(Float64)
        for e in eachindex(x)
            region.mask[e] && (local_region += x[e])
        end
        global_region = MPI.Allreduce(local_region, +, prob.comm) / T(region.cell_count)
        rank == 0 && push!(values, global_region - target)
    end
    return values
end

function _petsc_topopt_tao_constraints(
    prob::PETScDMPlexProblem, x, volume_fraction::T, region_targets::Vector{T}, regions
) where {T}
    rank = MPI.Comm_rank(prob.comm)
    values = T[]
    global_volume = MPI.Allreduce(sum(x), +, prob.comm) / T(prob.total_cells)
    if rank == 0
        push!(values, global_volume - volume_fraction)
    end
    for (region, target) in zip(regions, region_targets)
        local_region = zero(T)
        for e in eachindex(x)
            region.mask[e] && (local_region += x[e])
        end
        global_region = MPI.Allreduce(local_region, +, prob.comm) / T(region.cell_count)
        rank == 0 && push!(values, global_region - target)
    end
    return values
end

function _petsc_topopt_tao_driver(
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem};
    volume_fraction::Real=0.5,
    max_iter::Integer=50,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    load_weights=nothing,
    constraints=(),
    tao_type="almm",
    gatol::Real=1.0e-8,
    grtol::Real=1.0e-8,
    gttol::Real=1.0e-8,
    catol::Real=1.0e-8,
    crtol::Real=1.0e-8,
    max_funcs::Integer=10000,
    monitor=nothing,
    set_from_options::Bool=true,
)
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; rebuild it before optimizing."))
    T = eltype(prob.density)
    vf = convert(T, volume_fraction)
    (isfinite(vf) && zero(T) < vf <= one(T)) || throw(
        ArgumentError(
            "volume_fraction must be finite and in (0, 1], got $volume_fraction."
        ),
    )
    xmin_t = convert(T, xmin)
    isfinite(xmin_t) || throw(ArgumentError("xmin must be finite, got $xmin."))
    total_cells = prob isa PETScDMPlexProblem ? prob.total_cells : prod(prob.nels)
    mask_fn = prob isa PETScDMPlexProblem ? _dmplex_region_mask : _dmda_region_mask
    regions, _ = _petsc_region_constraints(prob, constraints, mask_fn)
    ncon = 1 + length(regions)
    _, J0, region_targets = _petsc_topopt_tao_constraint_data(
        prob, constraints, mask_fn, total_cells
    )
    rank = MPI.Comm_rank(prob.comm)
    global_n = Int(MPI.Allreduce(length(prob.density), +, prob.comm))
    # The constraint Jacobian is constant for volume constraints.
    history = T[]
    function fg(x, g)
        r = if prob isa PETScDMPlexProblem
            petsc_dmplex_forward(prob; density=x, penalty, xmin, ksp_opts, load_weights)
        else
            petsc_dmda_forward(prob; density=x, penalty, xmin, ksp_opts, load_weights)
        end
        g .= r.gradient
        return r.compliance
    end
    function constraints_cb(x)
        return _petsc_topopt_tao_constraints(prob, x, vf, region_targets, regions)
    end
    function jacobian_cb(x)
        return rank == 0 ? J0 : spzeros(T, 0, global_n)
    end
    result = petsc_tao_minimize(
        fg,
        copy(prob.density);
        lower=xmin_t,
        upper=one(T),
        tao_type=tao_type,
        gatol,
        grtol,
        gttol,
        catol,
        crtol,
        max_iter,
        max_funcs,
        comm=prob.comm,
        constraints=constraints_cb,
        constraint_jacobian=jacobian_cb,
        constraint_lower=zero(T),
        constraint_upper=zero(T),
        monitor=(x, obj, evals) -> push!(history, T(obj)),
        set_from_options,
    )
    volume = MPI.Allreduce(sum(result.x), +, prob.comm) / T(total_cells)
    region_volumes = T[]
    for region in regions
        local_sum = zero(T)
        for e in eachindex(result.x)
            region.mask[e] && (local_sum += result.x[e])
        end
        push!(region_volumes, MPI.Allreduce(local_sum, +, prob.comm) / T(region.cell_count))
    end
    copyto!(prob.density, result.x)
    return (;
        compliance=result.minimum,
        volume_fraction=volume,
        region_volume_fractions=region_volumes,
        iterations=result.iterations,
        converged_reason=result.reason,
        constraint_norm=result.constraint_norm,
        gradient_norm=result.gradient_norm,
        function_evaluations=result.function_evaluations,
        history,
        density=copy(result.x),
        local_density=result.x,
    )
end

"""
    petsc_tao_dmda_optimize!(prob; volume_fraction=0.5, constraints=(),
                             max_iter=50, penalty=3.0, xmin=1e-3,
                             ksp_opts=..., load_weights=nothing,
                             tao_type="almm", kwargs...)

Distributed exact-constraint TAO optimization for a `PETScDMDAProblem`. The
objective is the same compliance/thermal compliance evaluated by
[`petsc_dmda_forward`](@ref) and its local gradient; constraints are the exact
global volume fraction plus optional disjoint regional volume fractions using
the same `(mask, volume_fraction)` specification as [`petsc_dmda_optimize!`](@ref).
The constraints are enforced with PETSc TAO (default `almm`) using a distributed
local-row Jacobian, unlike the penalty approach in [`petsc_tao_minimize`](@ref).
"""
function petsc_tao_dmda_optimize!(prob::PETScDMDAProblem; kwargs...)
    return _petsc_topopt_tao_driver(prob; kwargs...)
end

"""
    petsc_tao_dmplex_optimize!(prob; volume_fraction=0.5, constraints=(),
                               max_iter=50, penalty=3.0, xmin=1e-3,
                               ksp_opts=..., load_weights=nothing,
                               tao_type="almm", kwargs...)

Distributed exact-constraint TAO optimization for a `PETScDMPlexProblem`,
using [`petsc_dmplex_forward`](@ref) for objective/gradient evaluation and exact
global plus optional regional volume constraints.
"""
function petsc_tao_dmplex_optimize!(prob::PETScDMPlexProblem; kwargs...)
    return _petsc_topopt_tao_driver(prob; kwargs...)
end
