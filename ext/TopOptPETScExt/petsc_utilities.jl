const _PETSC_SOLVER_PRESETS = Dict{Symbol,NamedTuple}(
    :cg_jacobi => (; ksp_type="cg", pc_type="jacobi"),
    :cg_gamg => (; ksp_type="cg", pc_type="gamg"),
    :cg_mg => (; ksp_type="cg", pc_type="mg"),
    :gmres_jacobi => (; ksp_type="gmres", pc_type="jacobi"),
    :gmres_ilu => (; ksp_type="gmres", pc_type="ilu"),
    :gmres_asm => (; ksp_type="gmres", pc_type="asm"),
    :gmres_bjacobi => (; ksp_type="gmres", pc_type="bjacobi"),
    :preonly_lu => (; ksp_type="preonly", pc_type="lu"),
    :cg_bddc => (; ksp_type="cg", pc_type="bddc"),
    :cg_hypre => (; ksp_type="cg", pc_type="hypre"),
    :gmres_hypre => (; ksp_type="gmres", pc_type="hypre"),
)

"""
    petsc_solver_preset(preset::Symbol; ksp_rtol=1e-8, ksp_atol=nothing,
                        max_iter=nothing)

Return a `NamedTuple` of PETSc KSP/PC options for a named preconditioner
preset, suitable for splatting into any `ksp_opts` keyword in this extension.
Available presets are `:cg_jacobi`, `:cg_gamg`, `:cg_mg`, `:gmres_jacobi`,
`:gmres_ilu`, `:gmres_asm`, `:gmres_bjacobi`, and `:preonly_lu`.
"""
function petsc_solver_preset(
    preset::Symbol;
    ksp_rtol::Union{Nothing,Real}=1.0e-8,
    ksp_atol::Union{Nothing,Real}=nothing,
    max_iter::Union{Nothing,Integer}=nothing,
    extra_options=nothing,
)
    haskey(_PETSC_SOLVER_PRESETS, preset) || throw(
        ArgumentError(
            "unknown PETSc solver preset $(repr(preset)); available presets: $(sort(collect(keys(_PETSC_SOLVER_PRESETS)))).",
        ),
    )
    opts = Dict{Symbol,Any}(pairs(_PETSC_SOLVER_PRESETS[preset]))
    ksp_rtol === nothing || (opts[:ksp_rtol] = Float64(ksp_rtol))
    ksp_atol === nothing || (opts[:ksp_atol] = Float64(ksp_atol))
    max_iter === nothing || (opts[:ksp_max_it] = Int(max_iter))
    if extra_options !== nothing
        pairs_iter =
            extra_options isa NamedTuple ? pairs(extra_options) : pairs(extra_options)
        for (key, value) in pairs_iter
            opts[Symbol(key)] = value
        end
    end
    return NamedTuple{Tuple(keys(opts))}(Tuple(values(opts)))
end

"""
    petsc_set_solver_preset!(solver, preset::Symbol; ksp_rtol=nothing)

Reconfigure the cached KSP/PC of a TopOpt solver with a named preset. The
solver must have run once so its PETSc state exists.
"""
function petsc_set_solver_preset!(
    solver::GenericFEASolver, preset::Symbol; ksp_rtol::Union{Nothing,Real}=nothing
)
    ksp = _petsc_solver_ksp(solver)
    ksp === nothing && throw(
        ArgumentError(
            "petsc_set_solver_preset! requires a cached PETSc KSP; run the solver once first.",
        ),
    )
    opts = petsc_solver_preset(preset; ksp_rtol)
    PETSc.set_type!(ksp, Symbol(opts.ksp_type))
    PETSc.set_type!(PETSc.pc(ksp), Symbol(opts.pc_type))
    if haskey(opts, :ksp_rtol)
        PETSc.set_tolerances!(ksp; rtol=Float64(opts.ksp_rtol))
    end
    return ksp
end

"""
    petsc_set_option!(key, value=nothing; petsclib=nothing)

Set a PETSc global options-database entry. Keys may be given with or without a
leading dash. Passing `nothing` creates a boolean flag.
"""
function petsc_set_option!(key::AbstractString, value=nothing; petsclib=nothing)
    pc = _ensure_petsc_initialized!(petsclib === nothing ? _petsc_lib(Float64) : petsclib)
    name = String(key)
    startswith(name, "-") && (name = name[2:end])
    isempty(name) && throw(ArgumentError("PETSc option key must not be empty."))
    PETSc.global_options(pc)[name] = value
    return nothing
end

"""
    petsc_clear_option!(key; petsclib=nothing)

Remove an entry from the PETSc global options database.
"""
function petsc_clear_option!(key::AbstractString; petsclib=nothing)
    pc = _ensure_petsc_initialized!(petsclib === nothing ? _petsc_lib(Float64) : petsclib)
    name = String(key)
    startswith(name, "-") && (name = name[2:end])
    isempty(name) && throw(ArgumentError("PETSc option key must not be empty."))
    PETSc.global_options(pc)[name] = false
    return nothing
end

"""
    petsc_load_options_file(path; comm=MPI.COMM_WORLD, require=true,
                            petsclib=nothing)

Read options from a PETSc options file into the global PETSc options database.
With `require=true`, a missing or unreadable file raises an error.
"""
function petsc_load_options_file(
    path::AbstractString; comm=MPI.COMM_WORLD, require::Bool=true, petsclib=nothing
)
    pc = _ensure_petsc_initialized!(petsclib === nothing ? _petsc_lib(Float64) : petsclib)
    file = abspath(String(path))
    require &&
        !isfile(file) &&
        throw(ArgumentError("PETSc options file does not exist: $file"))
    opts = PETSc.global_options(pc)
    flag = require ? PETSc.LibPETSc.PETSC_TRUE : PETSc.LibPETSc.PETSC_FALSE
    PETSc.LibPETSc.PetscOptionsInsertFile(pc, comm, opts, file, flag)
    return file
end

function _petsc_options_target(obj)
    if obj isa GenericFEASolver
        ksp = _petsc_solver_ksp(obj)
        ksp === nothing && throw(
            ArgumentError(
                "the TopOpt solver has no cached PETSc state; run it once before configuring options.",
            ),
        )
        return ksp
    elseif obj isa PETScDMDAProblem ||
        obj isa PETScDMPlexProblem ||
        obj isa PETScDMDAThermoElasticProblem
        obj.active || throw(ArgumentError("$obj has been destroyed; rebuild it first."))
        return obj.dm
    end
    return obj
end

"""
    petsc_options_prefix!(obj, prefix)

Set the PETSc options prefix on a TopOpt solver with cached PETSc state, a
distributed problem, or any PETSc KSP/SNES/TS/PC/DM/Mat/Vec object.
"""
function petsc_options_prefix!(obj, prefix::AbstractString)
    target = _petsc_options_target(obj)
    try
        return PETSc.set_options_prefix!(target, String(prefix))
    catch err
        throw(
            ArgumentError(
                "petsc_options_prefix! expects a TopOpt solver with cached PETSc state, a distributed problem, or a PETSc object; got $(typeof(obj)).",
            ),
        )
    end
end

"""
    petsc_apply_options!(obj)

Call PETSc's `SetFromOptions` on the cached KSP of a TopOpt solver or a PETSc
KSP/SNES/TS/PC/Mat/Vec object. Distributed problem DMs are already set up, so
pass a solver or raw PETSc solver object instead of a problem.
"""
function petsc_apply_options!(obj)
    if obj isa PETScDMDAProblem ||
        obj isa PETScDMPlexProblem ||
        obj isa PETScDMDAThermoElasticProblem
        throw(
            ArgumentError(
                "petsc_apply_options! cannot call DMSetFromOptions on an already set-up distributed problem; apply options to a TopOpt solver or raw PETSc KSP/SNES/TS/PC/Mat/Vec instead.",
            ),
        )
    end
    target = _petsc_options_target(obj)
    try
        PETSc.set_from_options!(target)
        if target isa PETSc.LibPETSc.AbstractKSP
            pc = PETSc.pc(target)
            pc.ptr == C_NULL || PETSc.set_from_options!(pc)
        end
        return target
    catch err
        throw(
            ArgumentError(
                "petsc_apply_options! expects a TopOpt solver with cached PETSc state or a PETSc KSP/SNES/TS/PC/Mat/Vec object; got $(typeof(obj)).",
            ),
        )
    end
end

"""
    petsc_has_package(package; petsclib=nothing)

Return `true` when the configured PETSc library reports external package
`package` (for example `"mumps"`, `"hypre"`, `"hdf5"`, `"p4est"`).
"""
function petsc_has_package(package::AbstractString; petsclib=nothing)
    pc = _ensure_petsc_initialized!(petsclib === nothing ? _petsc_lib(Float64) : petsclib)
    value = PETSc.LibPETSc.PetscHasExternalPackage(pc, String(package))
    return Bool(value)
end

"""
    petsc_build_capabilities(; petsclib=nothing)

Return a named tuple of common PETSc build capabilities queried with
`PetscHasExternalPackage`, plus the active PETSc device type.
"""
function petsc_build_capabilities(; petsclib=nothing)
    pc = _ensure_petsc_initialized!(petsclib === nothing ? _petsc_lib(Float64) : petsclib)
    names = (
        :hdf5,
        :mumps,
        :superlu_dist,
        :hypre,
        :suitesparse,
        :p4est,
        :tetgen,
        :triangle,
        :scotch,
        :parmetis,
    )
    values = NamedTuple{names}(
        Tuple(petsc_has_package(String(name); petsclib=pc) for name in names)
    )
    return merge(values, (; device=petsc_device_type(Float64; petsclib=pc)))
end

"""
    petsc_random_samples(nlocal, total_cells; ncases=1, seed=0,
        low=0.0, high=1.0, gaussian=false, mean=0.0, std=1.0,
        comm=MPI.COMM_WORLD, petsclib=nothing)

Generate reproducible local vectors using PETSc `PetscRandom` and `VecSetRandom`.
Returns a `nlocal × ncases` matrix. Each case uses a fresh seeded random
context; identical seed/communicator/partition produce identical local samples.
"""
function petsc_random_samples(
    nlocal::Integer,
    total_cells::Integer;
    ncases::Integer=1,
    seed::Integer=0,
    low::Real=0.0,
    high::Real=1.0,
    gaussian::Bool=false,
    mean::Real=0.0,
    std::Real=1.0,
    comm=MPI.COMM_WORLD,
    petsclib=nothing,
)
    nlocal >= 0 || throw(ArgumentError("nlocal must be nonnegative, got $nlocal."))
    total_cells >= nlocal ||
        throw(DimensionMismatch("total_cells=$total_cells is smaller than nlocal=$nlocal."))
    ncases >= 1 || throw(ArgumentError("ncases must be positive, got $ncases."))
    seed >= 0 || throw(ArgumentError("seed must be nonnegative, got $seed."))
    if gaussian
        (isfinite(mean) && isfinite(std) && std >= 0) ||
            throw(ArgumentError("gaussian mean must be finite and std finite nonnegative."))
    else
        (isfinite(low) && isfinite(high) && low <= high) || throw(
            ArgumentError("random interval must satisfy low <= high with finite bounds."),
        )
    end
    pc = _ensure_petsc_initialized!(petsclib === nothing ? _petsc_lib(Float64) : petsclib)
    T = PETSc.scalartype(pc)
    out = Matrix{T}(undef, Int(nlocal), Int(ncases))
    for c in 1:Int(ncases)
        vec = PETSc.PetscVec(pc, comm, Int(total_cells); local_size=Int(nlocal))
        rnd = PETSc.LibPETSc.PetscRandomCreate(pc, comm)
        try
            PETSc.LibPETSc.PetscRandomSetSeed(
                pc, rnd, PETSc.inttype(pc)(Int64(seed) + Int64(c - 1))
            )
            PETSc.LibPETSc.PetscRandomSeed(pc, rnd)
            if gaussian
                PETSc.LibPETSc.VecSetRandomGaussian(
                    pc, vec, rnd, convert(real(T), mean), convert(real(T), std)
                )
            else
                PETSc.LibPETSc.PetscRandomSetInterval(
                    pc, rnd, convert(T, low), convert(T, high)
                )
                PETSc.LibPETSc.VecSetRandom(pc, vec, rnd)
            end
            PETSc.with_local_array!(vec; read=true, write=false) do arr
                return out[:, c] .= arr
            end
        finally
            PETSc.LibPETSc.PetscRandomDestroy(pc, rnd)
            PETSc.destroy!(vec)
        end
    end
    return out
end

"""
    petsc_random_field(prob; seed=0, low=0.0, high=1.0, gaussian=false,
        mean=0.0, std=1.0, petsclib=nothing)

Generate a reproducible local owned-cell random field with the layout of
`prob.density` for a DMDA or DMPlex problem.
"""
function petsc_random_field(
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem};
    seed::Integer=0,
    low::Real=0.0,
    high::Real=1.0,
    gaussian::Bool=false,
    mean::Real=0.0,
    std::Real=1.0,
    petsclib=nothing,
)
    prob.active || throw(ArgumentError("$prob has been destroyed; rebuild it first."))
    total_cells = prob isa PETScDMPlexProblem ? prob.total_cells : prod(prob.nels)
    return vec(
        petsc_random_samples(
            length(prob.density),
            total_cells;
            ncases=1,
            seed,
            low,
            high,
            gaussian,
            mean,
            std,
            comm=prob.comm,
            petsclib=petsclib === nothing ? prob.petsclib : petsclib,
        ),
    )
end

function _dmda_cell_key(cell::CartesianIndex{D}) where {D}
    return ntuple(d -> Int(cell[d]), Val(D))
end

function _dmda_node_key(node::NTuple{D,Int}) where {D}
    return node
end

function _dmda_cell_center(prob::PETScDMDAProblem{T,D}, cell) where {T,D}
    return ntuple(d -> (convert(T, cell[d]) - one(T) / T(2)) * prob.sizes[d], Val(D))
end

function _dmda_node_coord(prob::PETScDMDAProblem{T,D}, node::NTuple{D,Int}) where {T,D}
    return ntuple(d -> convert(T, node[d] - 1) * prob.sizes[d], Val(D))
end

function _petsc_gather_keys_values(keys_local, values_local, comm)
    n = length(keys_local)
    length(values_local) == n || throw(
        DimensionMismatch(
            "local keys and values have lengths $n and $(length(values_local))."
        ),
    )
    flat_keys = Int[]
    if n > 0
        D = length(first(keys_local))
        sizehint!(flat_keys, n * D)
        for key in keys_local, d in 1:D
            push!(flat_keys, Int(key[d]))
        end
        all_keys = _petsc_allgatherv_local(flat_keys, comm)
    else
        all_keys = Int[]
    end
    all_values = _petsc_allgatherv_local(values_local, comm)
    counts = vec(MPI.Allgather(Int[n], comm))
    total = sum(counts)
    D = n > 0 ? length(first(keys_local)) : 0
    out = Dict{Any,Any}()
    pos = 1
    vpos = 1
    for r in eachindex(counts), _ in 1:counts[r]
        key = ntuple(d -> all_keys[pos + d - 1], D)
        pos += D
        out[key] = all_values[vpos]
        vpos += 1
    end
    return out, D
end

function _petsc_nearest_value(keys, values, point, D)
    best = 1
    best_d2 = Inf
    for (i, key) in enumerate(keys)
        d2 = 0.0
        for d in 1:D
            diff = Float64(key[d]) - Float64(point[d])
            d2 += diff * diff
        end
        if d2 < best_d2
            best_d2 = d2
            best = i
        end
    end
    return values[best]
end

"""
    petsc_dmda_transfer_density(source, target, density=source.density; method=:auto)

Transfer a local owned-cell density vector between `PETScDMDAProblem` grids.
`method=:auto` copies matching global cell coordinates when the grids have the
same `nels`, and otherwise uses nearest physical cell centers. `method=:cell_id`
requires matching structured cell coordinates; `method=:nearest` always uses
nearest physical cell centers.
"""
function petsc_dmda_transfer_density(
    source::PETScDMDAProblem,
    target::PETScDMDAProblem,
    density=source.density;
    method::Symbol=:auto,
)
    source.active || throw(ArgumentError("source DMDA problem has been destroyed."))
    target.active || throw(ArgumentError("target DMDA problem has been destroyed."))
    length(source.nels) == length(target.nels) || throw(
        DimensionMismatch(
            "source and target DMDA dimensions differ: $(length(source.nels)) vs $(length(target.nels)).",
        ),
    )
    length(density) == length(source.density) || throw(
        DimensionMismatch(
            "density has length $(length(density)); expected $(length(source.density)) local source entries.",
        ),
    )
    method in (:auto, :cell_id, :nearest) || throw(
        ArgumentError(
            "transfer method must be :auto, :cell_id, or :nearest, got $(repr(method))."
        ),
    )
    T = eltype(density)
    D = length(source.nels)
    src_keys = [_dmda_cell_key(cell) for cell in source.owned_cells]
    all_values = _petsc_allgatherv_local(Vector{T}(density), source.comm)
    counts = vec(MPI.Allgather(Int[length(src_keys)], source.comm))
    all_keys_flat = Int[]
    if sum(counts) > 0
        sizehint!(all_keys_flat, sum(counts) * D)
        for key in src_keys, d in 1:D
            push!(all_keys_flat, key[d])
        end
        all_keys_flat = _petsc_allgatherv_local(all_keys_flat, source.comm)
    end
    all_keys = Any[]
    pos = 1
    for _ in 1:sum(counts)
        push!(all_keys, ntuple(d -> all_keys_flat[pos + d - 1], D))
        pos += D
    end
    source_map = Dict{Any,T}()
    for (key, val) in zip(all_keys, all_values)
        source_map[key] = val
    end
    use_ids = method === :cell_id || (method === :auto && source.nels == target.nels)
    if use_ids
        if length(source_map) != prod(source.nels)
            method === :cell_id && throw(
                DimensionMismatch(
                    "cell_id transfer requires every source cell to be present on the source communicator.",
                ),
            )
            use_ids = false
        else
            ok = all(
                haskey(source_map, _dmda_cell_key(cell)) for cell in target.owned_cells
            )
            if !ok
                method === :cell_id && throw(
                    ArgumentError(
                        "source and target DMDA cell coordinates do not match; use method=:nearest.",
                    ),
                )
                use_ids = false
            end
        end
    end
    if use_ids
        return T[source_map[_dmda_cell_key(cell)] for cell in target.owned_cells]
    end
    src_centers = [
        ntuple(d -> (convert(T, key[d]) - one(T) / T(2)) * source.sizes[d], Val(D)) for
        key in all_keys
    ]
    return T[
        _petsc_nearest_value(src_centers, all_values, _dmda_cell_center(target, cell), D)
        for cell in target.owned_cells
    ]
end

"""
    petsc_dmda_transfer_field(source, target, field; method=:auto)

Transfer a local owned-node nodal field between `PETScDMDAProblem` grids. The
field layout is the standard owned-node, component-major layout returned by
`petsc_dmda_forward` (`solution`). `method=:auto` copies matching global node
coordinates when the grids have the same node counts and otherwise uses the
nearest physical node; `method=:node_id` requires matching node coordinates.
"""
function petsc_dmda_transfer_field(
    source::PETScDMDAProblem, target::PETScDMDAProblem, field; method::Symbol=:auto
)
    source.active || throw(ArgumentError("source DMDA problem has been destroyed."))
    target.active || throw(ArgumentError("target DMDA problem has been destroyed."))
    length(source.nels) == length(target.nels) || throw(
        DimensionMismatch(
            "source and target DMDA dimensions differ: $(length(source.nels)) vs $(length(target.nels)).",
        ),
    )
    method in (:auto, :node_id, :nearest) || throw(
        ArgumentError(
            "field transfer method must be :auto, :node_id, or :nearest, got $(repr(method)).",
        ),
    )
    ndof_src = source.dofs_per_node
    ndof_tgt = target.dofs_per_node
    ndof_src == ndof_tgt || throw(
        DimensionMismatch(
            "source field has $ndof_src components per node; target expects $ndof_tgt."
        ),
    )
    src_nodes = _dmda_owned_nodes(source)
    expected = ndof_src * length(src_nodes)
    length(field) == expected || throw(
        DimensionMismatch(
            "field has length $(length(field)); expected $expected local nodal entries."
        ),
    )
    T = eltype(field)
    D = length(source.nels)
    local_keys = [ntuple(d -> node[d], Val(D)) for node in src_nodes]
    flat_vals = Vector{T}(undef, length(field))
    copyto!(flat_vals, field)
    flat_keys = Int[]
    sizehint!(flat_keys, length(local_keys) * D)
    for node in local_keys, d in 1:D
        push!(flat_keys, node[d])
    end
    all_keys_flat = _petsc_allgatherv_local(flat_keys, source.comm)
    all_vals = _petsc_allgatherv_local(flat_vals, source.comm)
    counts_nodes = vec(MPI.Allgather(Int[length(src_nodes)], source.comm))
    total_nodes = sum(counts_nodes)
    source_map = Dict{Any,Vector{T}}()
    kpos = 1
    vpos = 1
    for _ in 1:total_nodes
        key = ntuple(d -> all_keys_flat[kpos + d - 1], D)
        kpos += D
        vals = Vector{T}(undef, ndof_src)
        for comp in 1:ndof_src
            vals[comp] = all_vals[vpos]
            vpos += 1
        end
        source_map[key] = vals
    end
    tgt_nodes = _dmda_owned_nodes(target)
    use_ids = method === :node_id || method === :auto
    if use_ids
        if length(source_map) != source.nodes[1] * prod(source.nodes[2:end])
            method === :node_id && throw(
                DimensionMismatch(
                    "node_id transfer requires every source node to be present on the source communicator.",
                ),
            )
            use_ids = false
        else
            ok = all(haskey(source_map, node) for node in tgt_nodes)
            if !ok
                method === :node_id && throw(
                    ArgumentError(
                        "source and target DMDA node coordinates do not match; use method=:nearest.",
                    ),
                )
                use_ids = false
            end
        end
    end
    out = Vector{T}(undef, ndof_tgt * length(tgt_nodes))
    if use_ids
        pos = 0
        for node in tgt_nodes
            vals = source_map[node]
            for comp in 1:ndof_tgt
                pos += 1
                out[pos] = vals[comp]
            end
        end
        return out
    end
    # Use the gathered global field ordering for nearest lookup.
    gathered_nodes = Any[]
    kpos = 1
    for _ in 1:total_nodes
        push!(gathered_nodes, ntuple(d -> all_keys_flat[kpos + d - 1], D))
        kpos += D
    end
    gathered_coords = [_dmda_node_coord(source, node) for node in gathered_nodes]
    gathered_field = reshape(all_vals, ndof_src, total_nodes)
    pos = 0
    for node in tgt_nodes
        point = _dmda_node_coord(target, node)
        best = 1
        best_d2 = Inf
        for j in eachindex(gathered_coords)
            d2 = 0.0
            for d in 1:D
                diff = Float64(gathered_coords[j][d]) - Float64(point[d])
                d2 += diff * diff
            end
            if d2 < best_d2
                best_d2 = d2
                best = j
            end
        end
        for comp in 1:ndof_tgt
            pos += 1
            out[pos] = gathered_field[comp, best]
        end
    end
    return out
end

function petsc_dmda_transfer_fields(
    source::PETScDMDAProblem,
    target::PETScDMDAProblem;
    density=source.density,
    field=nothing,
    method::Symbol=:auto,
)
    out_density = petsc_dmda_transfer_density(source, target, density; method)
    out_field = if field === nothing
        nothing
    else
        petsc_dmda_transfer_field(source, target, field; method)
    end
    return (; density=out_density, field=out_field)
end
