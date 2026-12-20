"""
    petsc_tao_volume_constraints(prob; volume_fraction=0.5, constraints=())

Build the exact distributed volume and optional regional volume constraint
callbacks used by the TopOpt TAO drivers. Returns a named tuple that can be
splatted into [`petsc_tao_minimize`](@ref):

```julia
cb = petsc_tao_volume_constraints(prob; volume_fraction=0.5)
result = petsc_tao_minimize(fg, x0; comm=prob.comm, constraints=cb.constraints,
    constraint_jacobian=cb.constraint_jacobian,
    constraint_lower=cb.constraint_lower,
    constraint_upper=cb.constraint_upper)
```

Constraint rows are owned on rank 0; the Jacobian has local rows on rank 0 and
global design columns, matching `petsc_tao_minimize`'s distributed convention.
"""
function petsc_tao_volume_constraints(
    prob::Union{PETScDMDAProblem,PETScDMPlexProblem};
    volume_fraction::Real=0.5,
    constraints=(),
)
    prob.active || throw(ArgumentError("$prob has been destroyed; rebuild it first."))
    T = eltype(prob.density)
    vf = convert(T, volume_fraction)
    isfinite(vf) && zero(T) < vf <= one(T) || throw(
        ArgumentError(
            "volume_fraction must be finite and in (0, 1], got $volume_fraction."
        ),
    )
    total_cells = prob isa PETScDMPlexProblem ? prob.total_cells : prod(prob.nels)
    mask_fn = prob isa PETScDMPlexProblem ? _dmplex_region_mask : _dmda_region_mask
    regions, _ = _petsc_region_constraints(prob, constraints, mask_fn)
    _, J0, region_targets = _petsc_topopt_tao_constraint_data(
        prob, constraints, mask_fn, total_cells
    )
    ncon = 1 + length(regions)
    rank = MPI.Comm_rank(prob.comm)
    global_n = Int(MPI.Allreduce(length(prob.density), +, prob.comm))
    function constraint_cb(x)
        return _petsc_topopt_tao_constraints(prob, x, vf, region_targets, regions)
    end
    function jacobian_cb(x)
        return rank == 0 ? J0 : spzeros(T, 0, global_n)
    end
    return (;
        constraints=constraint_cb,
        constraint_jacobian=jacobian_cb,
        constraint_lower=zero(T),
        constraint_upper=zero(T),
        nconstraints=ncon,
    )
end

function _petsc_logistic(x::T) where {T}
    return one(T) / (one(T) + exp(-x))
end

function _mm_tounit_and_jacobian(design::AbstractVector{T}, nmats::Int) where {T}
    m = nmats - 1
    nlocal = length(design) ÷ m
    frac = Matrix{T}(undef, nlocal, nmats)
    jac = Vector{Matrix{T}}(undef, nlocal)
    for cell in 1:nlocal
        y = view(design, ((cell - 1) * m + 1):(cell * m))
        z = Vector{T}(undef, m)
        sticks = Vector{T}(undef, m)
        stick = one(T)
        for j in 1:m
            sticks[j] = stick
            z[j] = _petsc_logistic(y[j] - log(convert(T, nmats - j)))
            frac[cell, j] = stick * z[j]
            stick *= one(T) - z[j]
        end
        frac[cell, nmats] = stick
        D = zeros(T, nmats, m)
        for j in 1:m
            for k in 1:(j - 1)
                D[j, k] = -z[k] * frac[cell, j]
            end
            D[j, j] = sticks[j] * z[j] * (one(T) - z[j])
        end
        for k in 1:m
            D[nmats, k] = -z[k] * frac[cell, nmats]
        end
        jac[cell] = D
    end
    return frac, jac
end

"""
    petsc_tao_dmda_multimaterial_optimize!(prob; Es, densities=nothing,
        volume_fraction=0.5, constraints=(), max_iter=50, penalty=3.0,
        xmin=1e-3, design=nothing, lower=-10.0, upper=10.0,
        ksp_opts=..., load_weights=nothing, tao_type="almm",
        gatol=1e-8, grtol=1e-8, gttol=1e-8, catol=1e-8, crtol=1e-8,
        max_funcs=10000, monitor=nothing, set_from_options=true)

Distributed multi-material compliance optimization on a structural
`PETScDMDAProblem`. `Es` contains the Young's moduli of all `nmats` material
phases (the first is normally void), and `densities` contains the physical
density associated with each phase (default `[0, ..., 1]`). Each local owned
cell has `nmats - 1` stick-breaking logistic design variables, matching
TopOpt's `MultiMaterialVariablesFun`/`tounit` parametrization. The per-cell
stiffness factor is `sum(frac_j^penalty * Es[j]) / prob.E`.

The exact global mass constraint and optional disjoint regional mass
constraints are enforced by PETSc TAO through distributed local-row/global-
column Jacobians. The returned named tuple includes `material_fractions`,
`physical_density`, `stiffness_factors`, `material_moduli`, `compliance`,
`volume_fraction`, `region_volume_fractions`, `design`, and standard TAO
diagnostics. The final physical density is written into `prob.density`.
"""
function petsc_tao_dmda_multimaterial_optimize!(
    prob::PETScDMDAProblem{T,D,P};
    Es,
    densities=nothing,
    volume_fraction::Real=0.5,
    constraints=(),
    max_iter::Integer=50,
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    design=nothing,
    lower=-10.0,
    upper=10.0,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    load_weights=nothing,
    tao_type="almm",
    gatol::Real=1.0e-8,
    grtol::Real=1.0e-8,
    gttol::Real=1.0e-8,
    catol::Real=1.0e-8,
    crtol::Real=1.0e-8,
    max_funcs::Integer=10000,
    monitor=nothing,
    set_from_options::Bool=true,
) where {T,D,P}
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; rebuild it before optimizing."))
    P === LinearElasticity || throw(
        ArgumentError(
            "petsc_tao_dmda_multimaterial_optimize! requires a structural PETScDMDAProblem.",
        ),
    )
    prob.E > zero(T) ||
        throw(ArgumentError("problem Young's modulus must be positive, got $(prob.E)."))
    Es_v = [convert(T, value) for value in Es]
    nmats = length(Es_v)
    nmats >= 2 ||
        throw(ArgumentError("Es must contain at least two materials, got $nmats."))
    all(x -> isfinite(x) && x > zero(T), Es_v) ||
        throw(ArgumentError("Es must contain finite positive Young's moduli, got $Es."))
    dens_v = if densities === nothing
        T[convert(T, j - 1) / T(nmats - 1) for j in 1:nmats]
    else
        length(densities) == nmats || throw(
            DimensionMismatch(
                "densities has length $(length(densities)); expected $nmats."
            ),
        )
        T[convert(T, value) for value in densities]
    end
    all(isfinite, dens_v) || throw(ArgumentError("densities must contain finite values."))
    p = convert(T, penalty)
    (isfinite(p) && p >= one(T)) || throw(
        ArgumentError(
            "multi-material penalty must be finite and at least 1, got $penalty."
        ),
    )
    xm = convert(T, xmin)
    isfinite(xm) && zero(T) <= xm < one(T) ||
        throw(ArgumentError("xmin must be finite and in [0, 1), got $xmin."))
    vf = convert(T, volume_fraction)
    isfinite(vf) && vf > zero(T) || throw(
        ArgumentError("volume_fraction must be finite and positive, got $volume_fraction."),
    )
    nlocal_cells = length(prob.density)
    m = nmats - 1
    nlocal_var = nlocal_cells * m
    counts = vec(MPI.Allgather(Int[nlocal_var], prob.comm))
    global_nvar = sum(counts)
    global_ncells = Int(MPI.Allreduce(nlocal_cells, +, prob.comm))
    total_cells = prod(prob.nels)
    global_ncells == total_cells || throw(
        DimensionMismatch("owned cells cover $global_ncells cells; expected $total_cells."),
    )
    design_local = if design === nothing
        zeros(T, nlocal_var)
    else
        length(design) == nlocal_var || throw(
            DimensionMismatch(
                "design has length $(length(design)); expected $nlocal_var local design entries.",
            ),
        )
        all(isfinite, design) ||
            throw(ArgumentError("design must contain finite values."))
        Vector{T}(design)
    end
    regions, _ = _petsc_region_constraints(prob, constraints, _dmda_region_mask)
    ncon = 1 + length(regions)
    rank = MPI.Comm_rank(prob.comm)
    history = T[]
    function evaluate_design(y)
        frac, Ds = _mm_tounit_and_jacobian(y, nmats)
        E_moduli = Vector{T}(undef, nlocal_cells)
        scale = Vector{T}(undef, nlocal_cells)
        for cell in 1:nlocal_cells
            eeff = zero(T)
            for j in 1:nmats
                eeff += frac[cell, j]^p * Es_v[j]
            end
            E_moduli[cell] = eeff
            scale[cell] = eeff / prob.E
        end
        return frac, Ds, E_moduli, scale
    end
    function fg(y, g)
        frac, Ds, E_moduli, scale = evaluate_design(y)
        r = _dmda_forward(
            prob;
            density=prob.density,
            penalty,
            xmin,
            ksp_opts,
            load_weights,
            stiffness_factors=scale,
        )
        fill!(g, zero(T))
        for cell in 1:nlocal_cells
            dC_ds = r.gradient[cell] / prob.E
            for k in 1:m
                dE_dyk = zero(T)
                for j in 1:nmats
                    dE_dfrac = p * frac[cell, j]^(p - one(T)) * Es_v[j]
                    dE_dyk += dE_dfrac * Ds[cell][j, k]
                end
                g[(cell - 1) * m + k] = dC_ds * dE_dyk
            end
        end
        return r.compliance
    end
    function constraint_values(y)
        frac, _, _, _ = evaluate_design(y)
        phys = Vector{T}(undef, nlocal_cells)
        for cell in 1:nlocal_cells
            phys[cell] = sum(frac[cell, j] * dens_v[j] for j in 1:nmats)
        end
        values = T[]
        gmass = MPI.Allreduce(sum(phys), +, prob.comm) / T(total_cells)
        rank == 0 && push!(values, gmass - vf)
        for region in regions
            local_sum = zero(T)
            for cell in 1:nlocal_cells
                region.mask[cell] && (local_sum += phys[cell])
            end
            gsum = MPI.Allreduce(local_sum, +, prob.comm) / T(region.cell_count)
            rank == 0 && push!(values, gsum - region.fraction)
        end
        return values
    end
    function constraint_jacobian(y)
        frac, Ds, _, _ = evaluate_design(y)
        Jlocal = zeros(T, ncon, nlocal_var)
        for cell in 1:nlocal_cells
            for k in 1:m
                dphys = zero(T)
                for j in 1:nmats
                    dphys += dens_v[j] * Ds[cell][j, k]
                end
                col = (cell - 1) * m + k
                Jlocal[1, col] += dphys / T(total_cells)
                for (r, region) in enumerate(regions)
                    region.mask[cell] &&
                        (Jlocal[r + 1, col] += dphys / T(region.cell_count))
                end
            end
        end
        allvals = _petsc_allgatherv_local(vec(Jlocal), prob.comm)
        if rank != 0
            return spzeros(T, 0, global_nvar)
        end
        rows = Int[]
        cols = Int[]
        vals = T[]
        pos = 1
        for t in 1:global_nvar, i in 1:ncon
            value = allvals[pos]
            pos += 1
            if !iszero(value)
                push!(rows, i)
                push!(cols, t)
                push!(vals, value)
            end
        end
        return sparse(rows, cols, vals, ncon, global_nvar)
    end
    gcb = constraint_values
    jcb = constraint_jacobian
    result = petsc_tao_minimize(
        fg,
        design_local;
        lower,
        upper,
        tao_type,
        gatol,
        grtol,
        gttol,
        catol,
        crtol,
        max_iter,
        max_funcs,
        comm=prob.comm,
        constraints=gcb,
        constraint_jacobian=jcb,
        constraint_lower=zero(T),
        constraint_upper=zero(T),
        monitor=(y, obj, evals) -> push!(history, T(obj)),
        set_from_options,
    )
    frac, _, E_moduli, scale = evaluate_design(result.x)
    phys = Vector{T}(undef, nlocal_cells)
    for cell in 1:nlocal_cells
        phys[cell] = sum(frac[cell, j] * dens_v[j] for j in 1:nmats)
    end
    volume = MPI.Allreduce(sum(phys), +, prob.comm) / T(total_cells)
    region_volumes = T[]
    for region in regions
        local_sum = zero(T)
        for cell in 1:nlocal_cells
            region.mask[cell] && (local_sum += phys[cell])
        end
        push!(region_volumes, MPI.Allreduce(local_sum, +, prob.comm) / T(region.cell_count))
    end
    copyto!(prob.density, phys)
    return (;
        compliance=result.minimum,
        volume_fraction=volume,
        region_volume_fractions=region_volumes,
        material_fractions=frac,
        physical_density=copy(phys),
        stiffness_factors=scale,
        material_moduli=E_moduli,
        design=copy(result.x),
        iterations=result.iterations,
        converged_reason=result.reason,
        constraint_norm=result.constraint_norm,
        gradient_norm=result.gradient_norm,
        function_evaluations=result.function_evaluations,
        history,
        density=copy(prob.density),
    )
end
