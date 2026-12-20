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

_mm_is_structural(::PETScDMDAProblem{T,D,P}) where {T,D,P} = P === LinearElasticity
_mm_is_structural(prob::PETScDMPlexProblem) = prob.penalize_load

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

function _mm_apply_filter(filter, mat::AbstractMatrix{T}) where {T}
    filter === nothing && return Matrix{T}(mat)
    n, m = size(mat)
    out = Matrix{T}(undef, n, m)
    col = Vector{T}(undef, n)
    res = Vector{T}(undef, n)
    for j in 1:m
        @views col .= mat[:, j]
        apply!(res, filter, col)
        @views out[:, j] .= res
    end
    return out
end

function _mm_project_fractions(frac::AbstractMatrix{T}, beta::T, eta::T) where {T}
    nlocal, nmats = size(frac)
    beta <= zero(T) && return Matrix{T}(frac), nothing
    denom = tanh(beta * eta) + tanh(beta * (one(T) - eta))
    denom > zero(T) || throw(ArgumentError("invalid projection parameters."))
    out = Matrix{T}(undef, nlocal, nmats)
    jac = Vector{Matrix{T}}(undef, nlocal)
    for cell in 1:nlocal, j in 1:nmats
        arg = beta * (frac[cell, j] - eta)
        hj = (tanh(beta * eta) + tanh(arg)) / denom
        hpj = beta * (one(T) - tanh(arg)^2) / denom
        # Store h temporarily in out, then normalize below.
        out[cell, j] = hj
    end
    for cell in 1:nlocal
        S = sum(view(out, cell, :))
        S > zero(T) || throw(ArgumentError("projected material fractions sum to zero."))
        h = copy(view(out, cell, :))
        hp = Vector{T}(undef, nmats)
        for j in 1:nmats
            arg = beta * (frac[cell, j] - eta)
            hp[j] = beta * (one(T) - tanh(arg)^2) / denom
            out[cell, j] = h[j] / S
        end
        Jc = zeros(T, nmats, nmats)
        for j in 1:nmats, l in 1:nmats
            Jc[j, l] = hp[l] * ((j == l ? S : zero(T)) - h[j]) / (S * S)
        end
        jac[cell] = Jc
    end
    return out, jac
end

"""
    petsc_tao_dmda_multimaterial_optimize!(prob; Es, densities=nothing,
        volume_fraction=0.5, constraints=(), max_iter=50, penalty=3.0,
        xmin=1e-3, design=nothing, lower=-10.0, upper=10.0,
        ksp_opts=..., filter_rmin=nothing, filter_ksp_opts=...,
        projection_beta=0.0, projection_eta=0.5, load_weights=nothing,
        tao_type="almm", gatol=1e-8, grtol=1e-8, gttol=1e-8,
        catol=1e-8, crtol=1e-8, max_funcs=10000, monitor=nothing,
        set_from_options=true)

Distributed multi-material compliance optimization on a structural
`PETScDMDAProblem`. `Es` contains the Young's moduli of all `nmats` material
phases (the first is normally void), and `densities` contains the physical
density associated with each phase (default `[0, ..., 1]`). Each local owned
cell has `nmats - 1` stick-breaking logistic design variables, matching
TopOpt's `MultiMaterialVariablesFun`/`tounit` parametrization. The per-cell
stiffness factor is `sum(frac_j^penalty * Es[j]) / prob.E`.

`filter_rmin` enables the distributed DMDA Helmholtz filter on material
fractions, and `projection_beta > 0` applies normalized smooth Heaviside
projection with threshold `projection_eta`. The exact global mass constraint and
optional disjoint regional mass constraints are enforced by PETSc TAO through
distributed local-row/global-column Jacobians. The returned named tuple includes
`material_fractions`, `filtered_material_fractions`, `physical_density`,
`stiffness_factors`, `material_moduli`, `compliance`, `volume_fraction`,
`region_volume_fractions`, `design`, and standard TAO diagnostics. The final
physical density is written into `prob.density`.
"""
function _petsc_tao_multimaterial_optimize!(
    prob;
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
    filter_rmin=nothing,
    filter_ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-10),
    projection_beta::Real=0.0,
    projection_eta::Real=0.5,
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
)
    T = eltype(prob.density)
    prob.active ||
        throw(ArgumentError("$prob has been destroyed; rebuild it before optimizing."))
    structural = if prob isa Union{PETScDMDAProblem,PETScDMPlexProblem}
        _mm_is_structural(prob)
    else
        throw(
            ArgumentError(
                "multi-material optimization requires a PETScDMDAProblem or PETScDMPlexProblem, got $(typeof(prob)).",
            ),
        )
    end
    structural || throw(
        ArgumentError(
            "petsc_tao_dmda_multimaterial_optimize!/petsc_tao_dmplex_multimaterial_optimize! requires a structural problem.",
        ),
    )
    E0 = if prob isa PETScDMDAProblem
        prob.E
    else
        convert(T, TopOpt.TopOptProblems.getE(prob.problem))
    end
    E0 > zero(T) ||
        throw(ArgumentError("problem Young's modulus must be positive, got $(E0)."))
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
    beta = convert(T, projection_beta)
    eta = convert(T, projection_eta)
    (isfinite(beta) && beta >= zero(T)) ||
        throw(ArgumentError("projection_beta must be finite and nonnegative."))
    (isfinite(eta) && zero(T) < eta < one(T)) ||
        throw(ArgumentError("projection_eta must be finite and in (0, 1)."))
    filter = if filter_rmin === nothing
        nothing
    else
        rmin = convert(T, filter_rmin)
        (isfinite(rmin) && rmin > zero(T)) ||
            throw(ArgumentError("filter_rmin must be finite and positive."))
        if prob isa PETScDMPlexProblem
            PETScDMPlexFilter(prob; rmin=rmin, ksp_opts=filter_ksp_opts)
        else
            PETScDMDAFilter(prob; rmin=rmin, ksp_opts=filter_ksp_opts)
        end
    end
    try
        nlocal_cells = length(prob.density)
        m = nmats - 1
        nlocal_var = nlocal_cells * m
        counts = vec(MPI.Allgather(Int[nlocal_var], prob.comm))
        global_nvar = sum(counts)
        global_ncells = Int(MPI.Allreduce(nlocal_cells, +, prob.comm))
        total_cells = prob isa PETScDMPlexProblem ? prob.total_cells : prod(prob.nels)
        global_ncells == total_cells || throw(
            DimensionMismatch(
                "owned cells cover $global_ncells cells; expected $total_cells."
            ),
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
        mask_fn = prob isa PETScDMPlexProblem ? _dmplex_region_mask : _dmda_region_mask
        regions, _ = _petsc_region_constraints(prob, constraints, mask_fn)
        ncon = 1 + length(regions)
        rank = MPI.Comm_rank(prob.comm)
        history = T[]
        function evaluate_design(y)
            frac_raw, Ds = _mm_tounit_and_jacobian(y, nmats)
            frac_filtered = _mm_apply_filter(filter, frac_raw)
            frac, Jproj = _mm_project_fractions(frac_filtered, beta, eta)
            E_moduli = Vector{T}(undef, nlocal_cells)
            scale = Vector{T}(undef, nlocal_cells)
            for cell in 1:nlocal_cells
                eeff = zero(T)
                for j in 1:nmats
                    eeff += frac[cell, j]^p * Es_v[j]
                end
                E_moduli[cell] = eeff
                scale[cell] = eeff / E0
            end
            return (; frac, frac_filtered, Ds, Jproj, E_moduli, scale)
        end
        function physical_density(frac)
            phys = Vector{T}(undef, nlocal_cells)
            for cell in 1:nlocal_cells
                phys[cell] = sum(frac[cell, j] * dens_v[j] for j in 1:nmats)
            end
            return phys
        end
        function fg(y, g)
            ed = evaluate_design(y)
            r = if prob isa PETScDMPlexProblem
                _dmplex_forward(
                    prob;
                    density=prob.density,
                    penalty,
                    xmin,
                    ksp_opts,
                    load_weights,
                    stiffness_factors=ed.scale,
                )
            else
                _dmda_forward(
                    prob;
                    density=prob.density,
                    penalty,
                    xmin,
                    ksp_opts,
                    load_weights,
                    stiffness_factors=ed.scale,
                )
            end
            gphys = zeros(T, nlocal_cells, nmats)
            for cell in 1:nlocal_cells
                dC_ds = r.gradient[cell] / E0
                for j in 1:nmats
                    gphys[cell, j] = dC_ds * p * ed.frac[cell, j]^(p - one(T)) * Es_v[j]
                end
            end
            g_filt = gphys
            if ed.Jproj !== nothing
                g_filt = zeros(T, nlocal_cells, nmats)
                for cell in 1:nlocal_cells
                    Jc = ed.Jproj[cell]
                    for j in 1:nmats
                        for l in 1:nmats
                            g_filt[cell, j] += gphys[cell, l] * Jc[l, j]
                        end
                    end
                end
            end
            g_raw = _mm_apply_filter(filter, g_filt)
            fill!(g, zero(T))
            for cell in 1:nlocal_cells
                for k in 1:m
                    dC_dyk = zero(T)
                    for j in 1:nmats
                        dC_dyk += g_raw[cell, j] * ed.Ds[cell][j, k]
                    end
                    g[(cell - 1) * m + k] = dC_dyk
                end
            end
            return r.compliance
        end
        function constraint_values(y)
            ed = evaluate_design(y)
            phys = physical_density(ed.frac)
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
        function dphys_dfilt(ed)
            dmat = Matrix{T}(undef, nlocal_cells, nmats)
            if ed.Jproj === nothing
                for cell in 1:nlocal_cells, j in 1:nmats
                    dmat[cell, j] = dens_v[j]
                end
            else
                for cell in 1:nlocal_cells, j in 1:nmats
                    s = zero(T)
                    for l in 1:nmats
                        s += dens_v[l] * ed.Jproj[cell][l, j]
                    end
                    dmat[cell, j] = s
                end
            end
            return dmat
        end
        function constraint_jacobian(y)
            ed = evaluate_design(y)
            Jlocal = zeros(T, ncon, nlocal_var)
            dmat = dphys_dfilt(ed)
            # Global mass row.
            coef = dmat ./ T(total_cells)
            coef = _mm_apply_filter(filter, coef)
            for cell in 1:nlocal_cells, k in 1:m
                dval = zero(T)
                for j in 1:nmats
                    dval += coef[cell, j] * ed.Ds[cell][j, k]
                end
                Jlocal[1, (cell - 1) * m + k] = dval
            end
            # Regional mass rows.
            for (r, region) in enumerate(regions)
                coefr = zeros(T, nlocal_cells, nmats)
                for cell in 1:nlocal_cells
                    region.mask[cell] || continue
                    for j in 1:nmats
                        coefr[cell, j] = dmat[cell, j] / T(region.cell_count)
                    end
                end
                coefr = _mm_apply_filter(filter, coefr)
                for cell in 1:nlocal_cells, k in 1:m
                    dval = zero(T)
                    for j in 1:nmats
                        dval += coefr[cell, j] * ed.Ds[cell][j, k]
                    end
                    Jlocal[r + 1, (cell - 1) * m + k] = dval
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
        ed = evaluate_design(result.x)
        phys = physical_density(ed.frac)
        volume = MPI.Allreduce(sum(phys), +, prob.comm) / T(total_cells)
        region_volumes = T[]
        for region in regions
            local_sum = zero(T)
            for cell in 1:nlocal_cells
                region.mask[cell] && (local_sum += phys[cell])
            end
            push!(
                region_volumes,
                MPI.Allreduce(local_sum, +, prob.comm) / T(region.cell_count),
            )
        end
        copyto!(prob.density, phys)
        return (;
            compliance=result.minimum,
            volume_fraction=volume,
            region_volume_fractions=region_volumes,
            material_fractions=ed.frac,
            filtered_material_fractions=ed.frac_filtered,
            physical_density=copy(phys),
            stiffness_factors=ed.scale,
            material_moduli=ed.E_moduli,
            design=copy(result.x),
            iterations=result.iterations,
            converged_reason=result.reason,
            constraint_norm=result.constraint_norm,
            gradient_norm=result.gradient_norm,
            function_evaluations=result.function_evaluations,
            history,
            density=copy(prob.density),
            filter_rmin,
            projection_beta=Float64(beta),
            projection_eta=Float64(eta),
        )
    finally
        filter === nothing || PETSc.destroy!(filter)
    end
end

"""
    petsc_tao_dmda_multimaterial_optimize!(prob; Es, densities=nothing,
        volume_fraction=0.5, constraints=(), max_iter=50, penalty=3.0,
        xmin=1e-3, design=nothing, lower=-10.0, upper=10.0, ksp_opts=...,
        filter_rmin=nothing, filter_ksp_opts=..., projection_beta=0.0,
        projection_eta=0.5, load_weights=nothing, tao_type="almm", gatol=1e-8,
        grtol=1e-8, gttol=1e-8, catol=1e-8, crtol=1e-8, max_funcs=10000,
        monitor=nothing, set_from_options=true)

Distributed multi-material compliance optimization on a structural
`PETScDMDAProblem`. See [`petsc_tao_dmplex_multimaterial_optimize!`](@ref) for
the DMPlex variant; both use the same stick-breaking logistic variables,
distributed filters, optional normalized projection, and exact mass constraints.
"""
function petsc_tao_dmda_multimaterial_optimize!(prob::PETScDMDAProblem; kwargs...)
    return _petsc_tao_multimaterial_optimize!(prob; kwargs...)
end

"""
    petsc_tao_dmplex_multimaterial_optimize!(prob; Es, densities=nothing,
        volume_fraction=0.5, constraints=(), max_iter=50, penalty=3.0,
        xmin=1e-3, design=nothing, lower=-10.0, upper=10.0, ksp_opts=...,
        filter_rmin=nothing, filter_ksp_opts=..., projection_beta=0.0,
        projection_eta=0.5, load_weights=nothing, tao_type="almm", gatol=1e-8,
        grtol=1e-8, gttol=1e-8, catol=1e-8, crtol=1e-8, max_funcs=10000,
        monitor=nothing, set_from_options=true)

Distributed multi-material compliance optimization on a structural
`PETScDMPlexProblem`. Each local owned cell has `nmats - 1` stick-breaking
logistic design variables. `Es` contains positive phase moduli, and
`densities` gives the physical density associated with each phase. The
per-cell stiffness factor is `sum(frac_j^penalty * Es[j]) / E`. Optional
`filter_rmin` applies the distributed DMPlex Helmholtz cell-graph filter,
`projection_beta > 0` applies normalized smooth Heaviside projection, and exact
global/regional mass constraints are enforced through distributed local-row
Jacobians in PETSc TAO. The final physical density is written into
`prob.density`.
"""
function petsc_tao_dmplex_multimaterial_optimize!(prob::PETScDMPlexProblem; kwargs...)
    return _petsc_tao_multimaterial_optimize!(prob; kwargs...)
end
