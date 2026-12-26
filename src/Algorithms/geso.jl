mutable struct GESOResult{T,Tt<:AbstractVector{T}}
    topology::Tt
    objval::T
    change::T
    converged::Bool
    fevals::Int
end

"""
The GESO algorithm, see [LiuYiLiShen2008](@cite).
"""
struct GESO{
    T<:Real,
    K,
    Tc<:ComplianceFun{T},
    Tv<:VolumeFun{T},
    TF<:AbstractCheqFilter,
    Tvars<:AbstractVector{T},
    Tvols<:AbstractVector{T},
    Tord<:AbstractVector{Int},
    Tpen<:AbstractPenalty{T},
    Trep,
} <: TopOptAlgorithm
    comp::Tc
    vol::Tv
    vol_limit::T
    filter::TF
    vars::Tvars
    topology::Tvars
    Pcmin::T
    Pcmax::T
    Pmmin::T
    Pmmax::T
    Pen::T
    string_length::Int
    var_volumes::Tvols
    cum_var_volumes::Tvars
    order::Tord
    genotypes::BitMatrix
    children::BitMatrix
    var_black::BitVector
    maxiter::Int
    penalty::Tpen
    obj_trace::MVector{K,T}
    tol::T
    sens_tol::T
    result::GESOResult{T,Vector{T}}
    representation::Trep
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::GESO)
    return println(io, "TopOpt GESO algorithm")
end

function GESO(
    comp::ComplianceFun,
    vol::VolumeFun,
    vol_limit,
    filter;
    maxiter=1000,
    tol=0.001,
    p=3.0,
    Pcmin=0.6,
    Pcmax=1.0,
    Pmmin=0.5,
    Pmmax=1.0,
    Pen=3.0,
    sens_tol=tol / 100,
    string_length=4,
    k=10,
    representation=nothing,
)
    _check_binary_sens_filter(filter, "GESO")
    comp.solver === vol.solver || throw(
        ArgumentError(
            "GESO: comp and vol must be constructed from the same solver, got $(typeof(comp.solver)) and $(typeof(vol.solver)).",
        ),
    )
    penalty = comp.solver.penalty
    setpenalty!(penalty, p)
    solver = comp.solver
    T = eltype(solver.vars)
    nel = Ferrite.getncells(solver.problem.ch.dh.grid)
    # The target volume fraction must be strictly inside (0, 1): `vol_limit >=
    # 1` leaves the cumulative-volume classification step with no crossing
    # (`findfirst` returns `nothing`), and `vol_limit -> 0` produces empty
    # sensitivity classes that the crossover step cannot sample from.
    0 < vol_limit < 1 || throw(
        ArgumentError(
            "GESO: vol_limit must be strictly between 0 and 1 (exclusive), got $vol_limit",
        ),
    )
    # GESO now works with full design variables
    nvars = nel
    rep =
        representation === nothing ? DensityRepresentation(solver.problem) : representation
    design_dimension(rep) == nel || throw(
        ArgumentError(
            "GESO operates on element-density design variables; representation has dimension $(design_dimension(rep)); expected $nel.",
        ),
    )
    vars = zeros(T, nvars)

    topology = zeros(T, nel)
    result = GESOResult(topology, T(NaN), T(NaN), false, 0)
    obj_trace = zeros(MVector{k,T})
    var_volumes = vol.cellvolumes
    cum_var_volumes = zeros(T, nvars)
    order = zeros(Int, nvars)
    genotypes = trues(string_length, nvars)
    children = trues(string_length, nvars)
    var_black = trues(nvars)

    return GESO{
        T,
        k,
        typeof(comp),
        typeof(vol),
        typeof(filter),
        typeof(vars),
        typeof(var_volumes),
        typeof(order),
        typeof(penalty),
        typeof(rep),
    }(
        comp,
        vol,
        T(vol_limit),
        filter,
        vars,
        topology,
        T(Pcmin),
        T(Pcmax),
        T(Pmmin),
        T(Pmmax),
        T(Pen),
        string_length,
        var_volumes,
        cum_var_volumes,
        order,
        genotypes,
        children,
        var_black,
        maxiter,
        penalty,
        obj_trace,
        T(tol),
        T(sens_tol),
        result,
        rep,
    )
end

function Utilities.setpenalty!(b::GESO, p::Number)
    b.penalty.p = p
    return b
end

function get_progress(current_volume, total_volume, design_volume)
    return clamp(
        min(
            (total_volume - current_volume) / (total_volume - design_volume),
            current_volume / design_volume,
        ),
        0,
        1,
    )
end

function get_probs(b::GESO, Prg)
    return (
        b.Pcmin + (b.Pcmax - b.Pcmin) * Prg^b.Pen, b.Pmmin + (b.Pmmax - b.Pmmin) * Prg^b.Pen
    )
end

function crossover!(children, genotypes, i, j)
    for k in axes(genotypes, 1)
        r = rand()
        if r < 0.5
            children[k, i] = genotypes[k, i]
        else
            children[k, i] = genotypes[k, j]
        end
    end
    return nothing
end

# Crossover over one sensitivity class where all entries in `self_free`,
# `other1_free`, and `other2_free` are already free (non-fixed) indices.
function _crossover_class_free!(
    children, genotypes, self_free, other1_free, other2_free, Pc; single_threshold
)
    len_self = length(self_free)
    len_other1 = length(other1_free)
    len_other2 = length(other2_free)
    for i in self_free
        r = rand()
        j = i
        if len_self > 1
            if r < Pc
                while i == j
                    j = self_free[rand(1:len_self)]
                end
            elseif r < 0.5 + 0.5 * Pc
                len_other1 > 0 && (j = other1_free[rand(1:len_other1)])
            else
                len_other2 > 0 && (j = other2_free[rand(1:len_other2)])
            end
        else
            if r < single_threshold
                len_other1 > 0 && (j = other1_free[rand(1:len_other1)])
            else
                len_other2 > 0 && (j = other2_free[rand(1:len_other2)])
            end
        end
        crossover!(children, genotypes, i, j)
    end
    return nothing
end

# Crossover over one sensitivity class: for each element in `self_class`, pick
# a partner from `self_class` (with probability `Pc`), `other1`, or `other2`
# and mix their genotypes. Black/white elements are skipped. When
# `self_class` has a single element the self-pick is impossible, so the choice
# between `other1` and `other2` uses `single_threshold` instead. Empty partner
# classes (possible for extreme volume fractions) fall back to a self-pick,
# which is a no-op crossover.
function crossover_class!(
    children, genotypes, self_class, other1, other2, Pc, black, white; single_threshold
)
    isfixed(i) = (!isempty(black) && black[i]) || (!isempty(white) && white[i])
    self_free = [i for i in self_class if !isfixed(i)]
    other1_free = [i for i in other1 if !isfixed(i)]
    other2_free = [i for i in other2 if !isfixed(i)]
    return _crossover_class_free!(
        children, genotypes, self_free, other1_free, other2_free, Pc; single_threshold
    )
end

function _mutate_class_free!(genotypes, var_black, self_class, Pm; flip_from_zero::Bool)
    topology_changed = false
    for i in self_class
        col = view(genotypes, :, i)
        for j in axes(genotypes, 1)
            r = rand()
            if r < Pm && (flip_from_zero ? !genotypes[j, i] : genotypes[j, i])
                genotypes[j, i] = !genotypes[j, i]
            end
        end
        if any(col) != var_black[i]
            var_black[i] = !var_black[i]
            topology_changed = true
        end
    end
    return topology_changed
end

# Mutation over one sensitivity class: each genotype bit flips with probability
# `Pm`. `flip_from_zero` selects whether zeros flip to ones (high-sensitivity
# elements gain material) or ones flip to zeros (mid/low-sensitivity elements
# lose material). Returns whether any element's black/white state changed.
function mutate_class!(
    genotypes, var_black, self_class, Pm, black, white; flip_from_zero::Bool
)
    topology_changed = false
    for i in self_class
        if !isempty(black) && black[i]
            continue
        end
        if !isempty(white) && white[i]
            continue
        end
        for j in axes(genotypes, 1)
            r = rand()
            if r < Pm && (flip_from_zero ? !genotypes[j, i] : genotypes[j, i])
                genotypes[j, i] = !genotypes[j, i]
            end
        end
        if any(@view genotypes[:, i]) != var_black[i]
            var_black[i] = !var_black[i]
            topology_changed = true
        end
    end
    return topology_changed
end

function update!(
    var_black,
    children,
    genotypes,
    Pc,
    Pm,
    high_class,
    mid_class,
    low_class,
    black=BitVector(),
    white=BitVector();
    fixed_mask=nothing,
)
    # If every element is fixed black/white, crossover and mutation can never
    # change the topology and the `while !topology_changed` loop below would
    # spin forever. Return early in that case.
    nel = length(var_black)
    isfixed = if fixed_mask === nothing
        i -> (!isempty(black) && black[i]) || (!isempty(white) && white[i])
    else
        i -> fixed_mask[i]
    end
    any_free = false
    for i in 1:nel
        if !isfixed(i)
            any_free = true
            break
        end
    end
    any_free || return var_black

    # Fixed elements must never be sampled as crossover partners; remove
    # them from the class lists while keeping the classification slices.
    high_free = [i for i in high_class if !isfixed(i)]
    mid_free = [i for i in mid_class if !isfixed(i)]
    low_free = [i for i in low_class if !isfixed(i)]
    # Keep fixed-element offspring columns equal to the fixed parent genotype.
    for i in 1:nel
        if isfixed(i)
            @views children[:, i] .= genotypes[:, i]
        end
    end

    topology_changed = false
    # The crossover/mutation pass is stochastic, but at extreme probabilities
    # (Pc = Pm ≈ 1, which happens when the volume fraction reaches its target)
    # it becomes deterministic: every element's genotype is driven to its
    # class-uniform state, after which `var_black` cannot flip and the retry
    # loop would spin forever. Bound the number of attempts; the design can
    # change again in the next outer iteration once the sensitivities (and
    # hence the classes) move.
    attempts = 0
    while !topology_changed
        attempts += 1
        attempts >= 100 && break
        # Crossover for all classes
        _crossover_class_free!(
            children, genotypes, high_free, mid_free, low_free, Pc; single_threshold=0.5
        )
        _crossover_class_free!(
            children,
            genotypes,
            mid_free,
            high_free,
            low_free,
            Pc;
            single_threshold=0.5 + 0.5 * Pc,
        )
        _crossover_class_free!(
            children, genotypes, low_free, mid_free, high_free, Pc; single_threshold=0.5
        )
        # Copy only free columns: fixed genotypes stay immutable.
        for i in 1:nel
            isfixed(i) && continue
            @views genotypes[:, i] .= children[:, i]
        end

        # Mutation for all classes
        c1 = _mutate_class_free!(genotypes, var_black, high_free, Pm; flip_from_zero=true)
        c2 = _mutate_class_free!(genotypes, var_black, mid_free, Pm; flip_from_zero=false)
        c3 = _mutate_class_free!(genotypes, var_black, low_free, Pm; flip_from_zero=false)
        topology_changed = c1 | c2 | c3
    end

    return var_black
end

function (b::GESO)(
    x0=copy(b.comp.solver.vars); seed=NaN, black=BitVector(), white=BitVector()
)
    @unpack tol, maxiter = b
    @unpack obj_trace, topology, sens_tol, vars = b
    @unpack Pcmin, Pcmax, Pmmin, Pmmax, Pen = b
    @unpack string_length, genotypes, children, var_black = b
    @unpack cum_var_volumes, var_volumes, order = b
    @unpack total_volume, cellvolumes = b.vol
    T = eltype(x0)
    V = b.vol_limit
    design_volume = V * total_volume

    nel = length(topology)
    nvars = length(vars)
    sens = zeros(T, nvars)
    old_sens = similar(sens)
    length(x0) == nel ||
        throw(DimensionMismatch("GESO: x0 must have length $nel (got $(length(x0)))"))
    nvars == nel || throw(
        DimensionMismatch("GESO: internal design vector has length $nvars, expected $nel"),
    )
    solver = b.comp.solver
    typeof(solver.penalty) === typeof(b.penalty) || throw(
        ArgumentError(
            "GESO: solver penalty type $(typeof(solver.penalty)) must match algorithm penalty type $(typeof(b.penalty))",
        ),
    )
    setpenalty!(solver, b.penalty.p)

    # Validate black and white vectors
    if !isempty(black)
        length(black) == nel ||
            throw(DimensionMismatch("black must have length $nel (got $(length(black)))"))
    end
    if !isempty(white)
        length(white) == nel ||
            throw(DimensionMismatch("white must have length $nel (got $(length(white)))"))
    end
    white = _effective_white(solver.problem, white, black, nel)
    fixed_mask = falses(nel)
    for i in 1:nel
        isb = !isempty(black) && black[i]
        isw = !isempty(white) && white[i]
        (isb && isw) && throw(ArgumentError("elements cannot be both black and white"))
        fixed_mask[i] = isb || isw
    end

    # Set seed
    isnan(seed) || Random.seed!(seed)

    # Initialize the topology (work with full design variables)
    for i in eachindex(topology)
        topology[i] = round(x0[i])
    end
    copyto!(vars, topology)

    # Initialize black elements to 1 (solid) and white elements to 0 (void)
    initialize_black_white!(topology, vars, black, white)
    # GESO additionally tracks each element's black/white genotype state.
    # Free elements start from the user's initial design `x0`.
    @inbounds for i in eachindex(topology)
        if !isempty(black) && black[i]
            var_black[i] = true
            for j in axes(genotypes, 1)
                genotypes[j, i] = true
            end
        elseif !isempty(white) && white[i]
            var_black[i] = false
            for j in axes(genotypes, 1)
                genotypes[j, i] = false
            end
        else
            var_black[i] = topology[i] > 0.5
            for j in axes(genotypes, 1)
                genotypes[j, i] = var_black[i]
            end
        end
    end
    children .= genotypes

    check = x -> x > design_volume
    current_volume = dot(vars, var_volumes)
    vol = current_volume / total_volume
    # Main loop
    change = T(1)
    iter = 0
    k = length(b.obj_trace)
    while (change > tol || vol > V) && iter < maxiter
        iter += 1
        if iter > 1
            old_sens .= sens
        end
        for j in max(2, k - iter + 2):k
            obj_trace[j - 1] = obj_trace[j]
        end
        obj_trace[k] = _filtered_compliance_sensitivity!(
            sens, b.comp, b.filter, vars, b.representation
        )
        rmul!(sens, -1)
        if iter > 1
            @. sens = (sens + old_sens) / 2
        end

        # Classify the cells by their sensitivities
        # Note: black and white elements are included in sensitivity sorting
        # but will be excluded from mutation via update! function
        sortperm!(order, sens; rev=true)
        accumulate!(+, cum_var_volumes, view(var_volumes, order))
        # `check` is guaranteed to find an index (cum_var_volumes[end] ==
        # total volume > design volume for vol_limit < 1); `something` keeps
        # the code safe if the volume limit is ever reached exactly.
        N1 = something(findfirst(check, cum_var_volumes), nel + 1) - 1
        N2 = (nel - N1) ÷ 2
        N3 = nvars - N1 - N2
        high_class = @view order[1:N1]
        mid_class = @view order[(N1 + 1):(N1 + N2)]
        low_class = @view order[(N1 + N2 + 1):end]

        # Crossover and mutation
        Prg = get_progress(current_volume, total_volume, design_volume)
        Pc, Pm = get_probs(b, Prg)
        vars .= update!(
            var_black,
            children,
            genotypes,
            Pc,
            Pm,
            high_class,
            mid_class,
            low_class,
            black,
            white;
            fixed_mask,
        )

        # Update crossover and mutation probabilities
        current_volume = dot(vars, var_volumes)
        vol = current_volume / total_volume

        if iter >= k
            l = sum(@view obj_trace[1:(k ÷ 2)])
            h = sum(@view obj_trace[(k ÷ 2 + 1):k])
            change = iszero(h) ? (iszero(l) ? T(0) : T(1)) : abs(l - h) / h
        end
    end

    copyto!(topology, vars)

    # Evaluate the returned topology: `obj_trace[k]` belongs to the design
    # from before the last update.
    objval = _evaluate_representation(b.comp, b.filter, b.representation, topology)
    b.result.objval = objval
    b.result.change = change
    b.result.converged = change <= tol
    b.result.fevals = iter + 1

    return b.result
end
