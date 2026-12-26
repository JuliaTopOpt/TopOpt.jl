mutable struct BESOResult{T,Tt<:AbstractVector{T}}
    topology::Tt
    objval::T
    change::T
    converged::Bool
    fevals::Int
end

"""
The BESO algorithm, see [HuangXie2010](@cite).
"""
struct BESO{
    T,
    Tc<:ComplianceFun{T},
    Tv1<:VolumeFun{T},
    Tv2,
    Tf,
    To2<:MVector{<:Any,T},
    Tr<:BESOResult{T},
    Tp<:AbstractPenalty{T},
    Trep,
} <: TopOptAlgorithm
    comp::Tc
    vol::Tv1
    vol_limit::Tv2
    filter::Tf
    vars::Vector{T}
    topology::Vector{T}
    er::T
    maxiter::Int
    penalty::Tp
    obj_trace::To2
    tol::T
    sens_tol::T
    result::Tr
    representation::Trep
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::BESO)
    return println(io, "TopOpt BESO algorithm")
end

function BESO(
    comp::ComplianceFun,
    vol::VolumeFun,
    vol_limit,
    filter;
    maxiter=200,
    tol=0.0001,
    p=3.0,
    er=0.02,
    sens_tol=tol / 100,
    k=10,
    representation=nothing,
)
    _check_binary_sens_filter(filter, "BESO")
    comp.solver === vol.solver || throw(
        ArgumentError(
            "BESO: comp and vol must be constructed from the same solver, got $(typeof(comp.solver)) and $(typeof(vol.solver)).",
        ),
    )
    T = eltype(comp.solver.vars)
    0 < vol_limit < 1 || throw(
        ArgumentError(
            "BESO: vol_limit must be strictly between 0 and 1 (exclusive), got $vol_limit",
        ),
    )
    penalty = comp.solver.penalty
    setpenalty!(penalty, p)
    solver = comp.solver
    nel = Ferrite.getncells(solver.problem.ch.dh.grid)
    rep =
        representation === nothing ? DensityRepresentation(solver.problem) : representation
    design_dimension(rep) == nel || throw(
        ArgumentError(
            "BESO operates on element-density design variables; representation has dimension $(design_dimension(rep)); expected $nel.",
        ),
    )
    topology = zeros(T, nel)
    result = BESOResult(topology, T(NaN), T(NaN), false, 0)
    # BESO now works with full design variables
    nvars = nel
    vars = zeros(T, nvars)
    obj_trace = zeros(MVector{k,T})

    return BESO{
        T,
        typeof(comp),
        typeof(vol),
        typeof(T(vol_limit)),
        typeof(filter),
        typeof(obj_trace),
        typeof(result),
        typeof(penalty),
        typeof(rep),
    }(
        comp,
        vol,
        T(vol_limit),
        filter,
        vars,
        topology,
        T(er),
        maxiter,
        penalty,
        obj_trace,
        T(tol),
        T(sens_tol),
        result,
        rep,
    )
end

function Utilities.setpenalty!(b::BESO, p::Number)
    b.penalty.p = p
    return b
end

function (b::BESO)(x0=copy(b.comp.solver.vars); black=BitVector(), white=BitVector())
    T = eltype(x0)
    @unpack er, tol, maxiter = b
    @unpack obj_trace, topology, sens_tol, vars = b
    @unpack solver = b.comp
    @unpack total_volume, cellvolumes = b.vol
    V = b.vol_limit
    k = length(obj_trace)
    sens = zeros(T, length(vars))
    old_sens = similar(sens)

    nel = length(topology)
    length(x0) == nel ||
        throw(DimensionMismatch("BESO: x0 must have length $nel (got $(length(x0)))"))
    length(vars) == nel || throw(
        DimensionMismatch(
            "BESO: internal design vector has length $(length(vars)), expected $nel"
        ),
    )

    # Validate black and white vectors, and include domain-mask cells as fixed
    # void so representations with excluded cells stay untouched.
    if !isempty(black)
        length(black) == nel ||
            throw(DimensionMismatch("black must have length $nel (got $(length(black)))"))
    end
    if !isempty(white)
        length(white) == nel ||
            throw(DimensionMismatch("white must have length $nel (got $(length(white)))"))
    end
    white = _effective_white(solver.problem, white, black, nel)
    free_indices = Int[]
    sizehint!(free_indices, nel)
    for i in 1:nel
        isb = !isempty(black) && black[i]
        isw = !isempty(white) && white[i]
        (isb && isw) && throw(ArgumentError("elements cannot be both black and white"))
        (!isb && !isw) && push!(free_indices, i)
    end

    # Initialize the topology (work with full design variables)
    for i in eachindex(topology)
        topology[i] = round(x0[i])
    end
    copyto!(vars, topology)

    # Initialize black elements to 1 (solid) and white elements to 0 (void)
    initialize_black_white!(topology, vars, black, white)

    # Calculate the current volume fraction
    true_vol = vol = dot(topology, cellvolumes) / total_volume
    # Main loop
    change = T(1)
    iter = 0
    typeof(solver.penalty) === typeof(b.penalty) || throw(
        ArgumentError(
            "BESO: solver penalty type $(typeof(solver.penalty)) must match algorithm penalty type $(typeof(b.penalty))",
        ),
    )
    setpenalty!(solver, b.penalty.p)
    while (change > tol || true_vol > V) && iter < maxiter
        iter += 1
        if iter > 1
            old_sens .= sens
        end
        vol = max(vol * (1 - er), V)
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
        l1, l2 = minimum(sens), maximum(sens)
        while (l2 - l1) / l2 > sens_tol
            th = (l1 + l2) / 2
            for i in free_indices
                topology[i] = T(sign(sens[i] - th) > 0)
            end
            if dot(topology, cellvolumes) - vol * total_volume > 0
                l1 = th
            else
                l2 = th
            end
        end
        copyto!(vars, topology)
        true_vol = dot(topology, cellvolumes) / total_volume
        if iter >= k
            l = sum(@view obj_trace[1:(k ÷ 2)])
            h = sum(@view obj_trace[(k ÷ 2 + 1):k])
            change = iszero(h) ? (iszero(l) ? T(0) : T(1)) : abs(l - h) / h
        end
    end

    # Evaluate the returned topology: `obj_trace[k]` belongs to the design
    # from before the last update.
    objval = _evaluate_representation(b.comp, b.filter, b.representation, topology)
    converged = change <= tol
    fevals = iter + 1
    @pack! b.result = change, objval, converged, fevals

    return b.result
end
