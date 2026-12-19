mutable struct _PETScTaoState
    petsclib::Any
    x::Vector{Float64}
    gradient::Vector{Float64}
    fg::Any
    error::Any
    function_evaluations::Int
end

function _petsc_tao_objgrad_callback(
    ::Ptr{Cvoid},
    x_ptr::Ptr{Cvoid},
    f_ptr::Ptr{Cdouble},
    g_ptr::Ptr{Cvoid},
    ctx_ptr::Ptr{Cvoid},
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScTaoState
    try
        xvec = PETSc.LibPETSc.PetscVec(state.petsclib, x_ptr; own=false)
        PETSc.with_local_array!(xvec; read=true, write=false) do arr
            return copyto!(state.x, arr)
        end
        objective = state.fg(state.x, state.gradient)
        objective isa Real && isfinite(objective) || throw(
            ArgumentError(
                "petsc_tao_minimize: objective must be finite real, got $(repr(objective)).",
            ),
        )
        all(isfinite, state.gradient) || throw(
            ArgumentError("petsc_tao_minimize: gradient must contain only finite values."),
        )
        unsafe_store!(f_ptr, Float64(objective))
        gvec = PETSc.LibPETSc.PetscVec(state.petsclib, g_ptr; own=false)
        PETSc.with_local_array!(gvec; read=false, write=true) do arr
            return copyto!(arr, state.gradient)
        end
        state.function_evaluations += 1
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

function _petsc_tao_bound_vector(
    pc, comm, bound, n::Int, ::Type{T}, default::T, name::String
) where {T}
    values = if bound === nothing
        fill(default, n)
    elseif bound isa Real
        v = convert(T, bound)
        isnan(v) && throw(
            ArgumentError("petsc_tao_minimize: $name bound must not be NaN, got $bound."),
        )
        fill(v, n)
    elseif bound isa AbstractVector
        length(bound) == n || throw(
            DimensionMismatch(
                "petsc_tao_minimize: $name bound has length $(length(bound)); expected $n.",
            ),
        )
        begin
            converted = T[]
            for value in bound
                v = convert(T, value)
                isnan(v) && throw(
                    ArgumentError(
                        "petsc_tao_minimize: $name bound must not contain NaN, got $value.",
                    ),
                )
                push!(converted, v)
            end
            converted
        end
    else
        throw(
            ArgumentError(
                "petsc_tao_minimize: $name bound must be nothing, a scalar, or an AbstractVector, got $(typeof(bound)).",
            ),
        )
    end
    return values
end

function _petsc_tao_solution_status(pc, tao)
    its, f, gnorm, cnorm, xdiff, reason = _DMPLEX_LIB.TaoGetSolutionStatus(pc, tao)
    sol = _DMPLEX_LIB.TaoGetSolution(pc, tao)
    T = PETSc.scalartype(pc)
    values = PETSc.with_local_array!(sol; read=true, write=false) do arr
        return Vector{T}(arr)
    end
    return (;
        x=values,
        minimum=Float64(f),
        gradient_norm=Float64(gnorm),
        constraint_norm=Float64(cnorm),
        x_diff=Float64(xdiff),
        iterations=Int(its),
        reason,
    )
end

"""
    PETScExt.petsc_tao_minimize(fg, x0; lower=nothing, upper=nothing,
                                tao_type=nothing, gatol=1e-8, grtol=1e-8,
                                gttol=1e-8, max_iter=200, max_funcs=10000,
                                set_from_options=true)

Bound-constrained or unconstrained minimization of a differentiable objective
with PETSc's low-level TAO backend. `fg(x, g)` receives a Julia `Vector` copy of
the current iterate, must fill `g` with the gradient of the same length, and
returns the finite scalar objective value. `lower` and `upper` may be scalars or
vectors (defaults are unbounded). If `tao_type` is omitted, `"blmvm"` is used
when bounds are provided and `"lmvm"` otherwise. This is a serial proof of
concept on `MPI.COMM_SELF`. Returns a named tuple with `x`, `minimum`,
`gradient_norm`, `constraint_norm`, `x_diff`, `iterations`, `reason`, and
`function_evaluations`.
"""
function petsc_tao_minimize(
    fg::Function,
    x0::AbstractVector;
    lower=nothing,
    upper=nothing,
    tao_type=nothing,
    gatol::Real=1.0e-8,
    grtol::Real=1.0e-8,
    gttol::Real=1.0e-8,
    max_iter::Integer=200,
    max_funcs::Integer=10000,
    set_from_options::Bool=true,
)
    isempty(x0) && throw(ArgumentError("petsc_tao_minimize: x0 must not be empty."))
    all(isfinite, x0) ||
        throw(ArgumentError("petsc_tao_minimize: x0 must contain finite values."))
    max_iter >= 0 || throw(
        ArgumentError("petsc_tao_minimize: max_iter must be nonnegative, got $max_iter."),
    )
    max_funcs >= 1 || throw(
        ArgumentError("petsc_tao_minimize: max_funcs must be positive, got $max_funcs.")
    )
    all(v -> isfinite(v) && v >= 0, (gatol, grtol, gttol)) || throw(
        ArgumentError(
            "petsc_tao_minimize: tolerances must be finite and nonnegative, got $(gatol), $(grtol), $(gttol).",
        ),
    )
    if lower === nothing && upper === nothing
        has_bounds = false
    else
        has_bounds = true
    end
    n = length(x0)
    requested_type =
        tao_type === nothing ? (has_bounds ? "blmvm" : "lmvm") : String(tao_type)
    isempty(requested_type) &&
        throw(ArgumentError("petsc_tao_minimize: tao_type must not be empty."))
    T0 = float(eltype(x0))
    pc = try
        _petsc_lib(T0)
    catch
        _petsc_lib(Float64)
    end
    _ensure_petsc_initialized!(pc)
    T = PETSc.LibPETSc.scalartype(pc)
    x0_values = Vector{T}(x0)
    lower_values = if has_bounds
        _petsc_tao_bound_vector(pc, MPI.COMM_SELF, lower, n, T, -T(Inf), "lower")
    else
        nothing
    end
    upper_values = if has_bounds
        _petsc_tao_bound_vector(pc, MPI.COMM_SELF, upper, n, T, T(Inf), "upper")
    else
        nothing
    end
    if has_bounds
        all(lower_values[i] <= upper_values[i] for i in 1:n) || throw(
            ArgumentError(
                "petsc_tao_minimize: every lower bound must be <= its upper bound."
            ),
        )
    end
    comm = MPI.COMM_SELF
    xvec = nothing
    lower_vec = nothing
    upper_vec = nothing
    gradient_vec = nothing
    tao = nothing
    state = _PETScTaoState(pc, zeros(Float64, n), zeros(Float64, n), fg, nothing, 0)
    try
        xvec = PETSc.PetscVec(pc, comm, x0_values)
        gradient_vec = PETSc.PetscVec(pc, comm, zeros(T, n))
        tao = _DMPLEX_LIB.TaoCreate(pc, comm)
        _DMPLEX_LIB.TaoSetType(pc, tao, requested_type)
        if has_bounds
            lower_vec = PETSc.PetscVec(pc, comm, lower_values)
            upper_vec = PETSc.PetscVec(pc, comm, upper_values)
            _DMPLEX_LIB.TaoSetVariableBounds(pc, tao, lower_vec, upper_vec)
        end
        _DMPLEX_LIB.TaoSetSolution(pc, tao, xvec)
        _DMPLEX_LIB.TaoSetTolerances(
            pc, tao, Float64(gatol), Float64(grtol), Float64(gttol)
        )
        _DMPLEX_LIB.TaoSetMaximumIterations(pc, tao, max_iter)
        _DMPLEX_LIB.TaoSetMaximumFunctionEvaluations(pc, tao, max_funcs)
        set_from_options && _DMPLEX_LIB.TaoSetFromOptions(pc, tao)
        callback = @cfunction(
            _petsc_tao_objgrad_callback,
            Cint,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cvoid}, Ptr{Cvoid})
        )
        callback_ptr = Ptr{Cvoid}(callback)
        ctx_ptr = pointer_from_objref(state)
        GC.@preserve state begin
            _DMPLEX_LIB.TaoSetObjectiveAndGradient(
                pc, tao, gradient_vec, callback_ptr, ctx_ptr
            )
            try
                _DMPLEX_LIB.TaoSolve(pc, tao)
            catch err
                state.error === nothing && rethrow()
                throw(state.error)
            end
        end
        state.error === nothing || throw(state.error)
        status = _petsc_tao_solution_status(pc, tao)
        return (;
            x=status.x,
            minimum=status.minimum,
            gradient_norm=status.gradient_norm,
            constraint_norm=status.constraint_norm,
            x_diff=status.x_diff,
            iterations=status.iterations,
            reason=status.reason,
            function_evaluations=state.function_evaluations,
        )
    finally
        tao === nothing || PETSc.destroy!(tao)
        xvec === nothing || PETSc.destroy!(xvec)
        lower_vec === nothing || PETSc.destroy!(lower_vec)
        upper_vec === nothing || PETSc.destroy!(upper_vec)
        gradient_vec === nothing || PETSc.destroy!(gradient_vec)
    end
end

function petsc_tao_minimize(
    objective::Function, gradient::Function, x0::AbstractVector; kwargs...
)
    fg = (x, g) -> begin
        g .= gradient(x)
        return objective(x)
    end
    return petsc_tao_minimize(fg, x0; kwargs...)
end
