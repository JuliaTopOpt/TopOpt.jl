mutable struct _PETScTSEventState
    pc::Any
    indicator::Any
    postevent::Any
    nevents::Int
    error::Any
end

const _PETSC_TS_EVENT_STATES = Dict{Ptr{Cvoid},Any}()

function _petsc_ts_event_indicator_callback(
    ::Ptr{Cvoid},
    time::Cdouble,
    u_ptr::Ptr{Cvoid},
    fvalue_ptr::Ptr{Cdouble},
    ctx_ptr::Ptr{Cvoid},
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScTSEventState
    try
        uvec = PETSc.LibPETSc.PetscVec(state.pc, u_ptr; own=false)
        ulocal = PETSc.with_local_array!(uvec; read=true, write=false) do arr
            return Vector{Float64}(arr)
        end
        values = state.indicator(Float64(time), ulocal)
        if state.nevents == 1 && values isa Real
            val = Float64(values)
            isfinite(val) ||
                throw(ArgumentError("TS event indicator must return finite values."))
            unsafe_store!(fvalue_ptr, val, 1)
        else
            values isa AbstractVector || throw(
                ArgumentError(
                    "TS event indicator must return a Real or a vector of length $(state.nevents).",
                ),
            )
            length(values) == state.nevents || throw(
                DimensionMismatch(
                    "TS event indicator returned $(length(values)) values; expected $(state.nevents).",
                ),
            )
            for i in 1:state.nevents
                val = Float64(values[i])
                isfinite(val) ||
                    throw(ArgumentError("TS event indicator must return finite values."))
                unsafe_store!(fvalue_ptr, val, i)
            end
        end
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

function _petsc_ts_postevent_callback(
    ::Ptr{Cvoid},
    nevents_zero::Int64,
    events_zero_ptr::Ptr{Int64},
    time::Cdouble,
    u_ptr::Ptr{Cvoid},
    forwardsolve::Cint,
    ctx_ptr::Ptr{Cvoid},
)::Cint
    state = unsafe_pointer_to_objref(ctx_ptr)::_PETScTSEventState
    try
        state.postevent === nothing && return Cint(0)
        events = Int[
            Int(unsafe_load(events_zero_ptr, i + 1)) for i in 0:(Int(nevents_zero) - 1)
        ]
        uvec = PETSc.LibPETSc.PetscVec(state.pc, u_ptr; own=false)
        ulocal = PETSc.with_local_array!(uvec; read=true, write=false) do arr
            return Vector{Float64}(arr)
        end
        result = state.postevent(Float64(time), ulocal, events, forwardsolve != 0)
        if result isa AbstractVector
            length(result) == length(ulocal) || throw(
                DimensionMismatch(
                    "TS postevent callback returned $(length(result)) entries; expected $(length(ulocal)).",
                ),
            )
            PETSc.with_local_array!(uvec; read=false, write=true) do arr
                return copyto!(arr, result)
            end
        elseif result !== nothing
            throw(
                ArgumentError(
                    "TS postevent callback must return nothing or a local state vector."
                ),
            )
        end
        return Cint(0)
    catch err
        state.error = err
        return Cint(1)
    end
end

function _enable_postevent_event(
    ::Ptr{Cvoid}, ::Int64, ::Ptr{Int64}, ::Cdouble, ::Ptr{Cvoid}, ::Cint, ::Ptr{Cvoid}
)::Cint
    return Cint(0)
end

"""
    petsc_ts_set_events!(ts, indicator; nevents=1, direction=0, terminate=false,
        postevent=nothing, tolerance=nothing)

Install PETSc `TS` event handling on a raw PETSc `TS` object. `indicator(t, u_local)`
returns one finite scalar (when `nevents=1`) or a vector of `nevents` values.
`direction` and `terminate` are scalars or vectors of length `nevents`.
`postevent(t, u_local, events, forwardsolve)` may return nothing or a replacement
local state vector. `tolerance` sets PETSc's event zero-crossing tolerance.
Returns `ts`.
"""
function petsc_ts_set_events!(
    ts,
    indicator::Function;
    nevents::Integer=1,
    direction=0,
    terminate::Bool=false,
    postevent=nothing,
    tolerance::Union{Nothing,Real}=nothing,
)
    nevents >= 1 || throw(ArgumentError("nevents must be positive."))
    postevent === nothing ||
        postevent isa Function ||
        throw(ArgumentError("postevent must be a function or nothing."))
    lib_param = typeof(ts).parameters[1]
    pc = PETSc.getlib(lib_param)
    PETSc.check_initialized(pc)
    dirs =
        direction isa AbstractVector ? Int.(direction) : fill(Int(direction), Int(nevents))
    terms = if terminate isa AbstractVector
        Bool.(terminate)
    else
        fill(Bool(terminate), Int(nevents))
    end
    length(dirs) == nevents ||
        throw(DimensionMismatch("direction has length $(length(dirs)); expected $nevents."))
    length(terms) == nevents || throw(
        DimensionMismatch("terminate has length $(length(terms)); expected $nevents.")
    )
    all(d -> d in (-1, 0, 1), dirs) ||
        throw(ArgumentError("event directions must be -1, 0, or 1."))
    state = _PETScTSEventState(pc, indicator, postevent, Int(nevents), nothing)
    cb_ind = @cfunction(
        _petsc_ts_event_indicator_callback,
        Cint,
        (Ptr{Cvoid}, Cdouble, Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cvoid}),
    )
    cb_post = if postevent === nothing
        @cfunction(
            _enable_postevent_event,
            Cint,
            (Ptr{Cvoid}, Int64, Ptr{Int64}, Cdouble, Ptr{Cvoid}, Cint, Ptr{Cvoid}),
        )
    else
        @cfunction(
            _petsc_ts_postevent_callback,
            Cint,
            (Ptr{Cvoid}, Int64, Ptr{Int64}, Cdouble, Ptr{Cvoid}, Cint, Ptr{Cvoid}),
        )
    end
    dirs_t = PETSc.inttype(pc).(dirs)
    terms_t = PETSc.LibPETSc.PetscBool.(terms)
    ctx_ptr = pointer_from_objref(state)
    GC.@preserve state begin
        PETSc.LibPETSc.TSSetEventHandler(
            pc,
            ts,
            PETSc.inttype(pc)(nevents),
            dirs_t,
            terms_t,
            Ptr{Cvoid}(cb_ind),
            Ptr{Cvoid}(cb_post),
            ctx_ptr,
        )
        if tolerance !== nothing
            tol = Float64(tolerance)
            isfinite(tol) && tol >= 0 ||
                throw(ArgumentError("event tolerance must be finite nonnegative."))
            PETSc.LibPETSc.TSSetEventTolerances(pc, ts, tol, Float64[Float64(tol)])
        end
    end
    _PETSC_TS_EVENT_STATES[ts.ptr] = state
    return ts
end

"""
    petsc_ts_clear_events!(ts)

Release Julia-side event callback state associated with a raw PETSc `TS`.
"""
function petsc_ts_clear_events!(ts)
    pop!(_PETSC_TS_EVENT_STATES, ts.ptr, nothing)
    return nothing
end
