function _dm_and_petsclib(x)
    if x isa PETScDMPlexProblem || x isa PETScDMDAProblem
        x.active || throw(
            ArgumentError("$x has been destroyed; rebuild it before using DM operations."),
        )
        return x.dm, x.petsclib
    end
    if x isa PETSc.LibPETSc.AbstractPetscDM
        lib_param = typeof(x).parameters[1]
        pc = try
            PETSc.getlib(lib_param)
        catch
            lib_param
        end
        return x, pc
    end
    return throw(
        ArgumentError(
            "expected a PETScDMDAProblem, PETScDMPlexProblem, or PETSc DM handle; got $(typeof(x)).",
        ),
    )
end

"""
    petsc_dm_labels(prob_or_dm)

Return the names of the `DMLabel`s attached to a distributed PETSc problem or
DM handle.
"""
function petsc_dm_labels(prob_or_dm)
    dm, pc = _dm_and_petsclib(prob_or_dm)
    n = Int(PETSc.LibPETSc.DMGetNumLabels(pc, dm))
    names = String[]
    for i in 0:(n - 1)
        name = PETSc.LibPETSc.DMGetLabelName(pc, dm, i)
        push!(names, String(name))
    end
    return names
end

function _dm_has_label(dm, pc, name::AbstractString)
    return Bool(PETSc.LibPETSc.DMHasLabel(pc, dm, String(name)))
end

"""
    petsc_dm_label_value(prob_or_dm, name, point)

Return the integer value of label `name` on local mesh point `point` (`-1` if
the point has no value in that label).
"""
function petsc_dm_label_value(prob_or_dm, name::AbstractString, point::Integer)
    dm, pc = _dm_and_petsclib(prob_or_dm)
    return Int(PETSc.LibPETSc.DMGetLabelValue(pc, dm, String(name), point))
end

"""
    petsc_dm_set_label!(prob_or_dm, name, point, value; create=true)

Set `label[point] = value`, creating the label if it does not exist and
`create=true`. Returns the DM.
"""
function petsc_dm_set_label!(
    prob_or_dm, name::AbstractString, point::Integer, value::Integer; create::Bool=true
)
    dm, pc = _dm_and_petsclib(prob_or_dm)
    point >= 0 || throw(ArgumentError("label point must be nonnegative, got $point."))
    if !_dm_has_label(dm, pc, name)
        create ||
            throw(ArgumentError("label '$name' does not exist on the DM and create=false."))
        PETSc.LibPETSc.DMCreateLabel(pc, dm, String(name))
    end
    PETSc.LibPETSc.DMSetLabelValue(
        pc, dm, String(name), PETSc.inttype(pc)(point), PETSc.inttype(pc)(value)
    )
    return dm
end

"""
    petsc_dm_label_stratum(prob_or_dm, name, value)

Return the local point indices in label `name` whose value equals `value`.
"""
function petsc_dm_label_stratum(prob_or_dm, name::AbstractString, value::Integer)
    dm, pc = _dm_and_petsclib(prob_or_dm)
    is = nothing
    try
        is = PETSc.LibPETSc.DMGetStratumIS(pc, dm, String(name), PETSc.inttype(pc)(value))
        is.ptr == C_NULL && return Int[]
        raw = PETSc.LibPETSc.ISGetIndices(pc, is)
        out = collect(Int, raw)
        PETSc.LibPETSc.ISRestoreIndices(pc, is, raw)
        return out
    finally
        is === nothing || is.ptr == C_NULL || PETSc.destroy!(is)
    end
end

"""
    petsc_dm_adapt_label(prob_or_dm, label_name; points=nothing, values=nothing)

Adapt a PETSc DM using `DMLabel` `label_name`, interpreting label values with
PETSc's `DM_ADAPT_REFINE` / `DM_ADAPT_COARSEN` / `DM_ADAPT_KEEP` flags. When
`points` and `values` are supplied the label is created if needed and each
point is assigned its value before adaptation. Returns the adapted owned DM
(or `nothing` when PETSc cannot produce an adapted mesh). For a
`PETScDMPlexProblem` this returns a new PETSc DM; the TopOpt problem metadata is
not rebuilt automatically.
"""
function petsc_dm_adapt_label(
    prob_or_dm, label_name::AbstractString; points=nothing, values=nothing
)
    dm, pc = _dm_and_petsclib(prob_or_dm)
    if (points === nothing) != (values === nothing)
        throw(ArgumentError("points and values must be supplied together."))
    end
    if points !== nothing
        length(points) == length(values) || throw(
            DimensionMismatch(
                "points and values must have the same length, got $(length(points)) and $(length(values)).",
            ),
        )
        for (point, value) in zip(points, values)
            petsc_dm_set_label!(prob_or_dm, label_name, Int(point), Int(value))
        end
    end
    _dm_has_label(dm, pc, label_name) ||
        throw(ArgumentError("label '$label_name' does not exist on the DM."))
    label = PETSc.label(dm, label_name)
    label === nothing &&
        throw(ArgumentError("label '$label_name' could not be retrieved from the DM."))
    raw = PETSc.LibPETSc.DMAdaptLabel(pc, dm, label)
    raw.ptr == C_NULL && return nothing
    return PETSc.narrow(raw; own=true)
end

"""
    petsc_dm_refine(prob_or_dm; comm=nothing)

Refine a DM with PETSc's `DMRefine` and return the refined owned DM (or
`nothing` when the DM does not support uniform refinement). For a
`PETScDMDAProblem` the refined DM has twice the resolution along each axis.
"""
function petsc_dm_refine(prob_or_dm; comm=nothing)
    dm, pc = _dm_and_petsclib(prob_or_dm)
    c = comm === nothing ? PETSc.LibPETSc.PetscObjectGetComm(pc, dm) : comm
    raw = PETSc.LibPETSc.DMRefine(pc, dm, c)
    raw.ptr == C_NULL && return nothing
    return PETSc.narrow(raw; own=true)
end

"""
    petsc_dmplex_repartition(prob_or_dm; overlap=0)

Return a new distributed `DMPlex` DM produced by PETSc's `DMPlexDistribute`
with `overlap` cell layers of overlap. On one rank PETSc returns a clone; on
multiple ranks the mesh is redistributed over the communicator. The returned
DM owns its handle and must be destroyed with `PETSc.destroy!`. For a
`PETScDMPlexProblem` the design density and TopOpt metadata are not migrated;
use this to inspect or build a new distributed mesh representation.
"""
function petsc_dmplex_repartition(prob_or_dm; overlap::Integer=0)
    dm, _ = _dm_and_petsclib(prob_or_dm)
    overlap >= 0 ||
        throw(ArgumentError("repartition overlap must be nonnegative, got $overlap."))
    return PETSc.distribute(dm; overlap=Int(overlap))
end
