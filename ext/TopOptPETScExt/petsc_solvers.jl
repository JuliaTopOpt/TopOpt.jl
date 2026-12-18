function _petsc_lib(::Type{T}) where {T}
    for pc in PETSc.petsclibs
        PETSc.LibPETSc.scalartype(pc) === T && return pc
    end
    return throw(
        ArgumentError(
            "TopOptPETScExt: no PETSc library with scalar type $T is available; " *
            "available scalar types are $(map(PETSc.LibPETSc.scalartype, PETSc.petsclibs)).",
        ),
    )
end

function _ensure_petsc_initialized!(pc)
    PETSc.isinitialized(pc) || PETSc.initialize(pc)
    return pc
end

function _petsc_comm_for_serial_problem(comm)
    MPI.Comm_size(comm) == 1 || throw(
        ArgumentError(
            "PETScSolver for serial TopOpt problems requires a single MPI rank " *
            "(got $(MPI.Comm_size(comm))). Use PETScDMDAProblem for distributed MPI runs.",
        ),
    )
    return comm
end

"""
    PETScSolver <: TopOpt.FEA.AbstractLinearSolver

PETSc KSP backend for the existing serial TopOpt problem/solver API. Options are
passed through `FEASolver(PETScSolver, problem; ksp_type=..., pc_type=...)` or per
solve call. This proof-of-concept path is single-rank; see [`PETScDMDAProblem`](@ref)
for the distributed DMDA workflow.
"""
struct PETScSolver <: AbstractLinearSolver end

function TopOpt.FEA.solve_system!(
    ::Type{PETScSolver},
    solver::GenericFEASolver,
    K,
    f,
    lhs;
    reuse_fact=false,
    safe=false,
    kwargs...,
)
    T = eltype(lhs)
    pc = _ensure_petsc_initialized!(_petsc_lib(T))
    comm = _petsc_comm_for_serial_problem(MPI.COMM_WORLD)
    if safe
        _repair_zero_diagonal!(K, T)
    end
    S = K isa Symmetric ? K.data : K
    opts = merge(
        (; ksp_type="cg", pc_type="jacobi", ksp_rtol=float(solver.abstol), ksp_atol=0.0),
        (; kwargs...),
    )
    ksp = PETSc.KSP(pc, comm, S; opts...)
    try
        copyto!(lhs, ksp \ Vector(f))
    finally
        PETSc.destroy!(ksp)
    end
    return nothing
end

"""
    PETScMatrixFreeSolver <: TopOpt.FEA.AbstractLinearSolver

PETSc `MatShell` backend wrapping TopOpt's matrix-free element operator for the
existing serial problem API. Single-rank proof of concept.
"""
struct PETScMatrixFreeSolver <: AbstractLinearSolver end

function TopOpt.FEA._is_matrix_free_solver(::Type{PETScMatrixFreeSolver})
    return true
end

function TopOpt.FEA._can_skip_global_K_assembly(
    solver::GenericFEASolver{T,Physics,PETScMatrixFreeSolver}
) where {T,Physics}
    return true
end

function TopOpt.FEA._matrix_free_cache(
    solver::GenericFEASolver{T,Physics,PETScMatrixFreeSolver}
) where {T,Physics}
    cache = solver.xes
    cache isa TopOpt.FEA.MatrixFreeElementCache || throw(
        ArgumentError(
            "PETScMatrixFreeSolver is missing its matrix-free element cache; construct it with FEASolver(PETScMatrixFreeSolver, problem).",
        ),
    )
    penalty = getpenalty(solver)
    if !_matrix_free_cache_matches(
        cache, solver.elementinfo, solver.vars, penalty, solver.xmin
    )
        _update_matrix_free_cache!(
            cache, solver.elementinfo, solver.vars, penalty, solver.xmin, solver.fixed_dofs
        )
    end
    solver.meandiag = cache.meandiag
    return cache
end

function TopOpt.FEA.solve_system!(
    ::Type{PETScMatrixFreeSolver},
    solver::GenericFEASolver{T,Physics,PETScMatrixFreeSolver},
    K,
    f,
    lhs;
    reuse_fact=false,
    safe=false,
    kwargs...,
) where {T,Physics}
    pc = _ensure_petsc_initialized!(_petsc_lib(T))
    comm = _petsc_comm_for_serial_problem(MPI.COMM_WORLD)
    cache = TopOpt.FEA._matrix_free_cache(solver)
    penalty = getpenalty(solver)
    operator = MatrixFreeOperator(
        f,
        solver.elementinfo,
        cache.meandiag,
        solver.vars,
        cache,
        solver.fixed_dofs,
        solver.free_dofs,
        solver.xmin,
        penalty,
        solver.conv,
    )
    n = length(lhs)
    function mult!(y, x)
        PETSc.with_local_array!((y, x); write=(true, false)) do ya, xa
            return mul!(ya, operator, xa)
        end
        return nothing
    end
    function diagonal!(d)
        PETSc.with_local_array!(d; read=false) do da
            return copyto!(da, cache.diag)
        end
        return nothing
    end
    shell = PETSc.MatShell(mult!, pc, comm, n, n; diagonal=diagonal!, mult_transpose=mult!)
    opts = merge(
        (; ksp_type="cg", pc_type="jacobi", ksp_rtol=float(solver.abstol), ksp_atol=0.0),
        (; kwargs...),
    )
    ksp = PETSc.KSP(shell; opts...)
    try
        copyto!(lhs, ksp \ Vector(f))
    finally
        PETSc.destroy!(ksp)
        PETSc.destroy!(shell)
    end
    return nothing
end

function TopOpt.FEA.getcompliance(
    solver::GenericFEASolver{T,Physics,PETScMatrixFreeSolver}
) where {T,Physics}
    cache = TopOpt.FEA._matrix_free_cache(solver)
    operator = MatrixFreeOperator(
        solver.globalinfo.f,
        solver.elementinfo,
        cache.meandiag,
        solver.vars,
        cache,
        solver.fixed_dofs,
        solver.free_dofs,
        solver.xmin,
        getpenalty(solver),
        solver.conv,
    )
    y = similar(solver.u)
    mul!(y, operator, solver.u)
    return dot(solver.u, y)
end
