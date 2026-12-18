module VTK

using ...TopOptProblems:
    TopOptProblems, StiffnessTopOptProblem, HeatTransferTopOptProblem, Ferrite
using WriteVTK

export save_mesh

"""
    save_mesh(filename, problem)
    save_mesh(filename, problem, topology)
    save_mesh(filename, problem, solver_or_result)
    save_mesh(filename, algorithm)

Save the design topology as a VTK (.vtu) mesh file for visualization in
ParaView or similar. `topology` is the density vector (cells with density
≥ 0.5 are written). The three-argument form also accepts a solver (using its
`vars`), an optimization result (using its `minimizer`), or a BESO/GESO
algorithm (using its `result.topology` and attached problem). Returns the list
of written file paths.
"""
function save_mesh(
    filename::AbstractString,
    problem::Union{StiffnessTopOptProblem,HeatTransferTopOptProblem},
)
    T = TopOptProblems.floattype(problem)
    topology = ones(T, Ferrite.getncells(TopOptProblems.getdh(problem).grid))
    return _save_mesh_vector(filename, problem, topology)
end
function save_mesh(
    filename::AbstractString,
    problem::Union{StiffnessTopOptProblem,HeatTransferTopOptProblem},
    obj,
)
    vars = if obj isa AbstractVector
        obj
    elseif hasproperty(obj, :vars) && getproperty(obj, :vars) isa AbstractVector
        getproperty(obj, :vars)
    elseif hasproperty(obj, :minimizer) && getproperty(obj, :minimizer) isa AbstractVector
        getproperty(obj, :minimizer)
    elseif hasproperty(obj, :topology) && getproperty(obj, :topology) isa AbstractVector
        getproperty(obj, :topology)
    else
        throw(
            ArgumentError(
                "save_mesh: cannot extract a density vector from $(typeof(obj)); pass a density vector, a solver with `.vars`, or an optimization result with `.minimizer`/`.topology`.",
            ),
        )
    end
    return _save_mesh_vector(filename, problem, vars)
end
function save_mesh(filename::AbstractString, alg)
    if hasproperty(alg, :problem) && hasproperty(alg, :vars)
        problem = getproperty(alg, :problem)
        vars = getproperty(alg, :vars)
        if problem isa Union{StiffnessTopOptProblem,HeatTransferTopOptProblem} &&
            vars isa AbstractVector
            return _save_mesh_vector(filename, problem, vars)
        end
    end
    if hasproperty(alg, :comp) && hasproperty(alg, :result)
        comp = getproperty(alg, :comp)
        result = getproperty(alg, :result)
        if hasproperty(comp, :solver)
            solver = getproperty(comp, :solver)
            if hasproperty(solver, :problem)
                problem = getproperty(solver, :problem)
                vars = if hasproperty(result, :topology)
                    getproperty(result, :topology)
                elseif hasproperty(alg, :topology)
                    getproperty(alg, :topology)
                else
                    nothing
                end
                if problem isa Union{StiffnessTopOptProblem,HeatTransferTopOptProblem} &&
                    vars isa AbstractVector
                    return _save_mesh_vector(filename, problem, vars)
                end
            end
        end
    end
    return throw(
        ArgumentError(
            "save_mesh: unsupported object of type $(typeof(alg)); pass save_mesh(filename, problem, topology), save_mesh(filename, problem, solver_or_result), or a BESO/GESO algorithm with an attached solver and result.",
        ),
    )
end
function _save_mesh_vector(
    filename::AbstractString,
    problem::Union{StiffnessTopOptProblem,HeatTransferTopOptProblem},
    vars::AbstractVector,
)
    vtkfile = WriteVTK.vtk_grid(filename, problem, vars)
    return WriteVTK.vtk_save(vtkfile)
end
function WriteVTK.vtk_grid(
    filename::AbstractString,
    problem::Union{StiffnessTopOptProblem{dim,T},HeatTransferTopOptProblem{dim,T}},
    ρ::AbstractVector,
) where {dim,T}
    grid = problem.ch.dh.grid
    nel = length(TopOptProblems.getdh(problem).grid.cells)

    # ρ should be a full density vector (length = nel)
    length(ρ) == nel || throw(
        ArgumentError(
            "Density vector ρ must have length equal to number of cells ($nel); got $(length(ρ)).",
        ),
    )

    celltype = Ferrite.cell_to_vtkcell(Ferrite.getcelltype(grid))
    cls = WriteVTK.MeshCell[]
    sizehint!(cls, nel)
    kept_density = T[]
    sizehint!(kept_density, nel)
    for (i, cell) in enumerate(Ferrite.CellIterator(grid))
        if ρ[i] >= 0.5
            push!(cls, WriteVTK.MeshCell(celltype, copy(Ferrite.getnodes(cell))))
            push!(kept_density, convert(T, ρ[i]))
        end
    end
    nnodes = Ferrite.getnnodes(grid)
    coords = Matrix{T}(undef, dim, nnodes)
    for (nodeidx, node) in enumerate(Ferrite.getnodes(grid))
        for d in 1:dim
            coords[d, nodeidx] = node.x[d]
        end
    end
    vtkfile = vtk_grid(filename, coords, cls)
    if !isempty(kept_density)
        WriteVTK.vtk_cell_data(vtkfile, kept_density, "density")
    end
    return vtkfile
end

"""
    save_mesh(filename, problem::HeatTransferTopOptProblem, vars, temperature)

Save the design topology and the nodal `temperature` field (e.g. from
`TemperatureFun`) as a VTK (.vtu) mesh file.
"""
function save_mesh(
    filename::AbstractString,
    problem::HeatTransferTopOptProblem,
    vars::AbstractVector,
    temperature::AbstractVector,
)
    vtkfile = WriteVTK.vtk_grid(filename, problem, vars, temperature)
    return WriteVTK.vtk_save(vtkfile)
end

function WriteVTK.vtk_grid(
    filename::AbstractString,
    problem::HeatTransferTopOptProblem{dim,T},
    ρ::AbstractVector,
    temperature::AbstractVector,
) where {dim,T}
    grid = problem.ch.dh.grid
    nnodes = Ferrite.getnnodes(grid)
    length(temperature) == nnodes || throw(
        DimensionMismatch(
            "Temperature vector must have length equal to number of nodes ($nnodes), got $(length(temperature))",
        ),
    )
    vtkfile = WriteVTK.vtk_grid(filename, problem, ρ)
    WriteVTK.vtk_point_data(vtkfile, temperature, "temperature")
    return vtkfile
end

end
