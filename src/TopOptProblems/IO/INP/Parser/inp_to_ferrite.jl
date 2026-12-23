function inpcelltype(::Type{CT}) where {CT}
    if CT === Triangle
        return "CPS3"
    elseif CT === QuadraticTriangle
        return "CPS6"
    elseif CT === Tetrahedron
        return "C3D4"
    elseif CT === QuadraticTetrahedron
        return "C3D10"
    elseif CT === Quadrilateral
        return "CPS4"
    elseif CT === SerendipityQuadraticQuadrilateral
        return "CPS8"
    elseif CT === Hexahedron
        return "C3D8"
    elseif CT === SerendipityQuadraticHexahedron
        return "C3D20"
    else
        return ""
    end
end

function import_inp(filepath_with_ext)
    problem = extract_inp(filepath_with_ext)
    return inp_to_ferrite(problem)
end

function inp_to_ferrite(problem::InpContent)
    _celltype = problem.celltype
    if _celltype == "CPS3"
        # Linear triangle
        celltype = Triangle
        dim = 2
    elseif _celltype == "CPS6"
        # Quadratic triangle
        celltype = QuadraticTriangle
        dim = 2
    elseif _celltype == "C3D4"
        # Linear tetrahedron
        celltype = Tetrahedron
        dim = 3
    elseif _celltype == "C3D10"
        # Quadratic tetrahedron
        celltype = QuadraticTetrahedron
        dim = 3
    elseif _celltype == "CPS4"
        # Linear quadrilateral
        celltype = Quadrilateral
        dim = 2
    elseif _celltype == "CPS8" || _celltype == "CPS8R"
        # Quadratic quadrilateral (8-node serendipity)
        celltype = SerendipityQuadraticQuadrilateral
        dim = 2
    elseif _celltype == "C3D8" || _celltype == "C3D8R"
        # Linear hexahedron
        celltype = Hexahedron
        dim = 3
    elseif _celltype == "C3D20" || _celltype == "C3D20R"
        # Quadratic hexahedron (20-node serendipity)
        celltype = SerendipityQuadraticHexahedron
        dim = 3
        #elseif _celltype == "C3D6"
        # Linear wedge
        #elseif _celltype == "C3D15"
        # Quadratic wedge
    else
        throw(ArgumentError("Unsupported cell type $_celltype."))
    end
    cells = celltype.(problem.cells)
    nodes = Node.(problem.node_coords)
    grid = Grid(cells, nodes)

    for k in keys(problem.cellsets)
        grid.cellsets[k] = Set(problem.cellsets[k])
    end
    for k in keys(problem.nodesets)
        grid.nodesets[k] = Set(problem.nodesets[k])
    end
    for k in keys(problem.facesets)
        grid.facetsets[k] = Set(FacetIndex.(problem.facesets[k]))
    end

    dh = DofHandler(grid)
    # Isoparametric
    field_interpolation = Ferrite.geometric_interpolation(celltype)
    add!(dh, :u, field_interpolation^dim)
    close!(dh)

    T = eltype(first(problem.node_coords))
    ch = ConstraintHandler(T, dh)
    for k in keys(problem.nodedbcs)
        vec = problem.nodedbcs[k]
        f(x, t) = [vec[i][2] for i in eachindex(vec)]
        components = [vec[i][1] for i in eachindex(vec)]
        dbc = Dirichlet(:u, getnodeset(grid, k), f, components)
        add!(ch, dbc)
    end
    close!(ch)
    update!(ch, zero(T))

    return ch
end
