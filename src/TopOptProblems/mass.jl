"""
    element_mass_matrices(problem::StiffnessTopOptProblem; density=1)

Compute consistent element mass matrices for a linear-elasticity problem, one
dense matrix per element:

    M_e[(a, i), (b, j)] = ∫_{Ω_e} density * N_a * N_b * δ_ij dΩ

where `N_a` are the scalar shape functions of the problem's displacement-field
interpolation and the local degrees of freedom use the same node-major,
dimension-minor ordering as the element stiffness matrices, `(a - 1) * dim + i`.
The scalar field interpolation and default quadrature order match
`make_Kes_and_fes`, so 2D and 3D linear and quadratic elements
(including the 20-node serendipity hexahedron) are supported.

`density` is a positive, finite scalar base mass density applied to every
element. The returned matrices are symmetric and positive definite for
positive `density`.

Inspired by openCFS's eigenfrequency optimization, where consistent mass
matrices pair with the elastic stiffness matrices in generalized eigenvalue
analysis.
"""
function element_mass_matrices(problem::StiffnessTopOptProblem; density=1)
    density isa Real || throw(
        ArgumentError(
            "element_mass_matrices: density must be a positive finite real number, got $(typeof(density)).",
        ),
    )
    isfinite(density) && density > 0 || throw(
        ArgumentError(
            "element_mass_matrices: density must be positive and finite; got $density."
        ),
    )

    T = float(promote_type(floattype(problem), typeof(density)))
    dens = convert(T, density)
    isfinite(dens) && dens > 0 || throw(
        ArgumentError(
            "element_mass_matrices: density must be positive and finite after conversion to $T; got $density.",
        ),
    )

    dim = getdim(problem)
    dh = getdh(problem)
    interpolation_space = _base_interpolation(dh.subdofhandlers[1].field_interpolations[1])
    refshape = Ferrite.getrefshape(interpolation_space)
    quadrature_rule = QuadratureRule{refshape}(_default_quad_order(problem))
    cellvalues = CellValues(quadrature_rule, interpolation_space, interpolation_space)

    n_basefuncs = getnbasefunctions(cellvalues)
    ndof_pc = dim * n_basefuncs
    nel = getncells(dh.grid)
    Mes = Vector{Matrix{T}}(undef, nel)
    Me_0 = Matrix{T}(undef, ndof_pc, ndof_pc)
    cell_cache = CellCache(dh, UpdateFlags(; dofs=false))

    for cell_idx in 1:nel
        fill!(Me_0, zero(T))
        reinit!(cell_cache, cell_idx)
        reinit!(cellvalues, cell_cache)
        for q_point in 1:getnquadpoints(cellvalues)
            dΩ = getdetJdV(cellvalues, q_point)
            for b in 1:n_basefuncs
                Nb = shape_value(cellvalues, q_point, b)
                col_offset = (b - 1) * dim
                for a in 1:b
                    Na = shape_value(cellvalues, q_point, a)
                    val = dens * Na * Nb * dΩ
                    row_offset = (a - 1) * dim
                    if a == b
                        for d2 in 1:dim
                            Me_0[row_offset + d2, col_offset + d2] += val
                        end
                    else
                        for d2 in 1:dim
                            Me_0[row_offset + d2, col_offset + d2] += val
                            Me_0[col_offset + d2, row_offset + d2] += val
                        end
                    end
                end
            end
        end
        Mes[cell_idx] = copy(Me_0)
    end
    return Mes
end
