"""
    _element_bilinear_energy(Ke, cell_dofs, i, u1, u2)

Local scalar bilinear form `u1_eᵀ Ke u2_e` for cell `i`, accumulating only the
upper triangle and using symmetry of the element stiffness matrix.
"""
function _element_bilinear_energy(Ke, cell_dofs, i, u1, u2)
    T = promote_type(eltype(Ke), eltype(u1), eltype(u2))
    s = zero(T)
    for w in axes(Ke, 2)
        dw = cell_dofs[w, i]
        u2w = u2[dw]
        u1w = u1[dw]
        s += Ke[w, w] * u1w * u2w
        for v in axes(Ke, 1)
            v < w || continue
            dv = cell_dofs[v, i]
            s += Ke[v, w] * (u1[dv] * u2w + u1w * u2[dv])
        end
    end
    return s
end

"""
    compute_element_energy(cell_energy, grad, cell_dofs, Kes, u, x, penalty, xmin, fes=nothing)

Shared kernel for computing element energy (compliance/thermal compliance).

Computes: J = Σ ρ_e * u_e^T Ke u_e
where ρ_e is the penalized density and u_e^T Ke u_e is the element energy.

When element loads `fes` are supplied (penalized body forces, with base load
vector `f_e` scaled by ρ_e in assembly), the compliance gradient includes the
load-dependence term:

    dJ/dx_e = dρ_e/dx_e * (2 f_eᵀ u_e - u_eᵀ Ke u_e)

Otherwise `f_e = 0` and this reduces to `-dρ_e/dx_e * u_eᵀ Ke u_e`.

Note: x is the full density vector (after projection if using FixedElementProjectorFun).
Black/white elements are handled by the projector - this function receives the
already-projected densities.
"""
function compute_element_energy(
    cell_energy::AbstractVector{T}, grad, cell_dofs, Kes, u, x, penalty, xmin, fes=nothing
) where {T}
    obj = zero(T)
    has_body_force = fes !== nothing
    for i in axes(cell_dofs, 2)
        Ke = rawmatrix(Kes[i])
        energy = convert(T, _element_bilinear_energy(Ke, cell_dofs, i, u, u))
        load_energy = zero(T)
        if has_body_force
            fe = fes[i]
            for a in axes(fe, 1)
                load_energy += fe[a] * u[cell_dofs[a, i]]
            end
        end
        ρe, dρe = get_ρ_dρ(x[i], penalty, xmin)
        cell_energy[i] = energy
        grad[i] = dρe * (2 * load_energy - energy)
        obj += convert(T, ρe) * energy
    end

    return obj
end

export compute_element_energy
