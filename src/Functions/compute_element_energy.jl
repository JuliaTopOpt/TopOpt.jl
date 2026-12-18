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
    cell_energy::Vector{T}, grad, cell_dofs, Kes, u, x, penalty, xmin, fes=nothing
) where {T}
    obj = zero(T)
    grad .= 0
    @inbounds for i in axes(cell_dofs, 2)
        cell_energy[i] = zero(T)
        Ke = rawmatrix(Kes[i])
        for w in axes(Ke, 2)
            for v in axes(Ke, 1)
                cell_energy[i] += u[cell_dofs[v, i]] * Ke[v, w] * u[cell_dofs[w, i]]
            end
        end

        load_energy = zero(T)
        if fes !== nothing
            fe = fes[i]
            for a in axes(fe, 1)
                load_energy += fe[a] * u[cell_dofs[a, i]]
            end
        end
        ρe, dρe = get_ρ_dρ(x[i], penalty, xmin)
        grad[i] = dρe * (2 * load_energy - cell_energy[i])
        obj += ρe * cell_energy[i]
    end

    return obj
end

export compute_element_energy
