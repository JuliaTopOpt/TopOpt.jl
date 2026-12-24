"""
    J2DeformationPlasticity(E, ν, yield_stress; hardening_modulus=0)
    J2DeformationPlasticity(; E, ν, yield_stress, hardening_modulus=0)

Path-independent J2 deformation-theory plasticity model for continuum
`NonlinearFEASolver` analyses. The energy is

    W(E) = K/2 (tr E)^2 + φ(r),

where `E = (FᵀF - I)/2` is the Green–Lagrange strain, `r = sqrt(2/3 e:e)` is
the equivalent deviatoric strain, `G = E/(2(1+ν))`, `K = E/(3(1-2ν))`, and the
equivalent stress curve is bilinear:

    σ_eq(r) = 3G r                                  for r <= σ_y/(3G),
    σ_eq(r) = σ_y + H (r - σ_y/(3G))                otherwise.

Here `H = hardening_modulus` is the post-yield slope `dσ_eq/dr`; the initial
elastic slope is `3G` (`E` for incompressible `ν = 1/2`). In the small-strain
elastic limit this reproduces isotropic linear elasticity with Young's modulus
`E` and Poisson's ratio `ν`; in the large-yield limit it reduces to
`StVenantKirchhoff(E, ν)`.

This is a total-strain deformation-theory model: it is applicable to monotonic
or proportional loading and has a potential, so `first_piola_stress`,
`material_tangent`, stress measures, and the NAND/SAND adjoints remain
consistent. It does not track an irreversible plastic strain history,
unloading hysteresis, or cyclic response; use a stateful incremental
elastoplastic solver for those loading paths.
"""
struct J2DeformationPlasticity{T<:Real} <: AbstractHyperelasticModel
    G::T
    K::T
    yield_stress::T
    hardening_modulus::T
end

function J2DeformationPlasticity(
    E::Real, ν::Real, yield_stress::Real; hardening_modulus::Real=0.0
)
    T = promote_type(
        typeof(float(E)),
        typeof(float(ν)),
        typeof(float(yield_stress)),
        typeof(float(hardening_modulus)),
    )
    Et = convert(T, E)
    νt = convert(T, ν)
    syt = convert(T, yield_stress)
    Ht = convert(T, hardening_modulus)
    isfinite(Et) && Et > zero(T) || throw(
        ArgumentError("J2DeformationPlasticity: E must be positive and finite; got $E.")
    )
    isfinite(νt) && -one(T) < νt < convert(T, 0.5) || throw(
        ArgumentError("J2DeformationPlasticity: ν must satisfy -1 < ν < 0.5; got $ν.")
    )
    isfinite(syt) && syt > zero(T) || throw(
        ArgumentError(
            "J2DeformationPlasticity: yield_stress must be positive and finite; got $yield_stress.",
        ),
    )
    isfinite(Ht) && Ht >= zero(T) || throw(
        ArgumentError(
            "J2DeformationPlasticity: hardening_modulus must be nonnegative and finite; got $hardening_modulus.",
        ),
    )
    Gt = Et / (2 * (one(T) + νt))
    Kt = Et / (3 * (one(T) - 2 * νt))
    return J2DeformationPlasticity{T}(Gt, Kt, syt, Ht)
end

function J2DeformationPlasticity(;
    E::Real, ν::Real, yield_stress::Real, hardening_modulus::Real=0.0
)
    return J2DeformationPlasticity(E, ν, yield_stress; hardening_modulus)
end

function _j2_equivalent_curve(model::J2DeformationPlasticity{T}, r) where {T}
    G = model.G
    sy = model.yield_stress
    H = model.hardening_modulus
    ry = sy / (3 * G)
    if r <= ry
        σeq = 3 * G * r
        σp = 3 * G
        Wdev = (3 * G / 2) * r^2
    else
        dr = r - ry
        σeq = sy + H * dr
        σp = H
        Wdev = (3 * G / 2) * ry^2 + sy * dr + (H / 2) * dr^2
    end
    return σeq, σp, Wdev, ry
end

function _j2_response(model::J2DeformationPlasticity, F::AbstractMatrix)
    dim = size(F, 1)
    size(F, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F))."))
    dim in (2, 3) || throw(
        ArgumentError(
            "J2DeformationPlasticity supports 2D plane strain and 3D deformation gradients; got dim=$dim.",
        ),
    )
    F3 = _embed_F(F)
    T = float(eltype(F3))
    I3 = Matrix{T}(I, 3, 3)
    C = transpose(F3) * F3
    E = (C - I3) / 2
    trE = tr(E)
    Edev = E - (trE / 3) * I3
    q2 = zero(T)
    for j in 1:3, i in 1:3
        q2 += Edev[i, j] * Edev[i, j]
    end
    r = sqrt((T(2) / T(3)) * q2)
    G = convert(T, model.G)
    K = convert(T, model.K)
    σeq, σp, Wdev, ry = _j2_equivalent_curve(model, r)
    W = (K / 2) * trE^2 + Wdev
    f = 2 * G
    coef = zero(T)
    if r > ry
        f = (T(2) / T(3)) * σeq / r
        coef = (T(4) / T(9)) * (σp * r - σeq) / (r^3)
    end
    S = K * trE * I3 + f * Edev
    P3 = F3 * S
    A3 = zeros(T, 9, 9)
    δ(i, j) = i == j ? one(T) : zero(T)
    for J in 1:3, i in 1:3, L in 1:3, k in 1:3
        acc = i == k ? S[J, L] : zero(T)
        for Ac in 1:3, M in 1:3
            δAJ = δ(Ac, J)
            δLM = δ(L, M)
            Cijkl =
                K * δAJ * δLM +
                f * ((δ(Ac, L) * δ(J, M) + δ(Ac, M) * δ(J, L)) / 2 - δAJ * δLM / 3) +
                coef * Edev[Ac, J] * Edev[L, M]
            acc += F3[i, Ac] * Cijkl * F3[k, M]
        end
        A3[i + 3 * (J - 1), k + 3 * (L - 1)] = acc
    end
    if dim == 3
        return W, P3, A3
    end
    inds = [1, 2, 4, 5]
    return W, P3[1:2, 1:2], A3[inds, inds]
end

function strain_energy_density(model::J2DeformationPlasticity, F::AbstractMatrix)
    W, _, _ = _j2_response(model, F)
    return W
end

function _hyperelastic_derivatives(model::J2DeformationPlasticity, F::AbstractMatrix)
    _, P, A = _j2_response(model, F)
    return P, A
end

"""
    HyperelasticDamage(model; critical_energy, max_damage=0.99)

Potential-based continuum damage wrapper around a continuum
`AbstractHyperelasticModel`. The base strain energy `W₀(F)` degrades through

    d(W₀) = max_damage * (1 - exp(-W₀ / critical_energy)),
    W(F) = ∫₀^{W₀(F)} (1 - d(W)) dW
         = (1 - max_damage) W₀
           + max_damage * critical_energy * (1 - exp(-W₀/critical_energy)),

for `W₀ > 0` and `W = W₀` for `W₀ <= 0`. The effective stress and tangent are

    P = (1 - d) P₀,
    A = (1 - d) A₀ - d'(W₀) (P₀ ⊗ P₀),

so the tangent includes the damage-softening rank-one term and remains the
Hessian of the effective energy. `critical_energy` must be positive and
`0 < max_damage < 1`.

This is a path-independent, total-strain damage potential. It does not track
irreversible damage history, unloading, or fracture localization; it is
intended for monotonic nonlinear-material topology optimization and as a
building block for stateful damage models. For 2D plane stress, apply
`PlaneStressHyperelastic` outside the damage wrapper.
"""
struct HyperelasticDamage{M<:AbstractHyperelasticModel,T<:Real} <: AbstractHyperelasticModel
    model::M
    critical_energy::T
    max_damage::T
    function HyperelasticDamage(
        model::M, critical_energy::Real, max_damage::Real
    ) where {M<:AbstractHyperelasticModel}
        model isa TrussStVenantKirchhoff && throw(
            ArgumentError(
                "HyperelasticDamage: a continuum or continuum-embeddable base model is required; TrussStVenantKirchhoff is a scalar 1D energy only.",
            ),
        )
        model isa PlaneStressHyperelastic && throw(
            ArgumentError(
                "HyperelasticDamage: wrap PlaneStressHyperelastic around the damaged model instead of wrapping a plane-stress model in damage.",
            ),
        )
        T = promote_type(typeof(float(critical_energy)), typeof(float(max_damage)))
        ce = convert(T, critical_energy)
        md = convert(T, max_damage)
        isfinite(ce) && ce > zero(T) || throw(
            ArgumentError(
                "HyperelasticDamage: critical_energy must be positive and finite; got $critical_energy.",
            ),
        )
        isfinite(md) && zero(T) < md < one(T) || throw(
            ArgumentError(
                "HyperelasticDamage: max_damage must lie strictly between 0 and 1; got $max_damage.",
            ),
        )
        return new{M,T}(model, ce, md)
    end
end

function HyperelasticDamage(
    model::AbstractHyperelasticModel; critical_energy::Real, max_damage::Real=0.99
)
    return HyperelasticDamage(model, critical_energy, max_damage)
end
function HyperelasticDamage(
    model::AbstractHyperelasticModel, critical_energy::Real; max_damage::Real=0.99
)
    return HyperelasticDamage(model, critical_energy, max_damage)
end

function _damage_energy_factors(model::HyperelasticDamage, W0)
    T = float(
        promote_type(typeof(W0), typeof(model.critical_energy), typeof(model.max_damage))
    )
    W = convert(T, W0)
    W <= zero(T) && return W, one(T), zero(T)
    ce = convert(T, model.critical_energy)
    md = convert(T, model.max_damage)
    expo = exp(-W / ce)
    f = (one(T) - md) + md * expo
    dprime = (md / ce) * expo
    Weff = (one(T) - md) * W + md * ce * (one(T) - expo)
    return Weff, f, dprime
end

function strain_energy_density(model::HyperelasticDamage, F::AbstractMatrix)
    W0 = strain_energy_density(model.model, F)
    Weff, _, _ = _damage_energy_factors(model, W0)
    return Weff
end

function _hyperelastic_derivatives(model::HyperelasticDamage, F::AbstractMatrix)
    P0, A0 = _hyperelastic_derivatives(model.model, F)
    W0 = strain_energy_density(model.model, F)
    _, f, dprime = _damage_energy_factors(model, W0)
    T = float(promote_type(eltype(P0), eltype(A0), typeof(f), typeof(dprime)))
    P = convert(T, f) .* P0
    pvec = vec(Matrix{T}(P0))
    A = convert(T, f) .* A0 .- convert(T, dprime) .* (pvec * transpose(pvec))
    return P, A
end
