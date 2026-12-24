"""
    StrainEnergyInterpolation(; beta=500, eta=0.01)

Parameters for the strain-energy interpolation scheme of Wang, Lazarov, Sigmund
and Jensen (2014) in [`NonlinearFEASolver`](@ref). Low-density elements are
switched from the finite-strain energy `W_NL` to the infinitesimal-strain energy
`W_L` through the smooth threshold function

    γ_e = T_{β,η}(ρ_e),
    T_{β,η}(s) = (tanh(β η) + tanh(β (s - η))) /
                 (tanh(β η) + tanh(β (1 - η))),

where `ρ_e` is the SIMP density factor entering the element stiffness and
`T_{β,η}` maps `0` to `0` and `1` to `1` with transition parameter `η`. The
interpolated element energy and response are

    W_e(u) = f(ρ_e) [W_NL(γ_e u) - W_L(γ_e u) + W_L(u)],
    r_e(u) = f(ρ_e) [γ_e r_NL(γ_e u) + (1 - γ_e^2) r_L(u)],
    k_e(u) = f(ρ_e) [γ_e^2 k_NL(γ_e u) + (1 - γ_e^2) k_L].

A large `beta` with a small `eta` keeps void elements in the linear regime and
solid elements in the finite-strain regime while remaining smooth for design
sensitivities.
"""
struct StrainEnergyInterpolation{T<:Real}
    beta::T
    eta::T
end

function StrainEnergyInterpolation(; beta::Real=500, eta::Real=0.01)
    isfinite(beta) && beta > zero(beta) || throw(
        ArgumentError(
            "StrainEnergyInterpolation: beta must be positive and finite; got $beta."
        ),
    )
    isfinite(eta) && zero(eta) < eta < one(eta) || throw(
        ArgumentError(
            "StrainEnergyInterpolation: eta must lie strictly between 0 and 1; got $eta.",
        ),
    )
    T = promote_type(typeof(float(beta)), typeof(float(eta)))
    return StrainEnergyInterpolation{T}(convert(T, beta), convert(T, eta))
end

function _normalize_strain_energy_interpolation(sei, ::Type{T}) where {T}
    (sei === nothing || sei === false) && return nothing
    if sei === true
        return StrainEnergyInterpolation(; beta=500, eta=0.01)
    elseif sei isa StrainEnergyInterpolation
        return StrainEnergyInterpolation(;
            beta=convert(T, sei.beta), eta=convert(T, sei.eta)
        )
    elseif sei isa NamedTuple
        (:beta in keys(sei)) && (:eta in keys(sei)) || throw(
            ArgumentError(
                "StrainEnergyInterpolation NamedTuple must have fields beta and eta; got $(keys(sei)).",
            ),
        )
        return StrainEnergyInterpolation(;
            beta=convert(T, sei.beta), eta=convert(T, sei.eta)
        )
    else
        throw(
            ArgumentError(
                "NonlinearFEASolver: strain_energy_interpolation must be false, true, a StrainEnergyInterpolation, or a (beta, eta) NamedTuple; got $(typeof(sei)).",
            ),
        )
    end
end

function _strain_energy_switch(s, sei::StrainEnergyInterpolation)
    b = sei.beta
    eta = sei.eta
    tb = tanh(b * eta)
    th = tanh(b * (s - eta))
    denom = tb + tanh(b * (one(s) - eta))
    γ = (tb + th) / denom
    dγ = b * (one(th) - th * th) / denom
    return γ, dγ
end
