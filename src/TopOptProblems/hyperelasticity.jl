"""
    AbstractHyperelasticModel

Abstract supertype for hyperelastic constitutive models used by
`NonlinearFEASolver`. A model defines the strain-energy density
`W(F)` for a deformation gradient `F`; the first Piola–Kirchhoff stress is
`P = ∂W/∂F` and the material tangent is `∂P/∂F`. Two-dimensional continuum
problems use the plane-strain embedding `F₃₃ = 1`.

The continuum models follow the finite-strain hyperelastic formulations in
[Bathe1996](@cite) and [Holzapfel2000](@cite). The 1D truss model uses the
St. Venant–Kirchhoff bar energy from [Bathe1996](@cite).
"""
abstract type AbstractHyperelasticModel end

"""Compressible St. Venant–Kirchhoff model with Lamé parameters `λ`, `μ`."""
struct StVenantKirchhoff{T} <: AbstractHyperelasticModel
    λ::T
    μ::T
    function StVenantKirchhoff{T}(λ, μ) where {T}
        λt = convert(T, λ)
        μt = convert(T, μ)
        isfinite(λt) && isfinite(μt) ||
            throw(ArgumentError("StVenantKirchhoff: λ and μ must be finite."))
        μt > zero(T) || throw(
            ArgumentError("StVenantKirchhoff: shear modulus μ must be positive; got $μ."),
        )
        3 * λt + 2 * μt > zero(T) || throw(
            ArgumentError(
                "StVenantKirchhoff: bulk modulus 3λ + 2μ must be positive; got λ=$λ, μ=$μ.",
            ),
        )
        return new{T}(λt, μt)
    end
end
"""
    StVenantKirchhoff(E, ν; planestress=false)
    StVenantKirchhoff(E, ν, Val(:Eν); planestress=false)

Construct a compressible St. Venant–Kirchhoff model from Young's modulus `E`
and Poisson's ratio `ν`. With `planestress=true` the Lamé parameter λ is the
plane-stress value `Eν/(1 - ν²)` used by the in-plane constitutive response;
otherwise the plane-strain/3D value `Eν/((1 + ν)(1 - 2ν))` is used. Explicit
Lamé parameters `(λ, μ)` can be supplied via the typed constructor
`StVenantKirchhoff{T}(λ, μ)`.
"""
function StVenantKirchhoff(E::Real, ν::Real; planestress::Bool=false)
    T = promote_type(typeof(float(E)), typeof(float(ν)))
    Et = convert(T, E)
    νt = convert(T, ν)
    isfinite(Et) && Et > zero(T) ||
        throw(ArgumentError("StVenantKirchhoff: E must be positive and finite; got $E."))
    isfinite(νt) && -one(T) < νt < convert(T, 0.5) ||
        throw(ArgumentError("StVenantKirchhoff: ν must satisfy -1 < ν < 0.5; got $ν."))
    μ = Et / (2 * (one(T) + νt))
    λ = if planestress
        Et * νt / (one(T) - νt^2)
    else
        Et * νt / ((one(T) + νt) * (one(T) - 2 * νt))
    end
    return StVenantKirchhoff{T}(λ, μ)
end
function StVenantKirchhoff(E::Real, ν::Real, ::Val{:Eν}; planestress::Bool=false)
    return StVenantKirchhoff(E, ν; planestress=planestress)
end
"""Compressible neo-Hookean model with shear modulus `μ` and bulk modulus `κ`."""
struct NeoHookean{T} <: AbstractHyperelasticModel
    μ::T
    κ::T
    function NeoHookean{T}(μ, κ) where {T}
        μt = convert(T, μ)
        κt = convert(T, κ)
        isfinite(μt) && μt > zero(T) || throw(
            ArgumentError(
                "NeoHookean: shear modulus μ must be positive and finite; got $μ."
            ),
        )
        isfinite(κt) && κt > zero(T) || throw(
            ArgumentError(
                "NeoHookean: bulk modulus κ must be positive and finite; got $κ."
            ),
        )
        return new{T}(μt, κt)
    end
end
function NeoHookean(μ::Real, κ::Real)
    T = promote_type(typeof(float(μ)), typeof(float(κ)))
    return NeoHookean{T}(μ, κ)
end

"""Compressible Mooney–Rivlin model with parameters `C₁₀`, `C₀₁`, `κ`."""
struct MooneyRivlin{T} <: AbstractHyperelasticModel
    C₁₀::T
    C₀₁::T
    κ::T
    function MooneyRivlin{T}(C₁₀, C₀₁, κ) where {T}
        c10 = convert(T, C₁₀)
        c01 = convert(T, C₀₁)
        κt = convert(T, κ)
        isfinite(c10) && isfinite(c01) && isfinite(κt) ||
            throw(ArgumentError("MooneyRivlin: C₁₀, C₀₁, and κ must be finite."))
        c10 >= zero(T) && c01 >= zero(T) && c10 + c01 > zero(T) || throw(
            ArgumentError(
                "MooneyRivlin: require C₁₀ >= 0, C₀₁ >= 0, and C₁₀ + C₀₁ > 0; got C₁₀=$C₁₀, C₀₁=$C₀₁.",
            ),
        )
        κt > zero(T) ||
            throw(ArgumentError("MooneyRivlin: bulk modulus κ must be positive; got $κ."))
        return new{T}(c10, c01, κt)
    end
end
function MooneyRivlin(C₁₀::Real, C₀₁::Real, κ::Real)
    T = promote_type(typeof(float(C₁₀)), typeof(float(C₀₁)), typeof(float(κ)))
    return MooneyRivlin{T}(C₁₀, C₀₁, κ)
end

"""Compressible Yeoh model with parameters `C₁₀`, `C₂₀`, `C₃₀`, `κ`."""
struct Yeoh{T} <: AbstractHyperelasticModel
    C₁₀::T
    C₂₀::T
    C₃₀::T
    κ::T
    function Yeoh{T}(C₁₀, C₂₀, C₃₀, κ) where {T}
        c10 = convert(T, C₁₀)
        c20 = convert(T, C₂₀)
        c30 = convert(T, C₃₀)
        κt = convert(T, κ)
        all(isfinite, (c10, c20, c30, κt)) ||
            throw(ArgumentError("Yeoh: C₁₀, C₂₀, C₃₀, and κ must be finite."))
        c10 > zero(T) || throw(ArgumentError("Yeoh: C₁₀ must be positive; got $C₁₀."))
        κt > zero(T) ||
            throw(ArgumentError("Yeoh: bulk modulus κ must be positive; got $κ."))
        return new{T}(c10, c20, c30, κt)
    end
end
function Yeoh(C₁₀::Real, C₂₀::Real, C₃₀::Real, κ::Real)
    T = promote_type(
        typeof(float(C₁₀)), typeof(float(C₂₀)), typeof(float(C₃₀)), typeof(float(κ))
    )
    return Yeoh{T}(C₁₀, C₂₀, C₃₀, κ)
end

"""Compressible five-term Arruda–Boyce model with `(μ, λₘ, κ)`."""
struct ArrudaBoyce{T} <: AbstractHyperelasticModel
    μ::T
    λₘ::T
    κ::T
    function ArrudaBoyce{T}(μ, λₘ, κ) where {T}
        μt = convert(T, μ)
        λmt = convert(T, λₘ)
        κt = convert(T, κ)
        isfinite(μt) && μt > zero(T) || throw(
            ArgumentError(
                "ArrudaBoyce: shear modulus μ must be positive and finite; got $μ."
            ),
        )
        isfinite(λmt) && λmt > zero(T) || throw(
            ArgumentError(
                "ArrudaBoyce: locking stretch λₘ must be positive and finite; got $λₘ."
            ),
        )
        isfinite(κt) && κt > zero(T) || throw(
            ArgumentError(
                "ArrudaBoyce: bulk modulus κ must be positive and finite; got $κ."
            ),
        )
        return new{T}(μt, λmt, κt)
    end
end
function ArrudaBoyce(μ::Real, λₘ::Real, κ::Real)
    T = promote_type(typeof(float(μ)), typeof(float(λₘ)), typeof(float(κ)))
    return ArrudaBoyce{T}(μ, λₘ, κ)
end

"""One-dimensional St. Venant–Kirchhoff truss material with modulus `E`."""
struct TrussStVenantKirchhoff{T} <: AbstractHyperelasticModel
    E::T
    function TrussStVenantKirchhoff{T}(E) where {T}
        Et = convert(T, E)
        isfinite(Et) && Et > zero(T) || throw(
            ArgumentError("TrussStVenantKirchhoff: E must be positive and finite; got $E."),
        )
        return new{T}(Et)
    end
end
function TrussStVenantKirchhoff(E::Real)
    return TrussStVenantKirchhoff{typeof(float(E))}(E)
end

function _det3(F)
    # Explicit cofactor expansion avoids LinearAlgebra.det's triangular shortcut:
    # for Dual numbers, zero off-diagonal primal values with nonzero partials
    # compare equal to zero and would otherwise drop derivative terms.
    return F[1, 1] * (F[2, 2] * F[3, 3] - F[2, 3] * F[3, 2]) -
           F[1, 2] * (F[2, 1] * F[3, 3] - F[2, 3] * F[3, 1]) +
           F[1, 3] * (F[2, 1] * F[3, 2] - F[2, 2] * F[3, 1])
end

function _embed_F(F::AbstractMatrix)
    dim = size(F, 1)
    size(F, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F))."))
    T = float(eltype(F))
    if dim == 3
        F3 = Matrix{T}(F)
    elseif dim == 2
        F3 = [
            T(F[1, 1]) T(F[1, 2]) zero(T)
            T(F[2, 1]) T(F[2, 2]) zero(T)
            zero(T) zero(T) one(T)
        ]
    else
        throw(
            ArgumentError(
                "Hyperelastic models support 2D plane strain and 3D deformation gradients; got dim=$dim.",
            ),
        )
    end
    J = _det3(F3)
    isfinite(J) && J > zero(J) ||
        throw(ArgumentError("Hyperelastic model requires det(F) > 0; got $J."))
    return F3
end

"""
    strain_energy_density(model, F)

Evaluate the strain-energy density `W(F)` of a hyperelastic model at a square
2D plane-strain or 3D deformation gradient `F` with `det(F) > 0`. For the 1D
truss model `TrussStVenantKirchhoff`, the second argument is the scalar bar
stretch `λ`.

The continuum models use the standard compressible forms of St. Venant–Kirchhoff,
neo-Hookean, Mooney–Rivlin, Yeoh, and five-term Arruda–Boyce energies
[@Bathe1996; @Holzapfel2000]; two-dimensional problems use the plane-strain
embedding `F₃₃ = 1`.
"""
function strain_energy_density(model::StVenantKirchhoff, F::AbstractMatrix)
    F3 = _embed_F(F)
    C = transpose(F3) * F3
    E = (C - Matrix{eltype(F3)}(I, 3, 3)) / 2
    return model.λ / 2 * tr(E)^2 + model.μ * tr(E * E)
end
# Compute J, J^(-2/3), and J^(-4/3) using exp/log rather than `^`. The
# generic Dual power rule tests `iszero(partials(x))`, which can discard the
# second derivative of an objective function where the first derivative is zero;
# exp/log compose correctly under nested automatic differentiation.
function _volume_invariants(F3)
    J = _det3(F3)
    Jm23 = exp((-2 / 3) * log(J))
    return J, Jm23, Jm23 * Jm23
end

function strain_energy_density(model::NeoHookean, F::AbstractMatrix)
    F3 = _embed_F(F)
    C = transpose(F3) * F3
    J, Jm23, _ = _volume_invariants(F3)
    I1bar = tr(C) * Jm23
    return model.μ / 2 * (I1bar - 3) + model.κ / 2 * (J - 1)^2
end
function strain_energy_density(model::MooneyRivlin, F::AbstractMatrix)
    F3 = _embed_F(F)
    C = transpose(F3) * F3
    J, Jm23, Jm43 = _volume_invariants(F3)
    I1bar = tr(C) * Jm23
    I2bar = 0.5 * (I1bar * I1bar - tr(C * C) * Jm43)
    return model.C₁₀ * (I1bar - 3) + model.C₀₁ * (I2bar - 3) + model.κ / 2 * (J - 1)^2
end
function strain_energy_density(model::Yeoh, F::AbstractMatrix)
    F3 = _embed_F(F)
    C = transpose(F3) * F3
    J, Jm23, _ = _volume_invariants(F3)
    I1bar = tr(C) * Jm23
    J1 = I1bar - 3
    return model.C₁₀ * J1 +
           model.C₂₀ * J1 * J1 +
           model.C₃₀ * J1 * J1 * J1 +
           model.κ / 2 * (J - 1)^2
end
function strain_energy_density(model::ArrudaBoyce, F::AbstractMatrix)
    F3 = _embed_F(F)
    C = transpose(F3) * F3
    J, Jm23, _ = _volume_invariants(F3)
    I1 = tr(C) * Jm23
    I1_2 = I1 * I1
    I1_3 = I1_2 * I1
    I1_4 = I1_2 * I1_2
    I1_5 = I1_4 * I1
    μ = model.μ
    λm2 = model.λₘ * model.λₘ
    # Five-term Arruda–Boyce series with explicit products (see eq. (27) of
    # Arruda and Boyce, 1993); this avoids nested-AD power-rule shortcuts.
    stretch_term =
        μ / 2 * (I1 - 3) +
        μ / 20 / λm2 * (I1_2 - 9) +
        μ * 11 / 1050 / (λm2 * λm2) * (I1_3 - 27) +
        μ * 19 / 7000 / (λm2 * λm2 * λm2) * (I1_4 - 81) +
        μ * 519 / 673750 / (λm2 * λm2 * λm2 * λm2) * (I1_5 - 243)
    return stretch_term + model.κ / 2 * (J - 1)^2
end
function strain_energy_density(model::TrussStVenantKirchhoff, λ)
    isfinite(λ) && λ > 0 || throw(
        ArgumentError(
            "TrussStVenantKirchhoff: stretch λ must be positive and finite; got $λ."
        ),
    )
    return model.E / 2 * ((λ^2 - one(λ)) / 2)^2
end

function _hyperelastic_derivatives(model::AbstractHyperelasticModel, F::AbstractMatrix)
    dim = size(F, 1)
    size(F, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F))."))
    T = float(eltype(F))
    v = vec(Matrix{T}(F))
    W = v -> strain_energy_density(model, reshape(v, dim, dim))
    P = ForwardDiff.gradient(W, v)
    A = ForwardDiff.hessian(W, v)
    return reshape(P, dim, dim), A
end

"""
    first_piola_stress(model, F)

Return the first Piola–Kirchhoff stress `P = ∂W/∂F` for a deformation
gradient `F` (2D plane strain or 3D). Throws an `ArgumentError` when
`det(F) <= 0` or the input is not a square 2D/3D matrix.

For a compressible St. Venant–Kirchhoff model this is
`P = F (λ tr(E) I + 2μ E)` with Green–Lagrange strain
`E = (FᵀF - I)/2`; see [Bathe1996](@cite) §6.5 and [Holzapfel2000](@cite).
"""
function first_piola_stress(model::AbstractHyperelasticModel, F::AbstractMatrix)
    P, _ = _hyperelastic_derivatives(model, F)
    return P
end

"""
    material_tangent(model, F)

Return the material tangent `∂P/∂F` as a `dim² × dim²` matrix. Component
`(c, i), (d, j)` is `∂P[c, i]/∂F[d, j]`, using column-major flattening of `F`
and `P`. The tangent is symmetric in this ordering for the hyperelastic models
here because it is the Hessian of `W(F)`.
"""
function material_tangent(model::AbstractHyperelasticModel, F::AbstractMatrix)
    _, A = _hyperelastic_derivatives(model, F)
    return A
end

"""
    truss_axial_force_scalar(model, λ)

Return the axial first Piola stress (internal force per reference area) of a
one-dimensional truss material at stretch `λ`. For
`TrussStVenantKirchhoff(E)`, the bar energy is
`W(λ) = E/2 ((λ² - 1)/2)²` and `∂W/∂λ = E λ(λ² - 1)/2`; compare the
St. Venant–Kirchhoff bar in [Bathe1996](@cite) and the finite-deformation
truss formulation in [BrunsTortorelli2001](@cite).
"""
function truss_axial_force_scalar(model::TrussStVenantKirchhoff, λ)
    isfinite(λ) && λ > zero(λ) || throw(
        ArgumentError(
            "TrussStVenantKirchhoff: stretch λ must be positive and finite; got $λ."
        ),
    )
    return model.E / 2 * λ * (λ^2 - one(λ))
end
"""
    truss_axial_tangent_scalar(model, λ)

Return `∂²W/∂λ²`, the scalar material tangent of a one-dimensional truss
material at stretch `λ`. For `TrussStVenantKirchhoff(E)` this is
`E (3λ² - 1)/2`.
"""
function truss_axial_tangent_scalar(model::TrussStVenantKirchhoff, λ)
    isfinite(λ) && λ > zero(λ) || throw(
        ArgumentError(
            "TrussStVenantKirchhoff: stretch λ must be positive and finite; got $λ."
        ),
    )
    return model.E / 2 * (3 * λ^2 - one(λ))
end
function truss_axial_force_scalar(model::AbstractHyperelasticModel, λ)
    isfinite(λ) && λ > zero(λ) || throw(
        ArgumentError(
            "truss_axial_force_scalar: stretch λ must be positive and finite; got $λ."
        ),
    )
    # Generic 1D restriction: evaluate W on the uniaxial embedding diag(λ, 1, 1).
    return ForwardDiff.derivative(λt -> begin
        F = Matrix{typeof(λt)}(I, 3, 3)
        F[1, 1] = λt
        strain_energy_density(model, F)
    end, λ)
end
function truss_axial_tangent_scalar(model::AbstractHyperelasticModel, λ)
    isfinite(λ) && λ > zero(λ) || throw(
        ArgumentError(
            "truss_axial_tangent_scalar: stretch λ must be positive and finite; got $λ."
        ),
    )
    return ForwardDiff.derivative(λt -> truss_axial_force_scalar(model, λt), λ)
end
