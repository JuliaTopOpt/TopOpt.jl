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

"""
    PlaneStressHyperelastic(model)

Wrap a 3D continuum hyperelastic model for finite-strain plane stress.

For a 2D in-plane deformation gradient `F₂`, the thickness stretch `λ₃` is
determined by `P₃₃(F₂, λ₃) = 0`. The returned in-plane first Piola stress is
`P₂(F₂) = P₃(F₂, λ₃)`, and the in-plane material tangent is the Schur
complement

    A₂ = A₂₂ - A₂₃ A₃₃⁻¹ A₃₂

of the 3D tangent with respect to `λ₃`. The underlying model should be a
3D/plane-strain continuum model; truss models and nested plane-stress wrappers
are rejected.
"""
struct PlaneStressHyperelastic{M<:AbstractHyperelasticModel} <: AbstractHyperelasticModel
    model::M
    function PlaneStressHyperelastic(model::M) where {M<:AbstractHyperelasticModel}
        model isa TrussStVenantKirchhoff && throw(
            ArgumentError(
                "PlaneStressHyperelastic requires a continuum hyperelastic model, not a truss model.",
            ),
        )
        model isa PlaneStressHyperelastic && throw(
            ArgumentError(
                "PlaneStressHyperelastic cannot wrap another plane-stress model."
            ),
        )
        return new{M}(model)
    end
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

function _inv3(A::AbstractMatrix)
    a, b, c = A[1, 1], A[1, 2], A[1, 3]
    d, e, f = A[2, 1], A[2, 2], A[2, 3]
    g, h, i = A[3, 1], A[3, 2], A[3, 3]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    T = eltype(A)
    return Matrix{T}(
        [
            (e * i - f * h) (c * h - b * i) (b * f - c * e)
            (f * g - d * i) (a * i - c * g) (c * d - a * f)
            (d * h - e * g) (b * g - a * h) (a * e - b * d)
        ],
    ) ./ det
end

function _stvk_derivatives(model::StVenantKirchhoff, F3)
    T = eltype(F3)
    C = transpose(F3) * F3
    E = (C - Matrix{T}(I, 3, 3)) / 2
    trE = tr(E)
    S = model.λ * trE * Matrix{T}(I, 3, 3) + 2 * model.μ * E
    B = F3 * transpose(F3)
    P = F3 * S
    A = Matrix{T}(undef, 9, 9)
    for J in 1:3, i in 1:3, L in 1:3, k in 1:3
        val =
            (i == k ? S[J, L] : zero(T)) +
            model.λ * F3[i, J] * F3[k, L] +
            model.μ * ((J == L ? B[i, k] : zero(T)) + F3[i, L] * F3[k, J])
        A[i + (J - 1) * 3, k + (L - 1) * 3] = val
    end
    return P, A
end

function _invariant_derivatives(F3)
    T = eltype(F3)
    J = _det3(F3)
    invFT = transpose(_inv3(F3))
    C = transpose(F3) * F3
    B = F3 * transpose(F3)
    I1 = sum(F3[i, j]^2 for i in 1:3, j in 1:3)
    trC2 = sum(C[i, j]^2 for i in 1:3, j in 1:3)
    I2 = (I1^2 - trC2) / 2
    qI1 = Matrix{T}(undef, 3, 3)
    qI2 = Matrix{T}(undef, 3, 3)
    qJ = Matrix{T}(undef, 3, 3)
    hI1 = Array{T,4}(undef, 3, 3, 3, 3)
    hI2 = Array{T,4}(undef, 3, 3, 3, 3)
    hJ = Array{T,4}(undef, 3, 3, 3, 3)
    for Jc in 1:3, i in 1:3, L in 1:3, k in 1:3
        qI1[i, Jc] = 2 * F3[i, Jc]
        qI2[i, Jc] = 2 * (I1 * F3[i, Jc] - (F3 * C)[i, Jc])
        qJ[i, Jc] = J * invFT[i, Jc]
        hI1[i, Jc, k, L] = (i == k && Jc == L) ? T(2) : zero(T)
        hI2[i, Jc, k, L] =
            2 * (
                2 * F3[i, Jc] * F3[k, L] + I1 * (i == k && Jc == L) -
                (i == k ? C[L, Jc] : zero(T)) - F3[i, L] * F3[k, Jc] -
                (Jc == L ? B[i, k] : zero(T))
            )
        hJ[i, Jc, k, L] = J * (invFT[i, Jc] * invFT[k, L] - invFT[k, Jc] * invFT[i, L])
    end
    return (I1=I1, I2=I2, J=J, qI1=qI1, qI2=qI2, qJ=qJ, hI1=hI1, hI2=hI2, hJ=hJ)
end

function _scaled_invariant_derivatives(J, power, invariant, qJ, hJ, qI, hI)
    p = one(J) * float(power)
    f = exp(-p * log(J))
    fp = -p * f / J
    fpp = p * (p + one(J)) * f / (J * J)
    T = promote_type(eltype(qJ), eltype(hJ), typeof(J), typeof(invariant))
    gradient = Matrix{T}(undef, 3, 3)
    hessian = Array{T,4}(undef, 3, 3, 3, 3)
    for Jc in 1:3, i in 1:3
        gradient[i, Jc] = fp * invariant * qJ[i, Jc] + f * qI[i, Jc]
    end
    for Jc in 1:3, i in 1:3, L in 1:3, k in 1:3
        hessian[i, Jc, k, L] =
            fpp * invariant * qJ[i, Jc] * qJ[k, L] +
            fp * invariant * hJ[i, Jc, k, L] +
            fp * (qJ[i, Jc] * qI[k, L] + qI[i, Jc] * qJ[k, L]) +
            f * hI[i, Jc, k, L]
    end
    return gradient, hessian
end

function _energy_invariant_derivatives(model::NeoHookean, I1bar, I2bar, J)
    oneJ = one(J)
    z = zero(oneJ)
    μ = model.μ * oneJ
    κ = model.κ * oneJ
    return (W1=μ / 2, W2=z, W3=κ * (J - oneJ), W11=z, W12=z, W13=z, W22=z, W23=z, W33=κ)
end

function _energy_invariant_derivatives(model::MooneyRivlin, I1bar, I2bar, J)
    oneJ = one(J)
    z = zero(oneJ)
    κ = model.κ * oneJ
    return (
        W1=model.C₁₀ * oneJ,
        W2=model.C₀₁ * oneJ,
        W3=κ * (J - oneJ),
        W11=z,
        W12=z,
        W13=z,
        W22=z,
        W23=z,
        W33=κ,
    )
end

function _energy_invariant_derivatives(model::Yeoh, I1bar, I2bar, J)
    oneJ = one(J)
    z = zero(oneJ)
    c10 = model.C₁₀ * oneJ
    c20 = model.C₂₀ * oneJ
    c30 = model.C₃₀ * oneJ
    κ = model.κ * oneJ
    J1 = I1bar - 3 * oneJ
    W1 = c10 + 2 * c20 * J1 + 3 * c30 * J1 * J1
    W11 = 2 * c20 + 6 * c30 * J1
    return (W1=W1, W2=z, W3=κ * (J - oneJ), W11=W11, W12=z, W13=z, W22=z, W23=z, W33=κ)
end

function _energy_invariant_derivatives(model::ArrudaBoyce, I1bar, I2bar, J)
    oneJ = one(J)
    z = zero(oneJ)
    μ = model.μ * oneJ
    κ = model.κ * oneJ
    λ2 = model.λₘ^2 * oneJ
    I = I1bar
    I2 = I * I
    I3 = I2 * I
    I4 = I3 * I
    invλ2 = oneJ / λ2
    invλ4 = invλ2 * invλ2
    invλ6 = invλ4 * invλ2
    invλ8 = invλ4 * invλ4
    c1 = oneJ / 2
    c2 = oneJ / 20
    c3 = 11 * oneJ / 1050
    c4 = 19 * oneJ / 7000
    c5 = 519 * oneJ / 673750
    W1 =
        μ * (
            c1 +
            2 * c2 * invλ2 * I +
            3 * c3 * invλ4 * I2 +
            4 * c4 * invλ6 * I3 +
            5 * c5 * invλ8 * I4
        )
    W11 =
        μ *
        (2 * c2 * invλ2 + 6 * c3 * invλ4 * I + 12 * c4 * invλ6 * I2 + 20 * c5 * invλ8 * I3)
    return (W1=W1, W2=z, W3=κ * (J - oneJ), W11=W11, W12=z, W13=z, W22=z, W23=z, W33=κ)
end

function _hyperelastic_derivatives(model::StVenantKirchhoff, F::AbstractMatrix)
    dim = size(F, 1)
    size(F, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F))."))
    F3 = _embed_F(F)
    P3, A3 = _stvk_derivatives(model, F3)
    if dim == 3
        return P3, A3
    elseif dim == 2
        inds = [1, 2, 4, 5]
        return P3[1:2, 1:2], A3[inds, inds]
    end
    return throw(
        ArgumentError(
            "Hyperelastic models support 2D plane strain and 3D deformation gradients; got dim=$dim.",
        ),
    )
end

function _embed_plane_stress_F(F2::AbstractMatrix, λ3)
    dim = size(F2, 1)
    size(F2, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F2))."))
    dim == 2 || throw(
        ArgumentError(
            "PlaneStressHyperelastic requires a 2D deformation gradient; got dim=$dim."
        ),
    )
    T = float(promote_type(eltype(F2), typeof(λ3)))
    return Matrix{T}(
        [
            convert(T, F2[1, 1]) convert(T, F2[1, 2]) zero(T)
            convert(T, F2[2, 1]) convert(T, F2[2, 2]) zero(T)
            zero(T) zero(T) convert(T, λ3)
        ],
    )
end

function _plane_stress_F3(model::PlaneStressHyperelastic, F2::AbstractMatrix)
    dim = size(F2, 1)
    size(F2, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F2))."))
    dim == 2 || throw(
        ArgumentError(
            "PlaneStressHyperelastic requires a 2D deformation gradient; got dim=$dim."
        ),
    )
    T = float(eltype(F2))
    λ3 = one(T)
    F3 = _embed_plane_stress_F(F2, λ3)
    P3, _ = _hyperelastic_derivatives(model.model, F3)
    p33 = P3[3, 3]
    scale = max(one(T), abs(p33))
    tol = convert(T, 1e-10) * scale
    abs(p33) <= tol && return F3
    for _ in 1:50
        F3 = _embed_plane_stress_F(F2, λ3)
        P3, A3 = _hyperelastic_derivatives(model.model, F3)
        p33 = P3[3, 3]
        a33 = A3[9, 9]
        isfinite(p33) && isfinite(a33) || throw(
            ArgumentError(
                "PlaneStressHyperelastic: non-finite P33 or tangent during thickness-stretch solve.",
            ),
        )
        abs(p33) <= tol && return F3
        iszero(a33) && throw(
            ArgumentError(
                "PlaneStressHyperelastic: P33 tangent vanished for thickness stretch λ3=$λ3.",
            ),
        )
        Δ = p33 / a33
        α = one(T)
        λ_trial = λ3 - α * Δ
        while λ_trial <= zero(T) && α > convert(T, 1e-12)
            α /= 2
            λ_trial = λ3 - α * Δ
        end
        λ_trial > zero(T) || throw(
            ArgumentError(
                "PlaneStressHyperelastic: thickness stretch became non-positive (λ3=$λ_trial).",
            ),
        )
        # Backtrack until the plane-stress residual decreases.
        p_trial = abs(p33) + one(T)
        for _ in 1:25
            F_trial = _embed_plane_stress_F(F2, λ_trial)
            P_trial, _ = _hyperelastic_derivatives(model.model, F_trial)
            p_trial = abs(P_trial[3, 3])
            p_trial < abs(p33) && break
            α /= 2
            λ_trial = λ3 - α * Δ
            λ_trial <= zero(T) && break
        end
        p_trial < abs(p33) || throw(
            ArgumentError(
                "PlaneStressHyperelastic: failed to reduce |P33| while solving for thickness stretch at λ3=$λ3 (|P33|=$abs(p33)).",
            ),
        )
        λ3 = λ_trial
    end
    return throw(
        ArgumentError(
            "PlaneStressHyperelastic: thickness-stretch Newton iteration did not converge in 50 iterations (λ3=$λ3).",
        ),
    )
end

function strain_energy_density(model::PlaneStressHyperelastic, F::AbstractMatrix)
    F3 = _plane_stress_F3(model, F)
    return strain_energy_density(model.model, F3)
end

function _hyperelastic_derivatives(model::PlaneStressHyperelastic, F::AbstractMatrix)
    F3 = _plane_stress_F3(model, F)
    P3, A3 = _hyperelastic_derivatives(model.model, F3)
    inds = [1, 2, 4, 5]
    idx33 = 9
    P2 = P3[1:2, 1:2]
    a33 = A3[idx33, idx33]
    isfinite(a33) && !iszero(a33) || throw(
        ArgumentError(
            "PlaneStressHyperelastic: condensed tangent A33,33 is zero or non-finite."
        ),
    )
    A2 = A3[inds, inds] - A3[inds, idx33] * transpose(A3[idx33, inds]) / a33
    return P2, A2
end

function truss_axial_force_scalar(model::PlaneStressHyperelastic, λ)
    return throw(
        ArgumentError(
            "truss_axial_force_scalar: PlaneStressHyperelastic is a 2D continuum model and cannot be used for a 1D truss.",
        ),
    )
end

function truss_axial_tangent_scalar(model::PlaneStressHyperelastic, λ)
    return throw(
        ArgumentError(
            "truss_axial_tangent_scalar: PlaneStressHyperelastic is a 2D continuum model and cannot be used for a 1D truss.",
        ),
    )
end

function _hyperelastic_derivatives(model::AbstractHyperelasticModel, F::AbstractMatrix)
    dim = size(F, 1)
    size(F, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F))."))
    F3 = _embed_F(F)
    invd = _invariant_derivatives(F3)
    J = invd.J
    qI1bar, hI1bar = _scaled_invariant_derivatives(
        J, 2 // 3, invd.I1, invd.qJ, invd.hJ, invd.qI1, invd.hI1
    )
    qI2bar, hI2bar = _scaled_invariant_derivatives(
        J, 4 // 3, invd.I2, invd.qJ, invd.hJ, invd.qI2, invd.hI2
    )
    oneJ = one(J)
    f1 = exp(-(2 / 3) * oneJ * log(J))
    f2 = exp(-(4 / 3) * oneJ * log(J))
    I1bar = f1 * invd.I1
    I2bar = f2 * invd.I2
    d = _energy_invariant_derivatives(model, I1bar, I2bar, J)
    P3 = d.W1 .* qI1bar .+ d.W2 .* qI2bar .+ d.W3 .* invd.qJ
    T = eltype(P3)
    A3 = Matrix{T}(undef, 9, 9)
    for Jc in 1:3, i in 1:3, L in 1:3, k in 1:3
        val =
            d.W1 * hI1bar[i, Jc, k, L] +
            d.W2 * hI2bar[i, Jc, k, L] +
            d.W3 * invd.hJ[i, Jc, k, L] +
            d.W11 * qI1bar[i, Jc] * qI1bar[k, L] +
            d.W12 * (qI1bar[i, Jc] * qI2bar[k, L] + qI2bar[i, Jc] * qI1bar[k, L]) +
            d.W13 * (qI1bar[i, Jc] * invd.qJ[k, L] + invd.qJ[i, Jc] * qI1bar[k, L]) +
            d.W22 * qI2bar[i, Jc] * qI2bar[k, L] +
            d.W23 * (qI2bar[i, Jc] * invd.qJ[k, L] + invd.qJ[i, Jc] * qI2bar[k, L]) +
            d.W33 * invd.qJ[i, Jc] * invd.qJ[k, L]
        A3[i + (Jc - 1) * 3, k + (L - 1) * 3] = val
    end
    if dim == 3
        return P3, A3
    elseif dim == 2
        inds = [1, 2, 4, 5]
        return P3[1:2, 1:2], A3[inds, inds]
    end
    return throw(
        ArgumentError(
            "Hyperelastic models support 2D plane strain and 3D deformation gradients; got dim=$dim.",
        ),
    )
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

function _continuum_full_response(model::AbstractHyperelasticModel, F::AbstractMatrix)
    F3 = _embed_F(F)
    P3, A3 = _hyperelastic_derivatives(model, F3)
    return F3, P3, A3
end

function _continuum_full_response(model::PlaneStressHyperelastic, F::AbstractMatrix)
    dim = size(F, 1)
    size(F, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F))."))
    dim == 2 || throw(
        ArgumentError(
            "PlaneStressHyperelastic requires a 2D deformation gradient; got dim=$dim."
        ),
    )
    F3 = _plane_stress_F3(model, F)
    P3, A3 = _hyperelastic_derivatives(model.model, F3)
    return F3, P3, A3
end

function _continuum_full_response_with_directional(
    model::PlaneStressHyperelastic, F::AbstractMatrix, δF::AbstractMatrix
)
    dim = size(F, 1)
    size(F, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F))."))
    size(δF) == size(F) ||
        throw(DimensionMismatch("δF must match F: $(size(δF)) vs $(size(F))."))
    dim == 2 || throw(
        ArgumentError(
            "PlaneStressHyperelastic requires a 2D deformation gradient; got dim=$dim."
        ),
    )
    F3 = _plane_stress_F3(model, F)
    P3, A3 = _hyperelastic_derivatives(model.model, F3)
    T = promote_type(eltype(F3), eltype(P3), eltype(A3), eltype(δF))
    inds = [1, 2, 4, 5]
    δF2 = vec(Matrix{T}(δF))
    a33 = convert(T, A3[9, 9])
    isfinite(a33) && !iszero(a33) || throw(
        ArgumentError(
            "PlaneStressHyperelastic: thickness tangent A33,33 is zero or non-finite."
        ),
    )
    δF3vec = zeros(T, 9)
    for m in 1:4
        δF3vec[inds[m]] = δF2[m]
    end
    δλ3 = -sum(convert(T, A3[9, inds[m]]) * δF2[m] for m in 1:4) / a33
    δF3vec[9] = δλ3
    δP3 = reshape(A3 * δF3vec, 3, 3)
    return F3, P3, A3, reshape(δF3vec, 3, 3), δP3
end

function _continuum_full_response_with_directional(
    model::AbstractHyperelasticModel, F::AbstractMatrix, δF::AbstractMatrix
)
    dim = size(F, 1)
    size(F, 2) == dim || throw(DimensionMismatch("F must be square, got $(size(F))."))
    size(δF) == size(F) ||
        throw(DimensionMismatch("δF must match F: $(size(δF)) vs $(size(F))."))
    F3 = _embed_F(F)
    P3, A3 = _hyperelastic_derivatives(model, F3)
    T = promote_type(eltype(F3), eltype(P3), eltype(A3), eltype(δF))
    δF3 = zeros(T, 3, 3)
    if dim == 3
        δF3 .= Matrix{T}(δF)
    elseif dim == 2
        δF3[1:2, 1:2] .= Matrix{T}(δF)
    else
        throw(
            ArgumentError(
                "Hyperelastic models support 2D plane strain and 3D deformation gradients; got dim=$dim.",
            ),
        )
    end
    δP3 = reshape(A3 * vec(δF3), 3, 3)
    return F3, P3, A3, δF3, δP3
end

function _canonical_stress_measure(measure::Symbol)
    measure === :first_piola && return :piola
    measure === :second_piola && return :pk2
    measure === :green && return :green_lagrange
    measure in (:piola, :cauchy, :pk2, :green_lagrange) || throw(
        ArgumentError(
            "stress_measure: measure must be :piola, :cauchy, :pk2, or :green_lagrange; got $(repr(measure)).",
        ),
    )
    return measure
end

function _stress_measure_from_response(F3, P3, measure::Symbol)
    measure = _canonical_stress_measure(measure)
    if measure === :piola
        return P3
    elseif measure === :cauchy
        J = _det3(F3)
        isfinite(J) && J > zero(J) || throw(
            ArgumentError("stress_measure: Cauchy stress requires det(F) > 0; got $J.")
        )
        return (P3 * transpose(F3)) / J
    elseif measure === :pk2
        return _inv3(F3) * P3
    elseif measure === :green_lagrange
        C = transpose(F3) * F3
        T = eltype(C)
        return (C - Matrix{T}(I, 3, 3)) / 2
    end
    return throw(ArgumentError("stress_measure: unsupported measure $(repr(measure))."))
end

function _stress_measure_derivative_from_response(F3, P3, δF3, δP3, measure::Symbol)
    measure = _canonical_stress_measure(measure)
    if measure === :piola
        return δP3
    elseif measure === :cauchy
        J = _det3(F3)
        invF = _inv3(F3)
        δJ = J * tr(invF * δF3)
        σ = (P3 * transpose(F3)) / J
        return (δP3 * transpose(F3) + P3 * transpose(δF3) - σ * δJ) / J
    elseif measure === :pk2
        invF = _inv3(F3)
        S = invF * P3
        return invF * (δP3 - δF3 * S)
    elseif measure === :green_lagrange
        return (transpose(δF3) * F3 + transpose(F3) * δF3) / 2
    end
    return throw(ArgumentError("stress_measure: unsupported measure $(repr(measure))."))
end

"""
    stress_measure(model, F; measure=:cauchy)

Return the element-level finite-strain stress (or strain) measure at a square
2D or 3D deformation gradient `F`:

- `:piola` (`:first_piola`): first Piola–Kirchhoff stress `P = ∂W/∂F`.
- `:cauchy`: Cauchy stress `σ = P Fᵀ / det(F)`.
- `:pk2` (`:second_piola`): second Piola–Kirchhoff stress `S = F⁻¹ P`.
- `:green_lagrange` (`:green`): Green–Lagrange strain
  `E = (FᵀF - I) / 2`.

The result is a 3×3 matrix; 2D continuum models use their plane-strain or
plane-stress embedding. `measure` is case-sensitive and invalid values throw
an `ArgumentError`.
"""
function stress_measure(
    model::AbstractHyperelasticModel, F::AbstractMatrix; measure::Symbol=:cauchy
)
    F3, P3, _ = _continuum_full_response(model, F)
    return _stress_measure_from_response(F3, P3, measure)
end

function _continuum_stress_measure_and_derivative(
    model::AbstractHyperelasticModel, F::AbstractMatrix, δF::AbstractMatrix, measure::Symbol
)
    F3, P3, _, δF3, δP3 = _continuum_full_response_with_directional(model, F, δF)
    return (
        _stress_measure_from_response(F3, P3, measure),
        _stress_measure_derivative_from_response(F3, P3, δF3, δP3, measure),
    )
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
    T = typeof(float(λ))
    F = Matrix{T}(I, 3, 3)
    F[1, 1] = λ
    P, _ = _hyperelastic_derivatives(model, F)
    return P[1, 1]
end
function truss_axial_tangent_scalar(model::AbstractHyperelasticModel, λ)
    isfinite(λ) && λ > zero(λ) || throw(
        ArgumentError(
            "truss_axial_tangent_scalar: stretch λ must be positive and finite; got $λ."
        ),
    )
    T = typeof(float(λ))
    F = Matrix{T}(I, 3, 3)
    F[1, 1] = λ
    _, A = _hyperelastic_derivatives(model, F)
    return A[1, 1]
end
