"""
    StressPNormFun(solver::AbstractFEASolver; p=6.0, weight_exponent=1.0, area_threshold=0.0)

Differentiable p-norm stress aggregation over elements:

    J(ρ) = ( Σ_e (ρ_e^weight_exponent σ_vm,e(ρ))^p )^(1/p)

where `σ_vm,e` is the element-average von Mises stress of `StressTensorFun`
and the design `ρ` is passed as `PseudoDensities`. `area_threshold` optionally
omits elements with `ρ_e <= area_threshold` from the sum, matching OpenLSTO's
stress sensitivity loop (`area_fraction <= 0.1`). With `weight_exponent = 1`
and `area_threshold = 0.1` this reproduces OpenLSTO's p-norm stress objective
on the same area fractions.

The gradient uses the adjoint of the shared `DisplacementFun` and the element
stress maps of `StressTensorFun`; it does not differentiate through the linear
solver directly.
"""
struct StressPNormFun{T,Ts<:AbstractFEASolver,Tst,Tdp} <: AbstractFunction{T}
    solver::Ts
    stress::Tst
    displacement::Tdp
    p::T
    weight_exponent::T
    area_threshold::T
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, ::StressPNormFun)
    return println(io, "TopOpt p-norm von Mises stress function")
end
Nonconvex.NonconvexCore.getdim(::StressPNormFun) = 1

function StressPNormFun(
    solver::AbstractFEASolver;
    p::Real=6.0,
    weight_exponent::Real=1.0,
    area_threshold::Real=0.0,
)
    p > 0 || throw(ArgumentError("StressPNormFun: p must be positive, got $p."))
    weight_exponent >= 0 || throw(
        ArgumentError(
            "StressPNormFun: weight_exponent must be nonnegative, got $weight_exponent."
        ),
    )
    area_threshold >= 0 || throw(
        ArgumentError(
            "StressPNormFun: area_threshold must be nonnegative, got $area_threshold."
        ),
    )
    stress = StressTensorFun(solver)
    displacement = DisplacementFun(solver)
    T = promote_type(
        eltype(solver.u),
        typeof(float(p)),
        typeof(float(weight_exponent)),
        typeof(float(area_threshold)),
    )
    return StressPNormFun{T,typeof(solver),typeof(stress),typeof(displacement)}(
        solver,
        stress,
        displacement,
        convert(T, p),
        convert(T, weight_exponent),
        convert(T, area_threshold),
    )
end

function _stress_pnorm_from_u(
    f::StressPNormFun{T}, ρ::AbstractVector, u::DisplacementResult
) where {T}
    n = length(f.stress.stress_maps)
    length(ρ) == n || throw(
        DimensionMismatch("StressPNormFun: expected $n element weights, got $(length(ρ))."),
    )
    σvals = Vector{T}(undef, n)
    weights = Vector{T}(undef, n)
    terms = Vector{T}(undef, n)
    S = zero(T)
    q = f.weight_exponent
    p = f.p
    for i in 1:n
        σ = _von_mises_from_map_global(f.stress, u.u, i)
        σvals[i] = σ
        ρi = ρ[i]
        w = zero(T)
        term = zero(T)
        if ρi > f.area_threshold
            w = q == one(T) ? T(ρi) : T(ρi)^q
            term = (w * σ)^p
            S += term
        end
        weights[i] = w
        terms[i] = term
    end
    J = iszero(S) ? zero(T) : S^(inv(p))
    return J, σvals, weights, terms, S
end

function (f::StressPNormFun{T})(x::PseudoDensities) where {T}
    u = f.displacement(x)
    pnorm, _, _, _, _ = _stress_pnorm_from_u(f, x.x, u)
    return pnorm
end

function ChainRulesCore.rrule(f::StressPNormFun{T}, x::PseudoDensities) where {T}
    u, disp_pb = ChainRulesCore.rrule(f.displacement, x)
    pnorm, σvals, weights, terms, S = _stress_pnorm_from_u(f, x.x, u)
    function pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        Tout = promote_type(T, eltype(x.x), typeof(Δ))
        n = length(σvals)
        dJdρ = zeros(Tout, n)
        dJdσ = zeros(Tout, n)
        if !iszero(S)
            pref = Tout(Δ) * pnorm / S
            p = f.p
            q = f.weight_exponent
            for i in 1:n
                ρi = x.x[i]
                if ρi <= f.area_threshold
                    continue
                end
                σ = σvals[i]
                w = weights[i]
                base = w * σ
                # Direct derivative through the weight ρ^q.
                if p == one(T)
                    dterm_dρ = q * (ρi > 0 ? Tout(ρi)^(q - one(T)) : zero(Tout)) * σ
                else
                    dterm_dρ = if base == 0
                        zero(Tout)
                    else
                        p * base^(p - one(T)) * (q * Tout(ρi)^(q - one(T))) * σ
                    end
                end
                dJdρ[i] = pref * dterm_dρ / p
                # Derivative through the stress (and hence displacement).
                dJdσ[i] = base == 0 ? zero(Tout) : pref * base^(p - one(T)) * w
            end
        end

        Δu = zeros(Tout, length(u.u))
        st = f.stress
        cell_dofs = st.problem.metadata.cell_dofs
        for i in 1:length(σvals)
            d = dJdσ[i]
            iszero(d) && continue
            σ = σvals[i]
            iszero(σ) && continue
            S_map = st.stress_maps[i]
            s11, s22, s33, s12, s23, s31 = _stress_components_from_map(
                S_map, u.u, cell_dofs, i
            )
            inv2y = inv(convert(Tout, 2) * convert(Tout, σ))
            g11 = inv2y * (2 * s11 - s22 - s33)
            g22 = inv2y * (2 * s22 - s11 - s33)
            g33 = inv2y * (2 * s33 - s11 - s22)
            g12 = inv2y * (6 * s12)
            g23 = inv2y * (6 * s23)
            g31 = inv2y * (6 * s31)
            for col in axes(S_map, 2)
                coeff =
                    S_map[1, col] * g11 +
                    S_map[5, col] * g22 +
                    S_map[9, col] * g33 +
                    S_map[4, col] * g12 +
                    S_map[8, col] * g23 +
                    S_map[3, col] * g31
                Δu[cell_dofs[col, i]] += d * coeff
            end
        end

        disp_grad = disp_pb(DisplacementResult(Δu))
        dx = disp_grad[2]
        dxvec = dx isa Tangent ? dx.x : dx
        dxvec isa AbstractZero && (dxvec = zeros(Tout, length(x.x)))
        grad = Vector{Tout}(undef, length(x.x))
        for i in eachindex(grad)
            grad[i] = dJdρ[i] + dxvec[i]
        end
        return NoTangent(), Tangent{typeof(x)}(; x=grad)
    end
    return pnorm, pullback
end
