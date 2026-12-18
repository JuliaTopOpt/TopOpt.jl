"""
    ConvergenceCriteria

Abstract type for CG convergence criteria. Subtypes: `DefaultCriteria`,
`EnergyCriteria`.
"""
abstract type ConvergenceCriteria end
"""
    DefaultCriteria

Default CG convergence criterion based on the residual norm.
"""
struct DefaultCriteria <: ConvergenceCriteria end
"""
    EnergyCriteria

Energy-based CG convergence criterion, checking the relative energy norm.
Useful for stiff systems where the residual norm is a poor indicator.
"""
mutable struct EnergyCriteria{T} <: ConvergenceCriteria
    energy::T
end
EnergyCriteria() = EnergyCriteria{Float64}(0.0)
EnergyCriteria{T}() where {T} = EnergyCriteria{T}(zero(T))

const Iterable{Tmat} = Union{CGIterable{Tmat},PCGIterable{<:Any,Tmat}}

"""
    IterativeSolvers.isconverged(it::Iterable{<:AbstractMatrixOperator{<:EnergyCriteria}})

Energy-norm-based CG stopping test. The energy `xᵀAx` is recovered from the
iterable state as `bᵀx − rᵀx` (since `r = b − Ax`) and convergence is declared
when both the relative energy change between iterations and the
"correction term" `|rᵀx|` fall below `it.tol` relative to the current energy.

Note: `TopOpt.cg_solve!` resets `conv.energy` at the start of each solve and
drives the CG iteration manually when an `EnergyCriteria` is attached, because
IterativeSolvers' iterator stops as soon as its residual criterion holds. It
stops when *both* this test and the built-in residual test hold (the energy
test is consulted every iteration and updates `conv.energy` as a side effect).
A non-finite or negative energy throws a `DomainError`.
"""
function _energy_criterion_converged(op, x, r, tol, conv)
    xtr = dot(x, r)
    xAx = dot(op.f, x) - xtr
    if !isfinite(xAx) || xAx < 0
        throw(
            DomainError(
                xAx,
                "EnergyCriteria encountered a non-finite or negative energy xᵀAx = $xAx; the linear operator must be symmetric positive definite and the load finite.",
            ),
        )
    end
    energy_change = xAx - conv.energy
    conv.energy = xAx
    if xAx == 0
        # Degenerate zero-energy state: do not declare convergence on the
        # energy test; the residual criterion or `maxiter` stops the iteration.
        return false
    end
    return abs(energy_change) ≤ tol * xAx && abs(xtr) ≤ tol * xAx
end

function IterativeSolvers.isconverged(
    it::Iterable{<:AbstractMatrixOperator{<:EnergyCriteria}}
)
    return _energy_criterion_converged(it.A, it.x, it.r, it.tol, it.A.conv)
end
