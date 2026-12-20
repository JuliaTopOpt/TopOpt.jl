"""
    PETScNonlinearComplianceFun(prob; penalty=3.0, xmin=1e-3,
        ksp_opts=..., snes_type="newtonls", snes_rtol=1e-9,
        snes_atol=1e-11, snes_max_it=30, petsc_prefix="", options...)

Differentiable TopOpt/Nonconvex-compatible objective wrapper for
[`petsc_dmda_nonlinear_elasticity`](@ref) or
[`petsc_dmplex_nonlinear_elasticity`](@ref). Call it with a `PseudoDensities`
vector containing local owned-cell densities; the returned scalar is the
global compliance and the explicit `ChainRulesCore.rrule` supplies the local
adjoint gradient from the nonlinear tangent solve. The last `compliance`,
`gradient`, and SNES iteration count are available in
`f.last_compliance`, `f.grad`, and `f.last_iterations`.
"""
mutable struct PETScNonlinearComplianceFun{
    T,Prob<:Union{PETScDMDAProblem,PETScDMPlexProblem}
}
    prob::Prob
    penalty::T
    xmin::T
    ksp_opts::Any
    snes_type::String
    snes_rtol::T
    snes_atol::T
    snes_max_it::Int
    petsc_prefix::String
    options::Any
    grad::Vector{T}
    last_compliance::T
    last_iterations::Int
end

function PETScNonlinearComplianceFun(
    prob::Union{PETScDMDAProblem{T},PETScDMPlexProblem{T}};
    penalty::Real=3.0,
    xmin::Real=1.0e-3,
    ksp_opts=(; ksp_type="cg", pc_type="jacobi", ksp_rtol=1.0e-8),
    snes_type::AbstractString="newtonls",
    snes_rtol::Real=1.0e-9,
    snes_atol::Real=1.0e-11,
    snes_max_it::Integer=30,
    petsc_prefix::AbstractString="",
    options...,
) where {T}
    prob.active || throw(ArgumentError("$prob has been destroyed; rebuild it first."))
    return PETScNonlinearComplianceFun{T,typeof(prob)}(
        prob,
        convert(T, penalty),
        convert(T, xmin),
        ksp_opts,
        String(snes_type),
        convert(T, snes_rtol),
        convert(T, snes_atol),
        Int(snes_max_it),
        String(petsc_prefix),
        (; options...),
        zeros(T, length(prob.density)),
        zero(T),
        0,
    )
end

function Base.show(io::IO, ::MIME"text/plain", ::PETScNonlinearComplianceFun)
    print(io, "PETSc nonlinear compliance objective")
    return nothing
end

TopOpt.Functions.Nonconvex.NonconvexCore.getdim(::PETScNonlinearComplianceFun) = 1

function (f::PETScNonlinearComplianceFun)(x::TopOpt.PseudoDensities)
    length(x.x) == length(f.prob.density) || throw(
        DimensionMismatch(
            "density vector has length $(length(x.x)); expected $(length(f.prob.density)) local entries.",
        ),
    )
    r = if f.prob isa PETScDMPlexProblem
        petsc_dmplex_nonlinear_elasticity(
            f.prob;
            density=x.x,
            penalty=f.penalty,
            xmin=f.xmin,
            ksp_opts=f.ksp_opts,
            snes_type=f.snes_type,
            snes_rtol=f.snes_rtol,
            snes_atol=f.snes_atol,
            snes_max_it=f.snes_max_it,
            petsc_prefix=f.petsc_prefix,
            f.options...,
        )
    else
        petsc_dmda_nonlinear_elasticity(
            f.prob;
            density=x.x,
            penalty=f.penalty,
            xmin=f.xmin,
            ksp_opts=f.ksp_opts,
            snes_type=f.snes_type,
            snes_rtol=f.snes_rtol,
            snes_atol=f.snes_atol,
            snes_max_it=f.snes_max_it,
            petsc_prefix=f.petsc_prefix,
            f.options...,
        )
    end
    f.last_compliance = convert(typeof(f.last_compliance), r.compliance)
    f.last_iterations = Int(r.iterations)
    copyto!(f.grad, r.gradient)
    return r.compliance
end

function ChainRulesCore.rrule(f::PETScNonlinearComplianceFun, x::TopOpt.PseudoDensities)
    y = f(x)
    grad = copy(f.grad)
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        return (NoTangent(), Tangent{typeof(x)}(; x=grad * Δ))
    end
end
