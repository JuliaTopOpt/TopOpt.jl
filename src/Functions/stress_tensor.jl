"""
    StressTensorFun(solver::AbstractFEASolver)

Element-wise microscopic stress tensor. Computes the symmetric stress tensor
for each element from the nodal displacements using the base Young's modulus.
Call as `σ = σf(u)` where `u` is the displacement vector (e.g. from
`DisplacementFun`). Returns a vector of symmetric matrices, one per element.

For 2D problems the constitutive law follows `getplanestress(problem)`: plane
strain gives `σzz = λ·(εxx + εyy) ≠ 0`, while plane stress gives `σzz = 0`,
both consistent with the stiffness matrix assembly. The returned tensor is
3×3 for 2D and 3D problems. The per-cell stress maps are linear in the element
nodal displacements and are precomputed from the mesh geometry and constitutive
constants in the constructor; evaluation is `S_e * u_e`. See
[Bathe1996](@cite) §4.2 and [DuysinxBendsoe1998](@cite) for stress-constrained
topology optimization.
"""
struct StressTensorFun{T,Tp,Ts,Tc1,Tcc,Tc2,Tm} <: AbstractFunction{T}
    problem::Tp
    solver::Ts
    global_dofs::Vector{Int}
    cellvalues::Tc1
    cellcache::Tcc
    cells::Tc2
    stress_maps::Tm
    planestress::Bool
    λ::T
    two_mu::T
    _::T
end

function _element_stress_map!(
    S::AbstractMatrix{T}, cellvalues, λ::T, two_mu::T, dim::Int, planestress::Bool=false
) where {T}
    nbasefuncs = getnbasefunctions(cellvalues)
    nquad = getnquadpoints(cellvalues)
    ndof = dim * nbasefuncs
    size(S) == (9, ndof) || throw(
        DimensionMismatch(
            "StressTensorFun: stress map has size $(size(S)), expected (9, $ndof)."
        ),
    )
    fill!(S, zero(T))
    V = zero(T)
    for q in 1:nquad
        dΩ = convert(T, getdetJdV(cellvalues, q))
        V += dΩ
        for a in 1:nbasefuncs
            ∇ϕ = shape_gradient(cellvalues, q, a)
            for c in 1:dim
                localdof = dim * (a - 1) + c
                tr = ∇ϕ[c]
                for j in 1:3, i in 1:3
                    σij = if planestress && i == 3 && j == 3
                        zero(T)
                    elseif i == j
                        λ * tr
                    else
                        zero(T)
                    end
                    if i <= dim && j <= dim
                        εij = (i == c ? ∇ϕ[j] : zero(T)) + (j == c ? ∇ϕ[i] : zero(T))
                        σij += two_mu * (εij / 2)
                    end
                    S[i + 3 * (j - 1), localdof] += dΩ * σij
                end
            end
        end
    end
    V > zero(V) || throw(
        ArgumentError(
            "StressTensorFun: element volume is non-positive ($V); cannot normalize the stress map.",
        ),
    )
    invV = inv(V)
    for idx in eachindex(S)
        S[idx] *= invV
    end
    return S
end

function StressTensorFun(solver)
    problem = solver.problem
    # StressTensorFun is only valid for structural (LinearElasticity) problems
    problem isa StiffnessTopOptProblem || throw(
        ArgumentError(
            "StressTensorFun can only be used with StiffnessTopOptProblem (structural mechanics). Got $(typeof(problem))",
        ),
    )
    dh = problem.ch.dh
    T = float(promote_type(TopOptProblems.floattype(problem), eltype(solver.u)))::Type
    dim = TopOptProblems.getdim(problem)
    n = ndofs_per_cell(dh)
    n == dim * getnbasefunctions(solver.elementinfo.cellvalues) || throw(
        DimensionMismatch(
            "StressTensorFun: ndofs_per_cell=$(n) does not match dim*getnbasefunctions=$(dim * getnbasefunctions(solver.elementinfo.cellvalues)).",
        ),
    )
    global_dofs = zeros(Int, n)
    # Use an independent cell-values/cache pair: the solver's cellvalues is
    # shared mutable state used by other FEA routines.
    cellvalues = deepcopy(solver.elementinfo.cellvalues)
    cellcache = Ferrite.CellCache(dh)
    ncells = getncells(dh.grid)
    cells = [getcells(dh.grid, i) for i in 1:ncells]
    E = TopOptProblems.getE(problem)
    ν = TopOptProblems.getν(problem)
    planestress = TopOptProblems.getplanestress(problem)
    λ = convert(T, planestress ? E * ν / (1 - ν^2) : E * ν / ((1 + ν) * (1 - 2 * ν)))
    two_mu = convert(T, E / (1 + ν))
    stress_maps = Vector{Matrix{T}}(undef, ncells)
    for cellidx in 1:ncells
        Ferrite.reinit!(cellcache, cellidx)
        reinit!(cellvalues, cellcache)
        S = zeros(T, 9, n)
        _element_stress_map!(S, cellvalues, λ, two_mu, dim, planestress)
        stress_maps[cellidx] = S
    end
    return StressTensorFun(
        problem,
        solver,
        global_dofs,
        cellvalues,
        cellcache,
        cells,
        stress_maps,
        planestress,
        λ,
        two_mu,
        zero(T),
    )
end

function Ferrite.reinit!(s::StressTensorFun, cellidx)
    Ferrite.reinit!(s.cellcache, cellidx)
    reinit!(s.cellvalues, s.cellcache)
    celldofs!(s.global_dofs, s.problem.ch.dh, cellidx)
    return s
end
function ChainRulesCore.rrule(::typeof(reinit!), st::StressTensorFun, cellidx)
    return reinit!(st, cellidx), _ -> begin
        (NoTangent(), NoTangent(), NoTangent())
    end
end

function _stress_from_map_local(S::AbstractMatrix, u_local::AbstractVector)
    ndof = size(S, 2)
    length(u_local) == ndof || throw(
        DimensionMismatch(
            "StressTensorFun: expected $ndof local displacement entries, got $(length(u_local)).",
        ),
    )
    Tout = promote_type(eltype(S), eltype(u_local))
    σ = zeros(Tout, 3, 3)
    for col in axes(S, 2)
        uj = u_local[col]
        iszero(uj) && continue
        for row in axes(S, 1)
            i = (row - 1) % 3 + 1
            j = (row - 1) ÷ 3 + 1
            σ[i, j] += S[row, col] * uj
        end
    end
    return σ
end

function _stress_from_map_global(
    S::AbstractMatrix, u_global::AbstractVector, cell_dofs, cellidx::Integer
)
    Tout = promote_type(eltype(S), eltype(u_global))
    σ = zeros(Tout, 3, 3)
    for col in axes(S, 2)
        uj = u_global[cell_dofs[col, cellidx]]
        iszero(uj) && continue
        for row in axes(S, 1)
            i = (row - 1) % 3 + 1
            j = (row - 1) ÷ 3 + 1
            σ[i, j] += S[row, col] * uj
        end
    end
    return σ
end

function (f::StressTensorFun)(dofs::DisplacementResult)
    cell_dofs = f.problem.metadata.cell_dofs
    n = length(f.stress_maps)
    T = promote_type(eltype(f.stress_maps[1]), eltype(dofs.u))
    out = Vector{Matrix{T}}(undef, n)
    for cellidx in 1:n
        out[cellidx] = _stress_from_map_global(
            f.stress_maps[cellidx], dofs.u, cell_dofs, cellidx
        )
    end
    return out
end

function ChainRulesCore.rrule(f::StressTensorFun, dofs::DisplacementResult)
    y = f(dofs)
    cell_dofs = f.problem.metadata.cell_dofs
    maps = f.stress_maps
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return NoTangent(), ZeroTangent()
        length(Δ) == length(maps) || throw(
            DimensionMismatch(
                "StressTensorFun rrule: expected $(length(maps)) stress cotangents, got $(length(Δ)).",
            ),
        )
        T = promote_type(eltype(dofs.u), eltype(maps[1]))
        for cellidx in eachindex(maps)
            Δcell = Δ[cellidx]
            Δcell isa ChainRulesCore.AbstractZero ||
                (T = promote_type(T, eltype(Δcell)))
        end
        Δu = zeros(T, length(dofs.u))
        for cellidx in eachindex(maps)
            Δcell = Δ[cellidx]
            Δcell isa ChainRulesCore.AbstractZero && continue
            Δcell isa AbstractMatrix || throw(
                ArgumentError(
                    "StressTensorFun rrule: expected matrix stress cotangents, got $(typeof(Δcell)).",
                ),
            )
            S = maps[cellidx]
            for col in axes(S, 2)
                acc = zero(T)
                for row in axes(S, 1)
                    j = (row - 1) ÷ 3 + 1
                    i = (row - 1) % 3 + 1
                    acc += S[row, col] * Δcell[i, j]
                end
                Δu[cell_dofs[col, cellidx]] += acc
            end
        end
        return NoTangent(), Tangent{typeof(dofs)}(; u=Δu)
    end
end

"""
    ElementStressTensorFun(solver::AbstractFEASolver)

Element stress tensor operator that also stores per-element metadata for use
in stress-constrained optimization and ML applications.
"""
mutable struct ElementStressTensorFun{T,Ts<:StressTensorFun{T},Tc1,Tc2} <:
               AbstractFunction{T}
    stress_tensor::Ts
    cell::Tc1
    cellidx::Tc2
end
function Base.getindex(f::StressTensorFun, cellidx)
    return ElementStressTensorFun(f, f.cells[cellidx], cellidx)
end

function Ferrite.reinit!(s::ElementStressTensorFun, cellidx)
    reinit!(s.stress_tensor, cellidx)
    s.cellidx = cellidx
    s.cell = s.stress_tensor.cells[cellidx]
    return s
end
function ChainRulesCore.rrule(::typeof(reinit!), st::ElementStressTensorFun, cellidx)
    return reinit!(st, cellidx), _ -> begin
        (NoTangent(), NoTangent(), NoTangent())
    end
end

function _element_stress_tensor(f::ElementStressTensorFun, u::DisplacementResult)
    st = f.stress_tensor
    S = st.stress_maps[f.cellidx]
    ndof = size(S, 2)
    length(u.u) == ndof || throw(
        DimensionMismatch(
            "ElementStressTensorFun: expected $ndof local element displacements, got $(length(u.u)).",
        ),
    )
    return _stress_from_map_local(S, u.u)
end

function _element_stress_tensor_global(f::ElementStressTensorFun, u::DisplacementResult)
    st = f.stress_tensor
    ndofs_total = ndofs(st.problem.ch.dh)
    length(u.u) == ndofs_total || throw(
        DimensionMismatch(
            "ElementStressTensorFun: expected a global displacement vector of length $ndofs_total, got $(length(u.u)).",
        ),
    )
    return _stress_from_map_global(
        st.stress_maps[f.cellidx], u.u, st.problem.metadata.cell_dofs, f.cellidx
    )
end

function (f::ElementStressTensorFun)(u::DisplacementResult; element_dofs=false)
    return element_dofs ? _element_stress_tensor(f, u) : _element_stress_tensor_global(f, u)
end

function ChainRulesCore.rrule(
    ::typeof(_element_stress_tensor), f::ElementStressTensorFun, u::DisplacementResult
)
    y = _element_stress_tensor(f, u)
    S = f.stress_tensor.stress_maps[f.cellidx]
    ndof = size(S, 2)
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return (NoTangent(), NoTangent(), ZeroTangent())
        Δ isa AbstractMatrix || throw(
            ArgumentError(
                "_element_stress_tensor rrule: expected a matrix cotangent, got $(typeof(Δ)).",
            ),
        )
        Tout = promote_type(eltype(S), eltype(u.u), eltype(Δ))
        Δu = Vector{Tout}(undef, ndof)
        for col in axes(S, 2)
            acc = zero(Tout)
            for row in axes(S, 1)
                i = (row - 1) % 3 + 1
                j = (row - 1) ÷ 3 + 1
                acc += S[row, col] * Δ[i, j]
            end
            Δu[col] = acc
        end
        return NoTangent(), NoTangent(), Tangent{typeof(u)}(; u=Δu)
    end
end

function ChainRulesCore.rrule(
    ::typeof(_element_stress_tensor_global),
    f::ElementStressTensorFun,
    u::DisplacementResult,
)
    y = _element_stress_tensor_global(f, u)
    st = f.stress_tensor
    S = st.stress_maps[f.cellidx]
    cell_dofs = st.problem.metadata.cell_dofs
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return (NoTangent(), NoTangent(), ZeroTangent())
        Δ isa AbstractMatrix || throw(
            ArgumentError(
                "_element_stress_tensor_global rrule: expected a matrix cotangent, got $(typeof(Δ)).",
            ),
        )
        Tout = promote_type(eltype(S), eltype(u.u), eltype(Δ))
        Δu = zeros(Tout, length(u.u))
        for col in axes(S, 2)
            acc = zero(Tout)
            for row in axes(S, 1)
                i = (row - 1) % 3 + 1
                j = (row - 1) ÷ 3 + 1
                acc += S[row, col] * Δ[i, j]
            end
            Δu[cell_dofs[col, f.cellidx]] += acc
        end
        return NoTangent(), NoTangent(), Tangent{typeof(u)}(; u=Δu)
    end
end

struct ElementStressTensorKernelFun{T,Tc} <: AbstractFunction{T}
    E::T
    ν::T
    λ::T
    two_mu::T
    q_point::Int
    a::Int
    cellvalues::Tc
    dim::Int
    planestress::Bool
end
function ElementStressTensorKernelFun(
    E, ν, q_point, a, cellvalues, dim, planestress::Bool=false
)
    T = promote_type(typeof(float(E)), typeof(float(ν)))
    Et = convert(T, E)
    νt = convert(T, ν)
    λ = if planestress
        Et * νt / (one(T) - νt^2)
    else
        Et * νt / ((one(T) + νt) * (one(T) - 2 * νt))
    end
    two_mu = Et / (one(T) + νt)
    return ElementStressTensorKernelFun{T,typeof(cellvalues)}(
        Et, νt, λ, two_mu, q_point, a, cellvalues, dim, planestress
    )
end

function (f::ElementStressTensorKernelFun)(u::DisplacementResult)
    @unpack λ, two_mu, q_point, a, cellvalues, dim = f
    dim in (2, 3) ||
        throw(ArgumentError("ElementStressTensorKernelFun: expected dim 2 or 3, got $dim."))
    u_vec = u.u
    length(u_vec) == dim || throw(
        DimensionMismatch(
            "ElementStressTensorKernelFun: expected $dim nodal displacement components, got $(length(u_vec)).",
        ),
    )
    ∇ϕ = shape_gradient(cellvalues, q_point, a)
    T = promote_type(eltype(u_vec), typeof(λ), typeof(two_mu))
    σ = zeros(T, 3, 3)
    tr = zero(T)
    for i in 1:dim
        tr += u_vec[i] * ∇ϕ[i]
    end
    for j in 1:dim, i in 1:dim
        εij = (u_vec[i] * ∇ϕ[j] + ∇ϕ[i] * u_vec[j]) / 2
        σ[i, j] = (i == j ? convert(T, λ) * tr : zero(T)) + convert(T, two_mu) * εij
    end
    dim == 2 && !f.planestress && (σ[3, 3] = convert(T, λ) * tr)
    return σ
end

function ChainRulesCore.rrule(f::ElementStressTensorKernelFun, u::DisplacementResult)
    y = f(u)
    ∇ϕ = shape_gradient(f.cellvalues, f.q_point, f.a)
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        Δ isa AbstractMatrix || throw(
            ArgumentError(
                "ElementStressTensorKernelFun rrule: expected a matrix cotangent, got $(typeof(Δ)).",
            ),
        )
        dim = f.dim
        T = promote_type(eltype(Δ), eltype(u.u), typeof(f.λ), typeof(f.two_mu))
        trΔ = if dim == 2 && !f.planestress
            Δ[1, 1] + Δ[2, 2] + Δ[3, 3]
        else
            sum(Δ[i, i] for i in 1:dim)
        end
        Δu = zeros(T, dim)
        for k in 1:dim
            s = zero(T)
            for j in 1:dim
                s += (Δ[k, j] + Δ[j, k]) * ∇ϕ[j]
            end
            Δu[k] = convert(T, f.λ) * ∇ϕ[k] * trΔ + (convert(T, f.two_mu) / 2) * s
        end
        return NoTangent(), Tangent{typeof(u)}(; u=Δu)
    end
end

function tensor_kernel(f::StressTensorFun, quad, basef)
    return ElementStressTensorKernelFun(
        TopOptProblems.getE(f.problem),
        TopOptProblems.getν(f.problem),
        quad,
        basef,
        f.cellvalues,
        TopOptProblems.getdim(f.problem),
        TopOptProblems.getplanestress(f.problem),
    )
end
function tensor_kernel(f::ElementStressTensorFun, quad, basef)
    return tensor_kernel(f.stress_tensor, quad, basef)
end

"""
    von_mises(σ::AbstractMatrix)

Compute the von Mises equivalent stress from a 3×3 symmetric stress tensor.
The full 3D formula is used:

```
σ_vm = sqrt(½[(σxx-σyy)² + (σyy-σzz)² + (σzz-σxx)²] + 3(σxy² + σyz² + σzx²))
```

For plane-strain 2D problems the stress tensor includes
`σzz = λ·(εxx + εyy)`, so the out-of-plane term contributes. For plane-stress
2D problems `σzz = 0`, and the same formula reduces to the plane-stress von
Mises expression. See [Bathe1996](@cite) §4.2 and
[DuysinxBendsoe1998](@cite).
"""
function von_mises(σ::AbstractMatrix)
    if size(σ) == (3, 3)
        t1 = ((σ[1, 1] - σ[2, 2])^2 + (σ[2, 2] - σ[3, 3])^2 + (σ[3, 3] - σ[1, 1])^2) / 2
        t2 = 3 * (σ[1, 2]^2 + σ[2, 3]^2 + σ[3, 1]^2)
    else
        throw(
            ArgumentError(
                "Unsupported stress tensor size $(size(σ)). Expected 3×3 (2D plane stress/plane strain or full 3D).",
            ),
        )
    end
    return sqrt(t1 + t2)
end

function _stress_components_from_map(
    S::AbstractMatrix, u_global::AbstractVector, cell_dofs, cellidx::Integer
)
    Tout = promote_type(eltype(S), eltype(u_global))
    s11 = zero(Tout)
    s22 = zero(Tout)
    s33 = zero(Tout)
    s12 = zero(Tout)
    s23 = zero(Tout)
    s31 = zero(Tout)
    for col in axes(S, 2)
        uj = u_global[cell_dofs[col, cellidx]]
        iszero(uj) && continue
        s11 += S[1, col] * uj
        s22 += S[5, col] * uj
        s33 += S[9, col] * uj
        s12 += S[4, col] * uj
        s23 += S[8, col] * uj
        s31 += S[3, col] * uj
    end
    return s11, s22, s33, s12, s23, s31
end

function _von_mises_from_map_global(
    f::StressTensorFun, u_global::AbstractVector, cellidx::Integer
)
    S = f.stress_maps[cellidx]
    s11, s22, s33, s12, s23, s31 = _stress_components_from_map(
        S, u_global, f.problem.metadata.cell_dofs, cellidx
    )
    t1 = ((s11 - s22)^2 + (s22 - s33)^2 + (s33 - s11)^2) / 2
    t2 = 3 * (s12^2 + s23^2 + s31^2)
    return sqrt(t1 + t2)
end

function ChainRulesCore.rrule(
    ::typeof(_von_mises_from_map_global),
    f::StressTensorFun,
    u_global::AbstractVector,
    cellidx::Integer,
)
    y = _von_mises_from_map_global(f, u_global, cellidx)
    S = f.stress_maps[cellidx]
    cell_dofs = f.problem.metadata.cell_dofs
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero &&
            return (NoTangent(), NoTangent(), ZeroTangent(), NoTangent())
        s11, s22, s33, s12, s23, s31 = _stress_components_from_map(
            S, u_global, cell_dofs, cellidx
        )
        T = promote_type(eltype(S), eltype(u_global), typeof(y), typeof(Δ))
        Δu = zeros(T, length(u_global))
        if !iszero(y)
            inv2y = inv(convert(T, 2) * convert(T, y))
            g11 = inv2y * (2 * s11 - s22 - s33)
            g22 = inv2y * (2 * s22 - s11 - s33)
            g33 = inv2y * (2 * s33 - s11 - s22)
            g12 = inv2y * (6 * s12)
            g23 = inv2y * (6 * s23)
            g31 = inv2y * (6 * s31)
            for col in axes(S, 2)
                coeff =
                    S[1, col] * g11 +
                    S[5, col] * g22 +
                    S[9, col] * g33 +
                    S[4, col] * g12 +
                    S[8, col] * g23 +
                    S[3, col] * g31
                Δu[cell_dofs[col, cellidx]] += Δ * coeff
            end
        end
        return NoTangent(), NoTangent(), Δu, NoTangent()
    end
end

"""
    von_mises_stress_function(solver::AbstractFEASolver; stress_exponent=0)

Return a function that computes the element-wise von Mises stress from the
design. Applies the penalty and interpolation, solves the FEA system, and
computes the von Mises stress for each element using the base Young's modulus.

Call as `σv = σvf(PseudoDensities(x))`. Returns a vector of von Mises stress
values, one per element.

With `stress_exponent = 0` (default) the returned stress is the microscopic
stress `σ = C_0 : ε` of [DuysinxBendsoe1998](@cite), which is finite at zero
density and therefore exhibits the stress-singularity phenomenon: optimal
designs with vanishing members are unreachable for gradient-based optimizers.
With `stress_exponent = q > 0` the returned stress is the relaxed (penalized)
stress `σ̃_e = ρ_e^q σ_e`, where `ρ_e` is the physical density
(`xmin + (1 - xmin) x_e`). The relaxation acts on the physical density, not
the penalized stiffness density, so it is independent of the SIMP penalty and
of the `PENALTY_BEFORE_INTERPOLATION` preference; the `xmin` floor keeps `ρ_e^q`
finite and differentiable at zero density. Because `σ̃_e → 0` as `ρ_e → 0`,
low-density elements automatically satisfy any stress bound, which removes the
singular optima. `q = 0.5` with SIMP stiffness exponent `p = 3` is the choice of
[Le2010](@cite); the equivalent constraint-side formulation is the qp-approach
of [Bruggi2008](@cite) with relaxation `ε_qp = p - q`. See also
[ChengGuo1997](@cite) for the alternative ε-relaxation (available here as
[`epsilon_relaxed`](@ref)) and [Verbart2017](@cite) for a review of both.
"""
function von_mises_stress_function(solver::AbstractFEASolver; stress_exponent=0)
    st = StressTensorFun(solver)
    dp = DisplacementFun(solver)
    ncells = length(st.stress_maps)
    if iszero(stress_exponent)
        return x -> begin
            u = dp(x)
            return map(ci -> _von_mises_from_map_global(st, u.u, ci), 1:ncells)
        end
    end
    xmin = solver.xmin
    return x -> begin
        u = dp(x)
        ρ = density.(x.x, xmin)
        return map(1:ncells) do ci
            return ρ[ci]^stress_exponent * _von_mises_from_map_global(st, u.u, ci)
        end
    end
end
