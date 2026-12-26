const SENS_FILTER_SCHEMES = (:plain, :sigmund, :sigmund_volume, :borrvall, :bilateral)

"""
    SensFilterFun(solver; rmin, kernel=:two_stage, scheme=:plain, ε=1e-3, σr=1.0)

Sensitivity filter with radius `rmin` [Sigmund1997](@cite), [SigmundPetersson1998](@cite):
the forward map is the identity, and the gradient that flows back through it
is replaced by a weighted average of the neighbouring sensitivities. The
modified gradient is a heuristic, not the gradient of any known function
[Sigmund2007](@cite); use it with optimality-criteria or BESO-type updates
rather than with line searches.

`kernel` selects the weights `w_ei` (see [`AbstractFilterKernel`](@ref);
default `:two_stage`, the BESO filter of [HuangXie2010](@cite)) and `scheme`
how they are combined. With `Ĥ` the row-normalized weights
`Ĥ_ei = w_ei / Σ_k w_ek` (for `:two_stage` and `:helmholtz` the kernel's own
normalized operator) and `∂f/∂ρ` the incoming sensitivities:

| `scheme` | filtered `∂f/∂ρ_e` | source |
|---|---|---|
| `:plain` (default) | `Σ_i Ĥ_ei ∂f/∂ρ_i` | [Sigmund2001b](@cite); [Sigmund2007](@cite) eq. (31); with `:constant` the mean filter, eq. (32); with `:two_stage` [HuangXie2010](@cite) |
| `:sigmund` | `Σ_i Ĥ_ei ρ_i ∂f/∂ρ_i / max(ρ_e, ε)` | [Sigmund1997](@cite); [Sigmund2007](@cite) eq. (16) |
| `:sigmund_volume` | `v_e Σ_i Ĥ_ei ρ_i (∂f/∂ρ_i)/v_i / max(ρ_e, ε)` | [Sigmund2007](@cite) eq. (17), for meshes with varying element volume |
| `:borrvall` | `Σ_i w_ei ρ_i ∂f/∂ρ_i / max(Σ_i w_ei ρ_i, ε)` | [Borrvall2001](@cite); [Sigmund2007](@cite) eq. (30) |
| `:bilateral` | `Σ_i w_ei w̃_ei v_i ∂f/∂ρ_i / Σ_i w_ei w̃_ei v_i`, `w̃_ei = exp(−½((∂f/∂ρ_i − ∂f/∂ρ_e)/(σr s))²)` | [WangWang2005](@cite); [Sigmund2007](@cite) eqs. (33)–(34) |

`:sigmund` with `kernel=:cone` is the filter of the 99- and 88-line codes
[Sigmund2001](@cite), [Andreassen2011](@cite) (`ε = 10⁻³`); with
`kernel=:helmholtz` it is the PDE sensitivity filter of
[LazarovSigmund2011](@cite). For `:bilateral`, `σr ∈ (0, 1]` is relative to
the sensitivity scale `s = max_i |∂f/∂ρ_i|` (our normalization; the paper
leaves the scaling implicit) and the kernel must be element based (`:cone`,
`:gaussian`, `:constant`; [WangWang2005](@cite) use `GaussianKernel(0.5)`).

The schemes other than `:plain` and `:bilateral` depend on the design `ρ`:
call `gradient!(out, flt, dy, ρ)`. The pullback of `y = flt(PseudoDensities(ρ))`
supplies `ρ` itself. These schemes are for continuous designs (optimality
criteria); `BESO` and `GESO` work on binary designs and accept
only `:plain` and `:bilateral`. Pass `metadata=FilterMetadata(solver, rmin, TI)` to reuse
metadata with a [`DensityFilterFun`](@ref) (two-stage kernel only).
"""
struct SensFilterFun{
    T,
    TV<:AbstractVector{T},
    TE<:ElementFEAInfo,
    TM<:FilterMetadata,
    TJ<:AbstractMatrix{T},
    TK<:AbstractFilterKernel,
    TW,
} <: AbstractSensFilter
    elementinfo::TE
    metadata::TM
    rmin::T
    nodal_grad::TV
    cell_weights::TV
    operator::TJ
    kernel::TK
    scheme::Symbol
    ε::T
    σr::T
    weights::TW
end
function SensFilterFun(
    elementinfo, metadata, rmin, nodal_grad, cell_weights, operator::AbstractMatrix{T}
) where {T}
    return SensFilterFun(
        elementinfo,
        metadata,
        rmin,
        nodal_grad,
        cell_weights,
        operator,
        TwoStageKernel(),
        :plain,
        T(1e-3),
        one(T),
        nothing,
    )
end
function Base.show(io::IO, ::MIME{Symbol("text/plain")}, f::SensFilterFun)
    return println(
        io, "TopOpt sensitivity filter ($(nameof(typeof(f.kernel))), :$(f.scheme))"
    )
end
Nonconvex.NonconvexCore.getdim(cf::SensFilterFun) = length(cf.elementinfo.cellvolumes)

function SensFilterFun(
    solver::AbstractFEASolver;
    rmin,
    metadata=nothing,
    kernel=:two_stage,
    scheme::Symbol=:plain,
    ε=1e-3,
    σr=1.0,
)
    return SensFilterFun(solver, rmin; metadata, kernel, scheme, ε, σr)
end
function SensFilterFun(
    solver::TS,
    rmin::Real,
    (::Type{TI})=Int;
    metadata=nothing,
    kernel=:two_stage,
    scheme::Symbol=:plain,
    ε=1e-3,
    σr=1.0,
) where {TI<:Integer,TS<:AbstractFEASolver}
    T = eltype(solver.elementinfo.cellvolumes)
    rmin_t = convert(T, rmin)
    rmin_t > 0 || throw(ArgumentError("SensFilterFun: rmin must be positive, got $rmin."))
    scheme in SENS_FILTER_SCHEMES || throw(
        ArgumentError(
            "SensFilterFun: unknown scheme :$scheme. Use one of $(join(":" .* string.(SENS_FILTER_SCHEMES), ", ")).",
        ),
    )
    isfinite(ε) && ε > 0 ||
        throw(ArgumentError("SensFilterFun: ε must be positive, got $ε."))
    isfinite(σr) && σr > 0 ||
        throw(ArgumentError("SensFilterFun: σr must be positive, got $σr."))
    k = filter_kernel(kernel)
    elementinfo = solver.elementinfo
    grid = solver.problem.ch.dh.grid
    nnodes = getnnodes(grid)
    nodal_grad = zeros(T, nnodes)
    if !(k isa TwoStageKernel)
        metadata === nothing || throw(
            ArgumentError("SensFilterFun: `metadata` applies only to kernel=:two_stage."),
        )
        weights = nothing
        operator = if k isa HelmholtzKernel
            scheme in (:borrvall, :bilateral) && throw(
                ArgumentError(
                    "SensFilterFun: scheme :$scheme needs element weights; use kernel :cone, :gaussian or :constant.",
                ),
            )
            HelmholtzFilterOperator(solver.problem, rmin_t)
        else
            W = element_weight_matrix(solver.problem, rmin_t, k)
            weights = W
            Diagonal(inv.(vec(sum(W; dims=2)))) * W
        end
        meta = FilterMetadata(T, TI)
        meta = FilterMetadata(
            meta.cell_neighbouring_nodes,
            meta.cell_node_weights,
            meta.node_cell_weights,
            rmin_t,
            operator,
        )
        cell_weights = _node_cell_weights(elementinfo, elementinfo.metadata.node_cells)
        return SensFilterFun(
            elementinfo,
            meta,
            rmin_t,
            nodal_grad,
            cell_weights,
            operator,
            k,
            scheme,
            convert(T, ε),
            convert(T, σr),
            weights,
        )
    end
    scheme in (:borrvall, :bilateral) && throw(
        ArgumentError(
            "SensFilterFun: scheme :$scheme needs element weights; use kernel :cone, :gaussian or :constant.",
        ),
    )
    metadata_t = if metadata === nothing
        FilterMetadata(solver, rmin_t, TI)
    else
        _validate_filter_metadata(solver, metadata, rmin_t)
    end
    cell_weights = if length(metadata_t.node_cell_weights) == nnodes
        copy(metadata_t.node_cell_weights)
    else
        _node_cell_weights(elementinfo, elementinfo.metadata.node_cells)
    end
    operator = if metadata_t.operator === nothing
        _build_filter_matrix(elementinfo, metadata_t)
    else
        metadata_t.operator
    end
    return SensFilterFun(
        elementinfo,
        metadata_t,
        rmin_t,
        nodal_grad,
        cell_weights,
        operator,
        k,
        scheme,
        convert(T, ε),
        convert(T, σr),
        nothing,
    )
end

function (cf::SensFilterFun)(x::PseudoDensities{I,P}) where {I,P}
    return PseudoDensities{I,P,true}(x.x)
end

"""
    design_dependent(flt::SensFilterFun)

Whether the filtered sensitivities depend on the design (schemes `:sigmund`,
`:sigmund_volume`, `:borrvall`), so that `gradient!` needs the design.
"""
design_dependent(cf::SensFilterFun) = cf.scheme in (:sigmund, :sigmund_volume, :borrvall)

function _check_sens_dims(out, cf, dy)
    ndims(out) == ndims(dy) || throw(
        DimensionMismatch(
            "SensFilterFun gradient!: out and dy must have the same number of dimensions.",
        ),
    )
    size(out, 1) == size(cf.operator, 1) || throw(
        DimensionMismatch(
            "SensFilterFun gradient!: out has first dimension $(size(out, 1)), expected $(size(cf.operator, 1)).",
        ),
    )
    size(dy, 1) == size(cf.operator, 2) || throw(
        DimensionMismatch(
            "SensFilterFun gradient!: dy has first dimension $(size(dy, 1)), expected $(size(cf.operator, 2)).",
        ),
    )
    for d in 2:ndims(out)
        size(out, d) == size(dy, d) || throw(
            DimensionMismatch(
                "SensFilterFun gradient!: trailing dimensions of out $(size(out)[2:end]) and dy $(size(dy)[2:end]) must match.",
            ),
        )
    end
    return nothing
end

function gradient!(out::AbstractVecOrMat, cf::SensFilterFun, dy::AbstractVecOrMat)
    design_dependent(cf) && throw(
        ArgumentError(
            "SensFilterFun with scheme :$(cf.scheme) depends on the design; call gradient!(out, filter, dy, x).",
        ),
    )
    return gradient!(out, cf, dy, nothing)
end

"""
    gradient!(out, flt::SensFilterFun, dy, x)

Filtered sensitivities of `dy` at the design `x` (see [`SensFilterFun`](@ref)
for the schemes). `x` may be `nothing` for the design-independent schemes.
"""
function gradient!(out::AbstractVecOrMat, cf::SensFilterFun, dy::AbstractVecOrMat, x)
    _check_sens_dims(out, cf, dy)
    scheme = cf.scheme
    if scheme === :plain
        mul!(out, cf.operator, dy)
        return out
    elseif scheme === :bilateral
        _bilateral_sens!(out, cf, dy)
        return out
    end
    x === nothing && throw(
        ArgumentError(
            "SensFilterFun with scheme :$scheme depends on the design; pass the design x.",
        ),
    )
    ρ = x isa PseudoDensities ? x.x : x
    length(ρ) == size(cf.operator, 2) || throw(
        DimensionMismatch(
            "SensFilterFun gradient!: x has length $(length(ρ)), expected $(size(cf.operator, 2)).",
        ),
    )
    ε = cf.ε
    if scheme === :sigmund
        mul!(out, cf.operator, ρ .* dy)
        out ./= max.(ρ, ε)
    elseif scheme === :sigmund_volume
        v = cf.elementinfo.cellvolumes
        mul!(out, cf.operator, ρ .* dy ./ v)
        out .*= v ./ max.(ρ, ε)
    else # :borrvall
        mul!(out, cf.operator, ρ .* dy)
        out ./= max.(cf.operator * ρ, ε)
    end
    return out
end

# Bilateral sensitivity filter, Sigmund (2007) eqs. (33)–(34), for each column of dy.
function _bilateral_sens!(out::AbstractVecOrMat, cf::SensFilterFun, dy::AbstractVecOrMat)
    W = cf.weights
    v = cf.elementinfo.cellvolumes
    Wt = sparse(W')  # column e of Wt holds the neighbours of e
    rows, vals = rowvals(Wt), nonzeros(Wt)
    for col in axes(dy, 2)
        g = view(dy, :, col)
        s = maximum(abs, g)
        σ = cf.σr * (iszero(s) ? one(s) : s)
        for e in axes(dy, 1)
            num = zero(eltype(out))
            den = zero(eltype(out))
            for k in nzrange(Wt, e)
                i = rows[k]
                a = vals[k] * exp(-((g[i] - g[e]) / σ)^2 / 2) * v[i]
                num += a * g[i]
                den += a
            end
            out[e, col] = num / den
        end
    end
    return out
end

function ChainRulesCore.rrule(cf::SensFilterFun, x::PseudoDensities)
    y = cf(x)
    return y,
    Δ -> begin
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), ZeroTangent())
        Δx = hasproperty(Δ, :x) ? Δ.x : Δ
        Tout = promote_type(eltype(x.x), eltype(Δx), eltype(cf.operator))
        newΔ = similar(x.x, Tout)
        gradient!(newΔ, cf, Δx, x.x)
        return (NoTangent(), Tangent{typeof(x)}(; x=newΔ))
    end
end

function update_nodal_grad!(
    nodal_grad::AbstractVector, node_cells, cell_weights, cells, cellvolumes, grad
)
    T = eltype(nodal_grad)
    for n in eachindex(nodal_grad)
        nodal_grad[n] = zero(T)
        cell_weights[n] = zero(T)
        r = node_cells.offsets[n]:(node_cells.offsets[n + 1] - 1)
        for i in r
            c = node_cells.values[i][1]
            w = cellvolumes[c]
            cell_weights[n] += w
            nodal_grad[n] += w * grad[c]
        end
    end
    return nodal_grad
end

function normalize_grad!(nodal_grad::AbstractVector, cell_weights)
    for n in eachindex(nodal_grad)
        if cell_weights[n] > 0
            nodal_grad[n] /= cell_weights[n]
        end
    end
    return nodal_grad
end

function update_grad!(
    grad::AbstractVector, cell_neighbouring_nodes, cell_node_weights, nodal_grad
)
    for i in 1:(length(cell_neighbouring_nodes.offsets) - 1)
        nodes = cell_neighbouring_nodes[i]
        if length(nodes) == 0
            continue
        end
        weights = cell_node_weights[i]
        grad[i] = dot(view(nodal_grad, nodes), weights) / sum(weights)
    end

    return nothing
end
