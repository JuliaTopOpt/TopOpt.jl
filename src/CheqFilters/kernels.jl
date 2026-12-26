# Weighting kernels of the density and sensitivity filters.
#
# The element-based kernels follow the catalogue of Sigmund (2007),
# "Morphology-based black and white filters for topology optimization",
# Struct. Multidisc. Optim. 33:401–424, Sect. 3: the neighbourhood of element
# e is N_e = {i : ‖x_i − x_e‖ ≤ R} (element centroids, eq. 8), and the weight
# w(x_i) is linearly decaying (eq. 13), Gaussian (eq. 14) or constant (eq. 15).

"""
    AbstractFilterKernel

Weighting scheme of a density or sensitivity filter. Concrete kernels:

| kernel | weight of element `i` in the filter of element `e` | source |
|---|---|---|
| [`TwoStageKernel`](@ref) | element → node → element average, nodal weights `max(R − ‖node − x_e‖, 0)` | [HuangXie2010](@cite) |
| [`ConeKernel`](@ref) | `R − ‖x_i − x_e‖` | [BrunsTortorelli2001](@cite), [Bourdin2001](@cite) |
| [`GaussianKernel`](@ref) | `exp(−½ (‖x_i − x_e‖/σ)²)`, `σ = σ_ratio · R`, truncated at `R` | [BrunsTortorelli2003](@cite) (σ = R/3), [WangWang2005](@cite) (σ = R/2) |
| [`ConstantKernel`](@ref) | `1` | [Sigmund2007](@cite) eq. (15) |
| [`HelmholtzKernel`](@ref) | implicit: solve `−r²∇²ρ̃ + ρ̃ = ρ`, `r = R/(2√3)` | [LazarovSigmund2011](@cite), [Andreassen2011](@cite) |

The element-centroid kernels (cone, Gaussian, constant) use the neighbourhood
`N_e = {i : ‖x_i − x_e‖ ≤ R}` of [Sigmund2007](@cite), eq. (8), and only
elements inside the mesh (no padding at the boundary).

Filters accept a kernel instance or one of the symbols `:two_stage`, `:cone`,
`:gaussian`, `:constant`, `:helmholtz` (see [`filter_kernel`](@ref)).
"""
abstract type AbstractFilterKernel end

"""
    TwoStageKernel()

The BESO filter of [HuangXie2010](@cite): element values are first averaged
onto the nodes (weighted by element volume), then each element takes the
average of the nodes within `R` of its centroid with weights
`max(R − ‖node − x_e‖, 0)`. Its footprint is wider than that of
[`ConeKernel`](@ref) with the same `R`. This is the default of
[`DensityFilterFun`](@ref) and [`SensFilterFun`](@ref).
"""
struct TwoStageKernel <: AbstractFilterKernel end

"""
    ConeKernel()

Linearly decaying ("cone" or "hat") weights `w = R − ‖x_i − x_e‖` on element
centroids, the classic density filter of [BrunsTortorelli2001](@cite) and
[Bourdin2001](@cite) and the weight of the original sensitivity filter of
[Sigmund1997](@cite); eq. (13) of [Sigmund2007](@cite). This is the filter of
the 88-line code [Andreassen2011](@cite).
"""
struct ConeKernel <: AbstractFilterKernel end

"""
    GaussianKernel(σ_ratio=1/3)

Gaussian ("bell-shaped") weights `w = exp(−½ (‖x_i − x_e‖/σ)²)` with
`σ = σ_ratio · R`, truncated at `R`; eq. (14) of [Sigmund2007](@cite).
[BrunsTortorelli2003](@cite) use `σ = R/3` (the default) and
[WangWang2005](@cite) use `σ = R/2` (`GaussianKernel(0.5)`).
"""
struct GaussianKernel{T<:Real} <: AbstractFilterKernel
    σ_ratio::T
    function GaussianKernel{T}(σ_ratio) where {T}
        isfinite(σ_ratio) && σ_ratio > 0 ||
            throw(ArgumentError("GaussianKernel: σ_ratio must be positive, got $σ_ratio."))
        return new{T}(σ_ratio)
    end
end
GaussianKernel(σ_ratio::Real=1 / 3) = GaussianKernel{typeof(float(σ_ratio))}(σ_ratio)

"""
    ConstantKernel()

Constant weights `w = 1` over the neighbourhood (a moving average); eq. (15)
of [Sigmund2007](@cite). With a sensitivity filter without density weighting
it gives the "mean sensitivity filter", eq. (32). It is also the weighting of
the morphology filters (eqs. 18–19).
"""
struct ConstantKernel <: AbstractFilterKernel end

"""
    HelmholtzKernel()

The PDE filter of [LazarovSigmund2011](@cite): the filtered field is the
solution of the Helmholtz-type equation `−r²∇²ρ̃ + ρ̃ = ρ` with homogeneous
Neumann boundary conditions, discretized with the problem's own mesh and
linear shape functions, and the element value is the element average of the
nodal solution. The length parameter is `r = R/(2√3)`, which matches the
classic cone filter of radius `R` [Andreassen2011](@cite), eq. (17). The
operator is applied with a sparse Cholesky factorization instead of being
formed explicitly. Because the element values are projected onto
the nodal shape functions and averaged back, the filter smooths slightly
even as `r → 0`; it is never the identity.
"""
struct HelmholtzKernel <: AbstractFilterKernel end

"""
    filter_kernel(k)

Return the [`AbstractFilterKernel`](@ref) for `k`, which is a kernel instance or
one of `:two_stage`, `:cone`, `:gaussian`, `:constant`, `:helmholtz` (alias
`:pde`).
"""
filter_kernel(k::AbstractFilterKernel) = k
function filter_kernel(k::Symbol)
    k === :two_stage && return TwoStageKernel()
    k === :cone && return ConeKernel()
    k === :gaussian && return GaussianKernel()
    k === :constant && return ConstantKernel()
    (k === :helmholtz || k === :pde) && return HelmholtzKernel()
    return throw(
        ArgumentError(
            "Unknown filter kernel :$k. Use :two_stage, :cone, :gaussian, :constant or :helmholtz.",
        ),
    )
end
filter_kernel(k) = throw(ArgumentError("Unknown filter kernel $k."))

_kernel_weight(::ConeKernel, d, R) = R - d
_kernel_weight(k::GaussianKernel, d, R) = exp(-(d / (k.σ_ratio * R))^2 / 2)
_kernel_weight(::ConstantKernel, d, R) = one(d)

function _cell_centroids(problem)
    grid = problem.ch.dh.grid
    T = eltype(first(grid.nodes).x)
    return [
        begin
            xs = cell.nodes
            sum(grid.nodes[n].x for n in xs) / length(xs)
        end for cell in grid.cells
    ]
end

"""
    element_weight_matrix(problem, rmin, kernel)

Sparse `nel × nel` matrix `W` with `W[e, i] = w(‖x_i − x_e‖)` for the elements
`i` in the neighbourhood `N_e = {i : ‖x_i − x_e‖ ≤ rmin}` of element `e`
(centroid distances; [Sigmund2007](@cite), eq. 8), for an element-centroid
kernel (`ConeKernel`, `GaussianKernel` or `ConstantKernel`). The neighbourhood
is found by a breadth-first search over elements that share nodes, so it only
contains elements reachable through the mesh. Entries with zero weight (the
cone at distance exactly `rmin`) are dropped; `W[e, e] > 0` always.
"""
function element_weight_matrix(problem, rmin::Real, kernel::AbstractFilterKernel)
    kernel isa Union{ConeKernel,GaussianKernel,ConstantKernel} || throw(
        ArgumentError(
            "element_weight_matrix needs an element-centroid kernel, got $kernel."
        ),
    )
    grid = problem.ch.dh.grid
    node_cells = problem.metadata.node_cells
    centroids = _cell_centroids(problem)
    T = promote_type(typeof(float(rmin)), eltype(first(centroids)))
    R = convert(T, rmin)
    R > 0 || throw(ArgumentError("Filter radius rmin must be positive, got $rmin."))
    # inclusive neighbourhood ‖x_i − x_e‖ ≤ R, robust to rounding on regular grids
    Rtol = R * (1 + sqrt(eps(T)))
    nel = length(centroids)
    stamp = zeros(Int, nel)
    queue = Int[]
    I, J, V = Int[], Int[], T[]
    sizehint!(I, nel * 9)
    for e in 1:nel
        xe = centroids[e]
        empty!(queue)
        push!(queue, e)
        stamp[e] = e
        head = 1
        while head <= length(queue)
            c = queue[head]
            head += 1
            d = convert(T, norm(centroids[c] - xe))
            w = _kernel_weight(kernel, min(d, R), R)
            if c == e || w > 0
                push!(I, e)
                push!(J, c)
                push!(V, c == e ? max(w, eps(T)) : w)
            end
            for n in grid.cells[c].nodes
                for nc in node_cells[n]
                    c2 = nc[1]
                    stamp[c2] == e && continue
                    stamp[c2] = e
                    norm(centroids[c2] - xe) <= Rtol && push!(queue, c2)
                end
            end
        end
    end
    return sparse(I, J, V, nel, nel)
end

# Row-normalized density filter matrix of Sigmund (2007), eq. (12):
# P[e, i] = w_ei v_i / Σ_k w_ek v_k.
function _density_filter_matrix(W::SparseMatrixCSC, cellvolumes)
    P = W * Diagonal(collect(cellvolumes))
    s = vec(sum(P; dims=2))
    return Diagonal(inv.(s)) * P
end
