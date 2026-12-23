# Differentiable nodal level-set -> element area-fraction mapping.
#
# Positive signed distance is solid. The element area fraction is computed by
# Gauss quadrature of a smooth Heaviside of the bilinear nodal field:
#
#     α_e(φ) = Σ_q w_q H(φ_q(φ)),  H(t) = (1 + tanh(t / b)) / 2.
#
# `interface_width` b controls the diffuse interface width in physical coordinates.
# The sharp-interface limit b -> 0 recovers an indicator of {φ > 0}; a finite
# interface width makes the map smooth and differentiable everywhere, including at
# contour/topology events, so standard gradient-based optimizers can use it.

function _level_set_cell_nodes(problem::StiffnessTopOptProblem)
    dim = TopOptProblems.getdim(problem)
    nels = _require_rect_grid(problem).nels
    n3 = dim == 3 ? nels[3] : 1
    n_nodes_per_cell = 1 << dim
    ncells = prod(nels)
    nodes = Matrix{Int}(undef, n_nodes_per_cell, ncells)
    for iz in 1:n3
        for iy in 1:nels[2]
            for ix in 1:nels[1]
                e = if dim == 2
                    (iy - 1) * nels[1] + ix
                else
                    ix + nels[1] * (iy - 1) + nels[1] * nels[2] * (iz - 1)
                end
                function node(i, j, k=0)
                    return i + (nels[1] + 1) * j + (nels[1] + 1) * (nels[2] + 1) * k + 1
                end
                i0, j0, k0 = ix - 1, iy - 1, iz - 1
                if dim == 2
                    # Matches the OpenLSTO element node ordering:
                    # bottom-left, bottom-right, top-right, top-left.
                    nodes[:, e] .= (
                        node(i0, j0),
                        node(i0 + 1, j0),
                        node(i0 + 1, j0 + 1),
                        node(i0, j0 + 1),
                    )
                else
                    nodes[:, e] .= (
                        node(i0, j0, k0),
                        node(i0 + 1, j0, k0),
                        node(i0 + 1, j0 + 1, k0),
                        node(i0, j0 + 1, k0),
                        node(i0, j0, k0 + 1),
                        node(i0 + 1, j0, k0 + 1),
                        node(i0 + 1, j0 + 1, k0 + 1),
                        node(i0, j0 + 1, k0 + 1),
                    )
                end
            end
        end
    end
    return nodes
end

function _level_set_quadrature(::Val{2})
    gp = 1 / sqrt(3)
    pts = ((-gp, -gp), (gp, -gp), (-gp, gp), (gp, gp))
    # Reference nodes in the _level_set_cell_nodes ordering.
    nat = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    N = Matrix{Float64}(undef, length(pts), length(nat))
    for (q, (xi, eta)) in enumerate(pts)
        for (a, (xia, etaa)) in enumerate(nat)
            N[q, a] = 0.25 * (1 + xia * xi) * (1 + etaa * eta)
        end
    end
    # Unit-square area is 1, so normalised weights are 1/4.
    return N, fill(0.25, length(pts))
end

function _level_set_quadrature(::Val{3})
    gp = 1 / sqrt(3)
    pts = Tuple(
        (xi, eta, zeta) for xi in (-gp, gp) for eta in (-gp, gp) for zeta in (-gp, gp)
    )
    nat = (
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    )
    N = Matrix{Float64}(undef, length(pts), length(nat))
    for (q, (xi, eta, zeta)) in enumerate(pts)
        for (a, (xia, etaa, zetaa)) in enumerate(nat)
            N[q, a] = 0.125 * (1 + xia * xi) * (1 + etaa * eta) * (1 + zetaa * zeta)
        end
    end
    return N, fill(0.125, length(pts))
end

"""
    LevelSetAreaFractionsFun(problem::StiffnessTopOptProblem; interface_width=nothing)

Differentiable mapping from nodal signed-distance values `φ` (in level-set node
order, x-fastest) to `PseudoDensities` of element area fractions in Ferrite
cell order. Positive `φ` is solid. The area fraction of each element is a
Gauss-quadrature average of
`H(φ_q) = (1 + tanh(φ_q / interface_width)) / 2` of the bilinear/trilinear nodal
field. `interface_width` defaults to half the smallest cell size.
"""
struct LevelSetAreaFractionsFun{T,TProb,TM,TW,TN}
    problem::TProb
    interface_width::T
    cell_nodes::TM
    quad_N::TN
    quad_w::TW
    cell_perm::Vector{Int}
    n_nodes::Int
    n_cells::Int
end

function LevelSetAreaFractionsFun(problem::StiffnessTopOptProblem; interface_width=nothing)
    dim = TopOptProblems.getdim(problem)
    dim in (2, 3) || throw(
        ArgumentError("LevelSetAreaFractionsFun: only 2D and 3D grids are supported.")
    )
    T = TopOptProblems.floattype(problem)
    rect_grid = _require_rect_grid(problem)
    b = if interface_width === nothing
        T(0.5) * minimum(rect_grid.sizes)
    else
        T(interface_width)
    end
    b > zero(T) || throw(
        ArgumentError(
            "LevelSetAreaFractionsFun: interface_width must be positive, got $interface_width.",
        ),
    )
    quad_N, quad_w = _level_set_quadrature(Val(dim))
    quad_N_t = T.(quad_N)
    quad_w_t = T.(quad_w)
    cell_nodes = _level_set_cell_nodes(problem)
    cell_perm = level_set_cell_permutation(problem)
    nels = rect_grid.nels
    n_nodes = prod(nels .+ 1)
    n_cells = prod(nels)
    return LevelSetAreaFractionsFun{
        T,typeof(problem),typeof(cell_nodes),typeof(quad_w_t),typeof(quad_N_t)
    }(
        problem, b, cell_nodes, quad_N_t, quad_w_t, cell_perm, n_nodes, n_cells
    )
end

function _level_set_area_fractions(f::LevelSetAreaFractionsFun{T}, φ) where {T}
    α_ls = Vector{T}(undef, f.n_cells)
    nlocal = size(f.cell_nodes, 1)
    nquad = size(f.quad_N, 1)
    invb = inv(f.interface_width)
    half = convert(T, 0.5)
    for e in axes(f.cell_nodes, 2)
        α = zero(T)
        nodes = @view f.cell_nodes[:, e]
        for q in 1:nquad
            φq = zero(T)
            for a in 1:nlocal
                φq += f.quad_N[q, a] * φ[nodes[a]]
            end
            α += f.quad_w[q] * half * (one(T) + tanh(φq * invb))
        end
        α_ls[e] = α
    end
    return α_ls[f.cell_perm]
end

function (f::LevelSetAreaFractionsFun)(φ::AbstractVector)
    length(φ) == f.n_nodes || throw(
        DimensionMismatch(
            "LevelSetAreaFractionsFun: expected $(f.n_nodes) nodal values, got $(length(φ)).",
        ),
    )
    return PseudoDensities(_level_set_area_fractions(f, φ))
end

function ChainRulesCore.rrule(f::LevelSetAreaFractionsFun{T}, φ::AbstractVector) where {T}
    y = f(φ)
    perm = f.cell_perm
    function pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa ChainRulesCore.AbstractZero && return (NoTangent(), zero(φ))
        Δx = hasproperty(Δ, :x) ? Δ.x : Δ
        length(Δx) == f.n_cells || throw(
            DimensionMismatch(
                "LevelSetAreaFractionsFun rrule: expected $(f.n_cells) cell cotangents, got $(length(Δx)).",
            ),
        )
        Tout = promote_type(T, eltype(φ), eltype(Δx))
        g_ls = zeros(Tout, f.n_cells)
        for ci in eachindex(perm)
            g_ls[perm[ci]] = Δx[ci]
        end
        grad = zeros(Tout, f.n_nodes)
        nlocal = size(f.cell_nodes, 1)
        nquad = size(f.quad_N, 1)
        invb = inv(f.interface_width)
        half = convert(Tout, 0.5)
        for e in 1:(f.n_cells)
            g = g_ls[e]
            iszero(g) && continue
            nodes = @view f.cell_nodes[:, e]
            for q in 1:nquad
                φq = zero(Tout)
                for a in 1:nlocal
                    φq += f.quad_N[q, a] * φ[nodes[a]]
                end
                t = tanh(φq * invb)
                dh = half * invb * (one(Tout) - t * t)
                weight = g * f.quad_w[q] * dh
                for a in 1:nlocal
                    grad[nodes[a]] += weight * f.quad_N[q, a]
                end
            end
        end
        return (NoTangent(), grad)
    end
    return y, pullback
end

function _hole_coords(h::Tuple)
    length(h) == 3 || throw(
        ArgumentError("initial_signed_distance: hole must be a tuple (x, y, r); got $(h)."),
    )
    return (h[1], h[2], h[3])
end
function _hole_coords(h)
    if hasproperty(h, :coord) && hasproperty(h, :r)
        return (h.coord.x, h.coord.y, h.r)
    elseif hasproperty(h, :x) && hasproperty(h, :y) && hasproperty(h, :r)
        return (h.x, h.y, h.r)
    end
    return throw(
        ArgumentError(
            "initial_signed_distance: hole must be a tuple (x, y, r), NamedTuple with x/y/r, or object with coord.x/coord.y/r; got $(typeof(h)).",
        ),
    )
end

"""
    initial_signed_distance(nelx, nely, holes=(); sizes=(1.0, 1.0))
    initial_signed_distance(problem::StiffnessTopOptProblem, holes=())
    initial_signed_distance(rep::SignedDistanceDensityMap, holes=())

Return nodal signed-distance values (positive inside) on the structured grid in
level-set node order (x-fastest). The initial field is the distance to the
domain boundary, reduced by each circular hole `(x, y, r)`. The problem and
representation overloads derive the grid shape and cell sizes from the
problem's `RectilinearGrid` and require a 2D problem. The low-level method
matches the initialization used by `OpenLSTO.LevelSet`.
"""
function initial_signed_distance(
    nelx::Integer, nely::Integer, holes=(); sizes::NTuple{2,<:Real}=(1.0, 1.0)
)
    nelx = Int(nelx)
    nely = Int(nely)
    nelx >= 1 && nely >= 1 || throw(
        ArgumentError(
            "initial_signed_distance: nelx and nely must be positive, got ($nelx, $nely).",
        ),
    )
    sx, sy = float(sizes[1]), float(sizes[2])
    T = promote_type(typeof(sx), typeof(sy))
    hole_coords = [_hole_coords(h) for h in holes]
    for h in hole_coords
        T = promote_type(T, typeof(float(h[1])), typeof(float(h[2])), typeof(float(h[3])))
    end
    T = float(T)
    width = nelx * sx
    height = nely * sy
    sd = Vector{T}(undef, (nelx + 1) * (nely + 1))
    for iy in 0:nely
        y = iy * sy
        for ix in 0:nelx
            x = ix * sx
            d = min(x, width - x, y, height - y)
            for (hx, hy, hr) in hole_coords
                d = min(d, hypot(x - hx, y - hy) - hr)
            end
            sd[ix + (nelx + 1) * iy + 1] = d
        end
    end
    return sd
end

function initial_signed_distance(problem::StiffnessTopOptProblem, holes=())
    rect_grid = _require_rect_grid(problem)
    TopOptProblems.getdim(problem) == 2 || throw(
        ArgumentError(
            "initial_signed_distance: the problem overload only supports 2D problems, got dimension $(TopOptProblems.getdim(problem)).",
        ),
    )
    nelx, nely = rect_grid.nels
    return initial_signed_distance(nelx, nely, holes; sizes=rect_grid.sizes)
end
