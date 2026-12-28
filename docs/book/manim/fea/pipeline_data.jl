# Data for the FEA pipeline animation (fig-fea-pipeline): the body of fig-bvp meshed with
# 4 × 2 straight-edged Q4 elements (a Coons patch of the blob outline), clamped on the left
# arc (Γ_D) and loaded by a unit pressure on the right arc (Γ_N).
#
# The mesh is written as an Abaqus .inp file and read with TopOpt.jl's InpStiffness, so the
# element stiffness matrices, the edge-load vectors and the solution come from TopOpt.jl
# (plane strain, TopOpt.jl's 2D default; E = 1, ν = 0.3). The per-Gauss-point contributions
# of element 1 are recomputed with Ferrite's CellValues and checked against TopOpt's Kₑ.
# Everything is stored in node-wise numbering: node n carries DOFs 2n−1 (x) and 2n (y).
# Usage: julia --project=<repo root> pipeline_data.jl <outdir>
using TopOpt, Ferrite, LinearAlgebra, JSON
const TP = TopOpt.TopOptProblems

nx, ny = 4, 2
E, ν, p = 1.0, 0.3, 1.0
θ0, θ1, θ2, θ3 = -0.47, 0.57, π - 0.75, π + 0.75     # corners: right-bottom, right-top, left-top, left-bottom
blob(θ) = (r = 1 + 0.18cos(2θ) + 0.08sin(3θ); [1.45r * cos(θ), r * sin(θ)])
lerp(a, b, s) = a + (b - a) * s
B(s) = blob(lerp(θ3, θ0 + 2π, s))     # bottom, left → right
T(s) = blob(lerp(θ2, θ1, s))          # top, left → right
L(t) = blob(lerp(θ3, θ2, t))          # left, bottom → top
R(t) = blob(lerp(θ0, θ1, t))          # right, bottom → top
coons(s, t) = (1 - t) * B(s) + t * T(s) + (1 - s) * L(t) + s * R(t) -
              ((1 - s) * (1 - t) * B(0) + s * (1 - t) * B(1) + (1 - s) * t * T(0) + s * t * T(1))

node(i, j) = (ny + 1) * i + j + 1
X = [coons(i / nx, j / ny) for i in 0:nx for j in 0:ny]          # node order = node(i, j)
elems = [[node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)] for i in 0:nx-1 for j in 0:ny-1]
fixed_nodes = [node(0, j) for j in 0:ny]
loaded = [(2 * (nx - 1) + j + 1) for j in 0:ny-1]                # right column, face P2 (nodes 2–3)

inp = tempname() * ".inp"
open(inp, "w") do io
    println(io, "*Heading\n*Node, NSET=Nall")
    for (n, x) in enumerate(X)
        println(io, n, ", ", x[1], ", ", x[2])
    end
    println(io, "*Element, TYPE=CPS4, ELSET=EALL")
    for (e, c) in enumerate(elems)
        println(io, e, ", ", join(c, ", "))
    end
    println(io, "*MATERIAL, NAME=M\n*ELASTIC\n", E, ", ", ν)
    println(io, "*NSET, NSET=clamped\n", join(fixed_nodes, ", "))
    println(io, "*BOUNDARY\nclamped, 1\nclamped, 2")
    println(io, "*DLOAD")
    for e in loaded
        println(io, e, ", P2, ", p)
    end
    println(io, "*End Step")
end

problem = InpStiffness(inp)
solver = FEASolver(DirectSolver, problem; xmin=1e-9)
ei = solver.elementinfo
dh = TP.getdh(problem)
# raw element matrices and edge-load vectors (before any boundary-condition masking)
Kraw, _, dl, _, _ = TP.make_Kes_and_fes(problem, TP._default_quad_order(problem), Val{:Static})
nn = length(X)

# map each element's local DOF (TopOpt/Ferrite order) to node-wise global DOFs; check that the
# Ferrite node order of every cell is the order written to the file
cellnodes = [collect(c.nodes) for c in dh.grid.cells]
@assert cellnodes == elems
gdofs(c) = [2 * (n - 1) + k for n in c for k in 1:2]               # interleaved x, y per node
Kes = [Matrix(Kraw[e]) for e in eachindex(elems)]
K = zeros(2nn, 2nn)
for (e, c) in enumerate(elems)
    K[gdofs(c), gdofs(c)] .+= Kes[e]
end
# the interleaved local ordering is right iff rigid translations and the rotation are in ker K
tx = repeat([1.0, 0.0], nn); ty = repeat([0.0, 1.0], nn)
rot = vcat([[-x[2], x[1]] for x in X]...)
@assert maximum(abs, K * tx) < 1e-12 && maximum(abs, K * ty) < 1e-12 && maximum(abs, K * rot) < 1e-12

fe = Dict(e => Vector(dl[e]) for e in loaded)
@assert all(iszero, (dl[e] for e in eachindex(elems) if !(e in loaded)))
f = zeros(2nn)
for (e, v) in fe
    f[gdofs(elems[e])] .+= v
end
# compare with TopOpt's own fixed-load vector, mapped to node-wise numbering
fT = zeros(2nn)
for (e, cell) in enumerate(CellIterator(dh))
    fT[gdofs(elems[e])] .= ei.fixedload[celldofs(cell)]
end
@assert maximum(abs, f - fT) < 1e-12

pdofs = sort(vcat([[2n - 1, 2n] for n in fixed_nodes]...))
fdofs = setdiff(1:2nn, pdofs)
u = zeros(2nn)
u[fdofs] = K[fdofs, fdofs] \ f[fdofs]
r = K[pdofs, :] * u - f[pdofs]                                  # support reactions
# the same solution from TopOpt's solver (unit densities)
uT = DisplacementFun(solver)(PseudoDensities(ones(length(elems)))).u
uTn = zeros(2nn)
for (e, cell) in enumerate(CellIterator(dh))
    uTn[gdofs(elems[e])] .= uT[celldofs(cell)]
end
@assert maximum(abs, u - uTn) < 1e-8 * maximum(abs, u)

# element 1, one Gauss point at a time (Ferrite, same interpolation and 2×2 rule as TopOpt)
ip = Lagrange{RefQuadrilateral,1}()^2
qr = QuadratureRule{RefQuadrilateral}(2)
cv = CellValues(qr, ip)
λ = E * ν / ((1 + ν) * (1 - 2ν)); μ = E / (2(1 + ν))             # plane strain
C = SymmetricTensor{4,2}((i, j, k, l) -> λ * (i == j) * (k == l) + μ * ((i == k) * (j == l) + (i == l) * (j == k)))
xe = [Vec{2}(Tuple(X[n])) for n in elems[1]]
reinit!(cv, xe)
partial = Matrix{Float64}[]
Kq = zeros(8, 8)
gauss_xi, gauss_x, detJ = [], [], []
for q in 1:getnquadpoints(cv)
    dΩ = getdetJdV(cv, q)
    for a in 1:8, b in 1:8
        Kq[a, b] += (symmetric(shape_gradient(cv, q, a)) ⊡ C ⊡ symmetric(shape_gradient(cv, q, b))) * dΩ
    end
    push!(partial, copy(Kq))
    push!(gauss_xi, collect(qr.points[q]))
    push!(gauss_x, collect(spatial_coordinate(cv, q, xe)))
    push!(detJ, dΩ / qr.weights[q])
end
@assert maximum(abs, Kq - Kes[1]) < 1e-12 * maximum(abs, Kq)

println("K: ", 2nn, "×", 2nn, ", nnz = ", count(!iszero, K), ";  sum f = ", sum(f[1:2:end]), ", ", sum(f[2:2:end]),
        ";  reactions sum = ", sum(r[1:2:end]), ", ", sum(r[2:2:end]), ";  max|u| = ", maximum(abs, u))
out = Dict("nodes" => X, "elems" => elems, "Kes" => [[Ke[i, :] for i in 1:8] for Ke in Kes],
           "K" => [K[i, :] for i in 1:2nn], "loaded" => loaded,
           "fe" => Dict(string(e) => v for (e, v) in fe), "f" => f, "pdofs" => pdofs, "u" => u, "r" => r,
           "partial" => [[P[i, :] for i in 1:8] for P in partial], "gauss_xi" => gauss_xi, "gauss_x" => gauss_x,
           "detJ" => detJ, "E" => E, "nu" => ν, "p" => p, "theta" => [θ0, θ1, θ2, θ3])
open(joinpath(ARGS[1], "pipeline.json"), "w") do io
    JSON.print(io, out)
end
