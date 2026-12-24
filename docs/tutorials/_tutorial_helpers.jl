# Shared helpers for the TopOpt.jl tutorials.
#
# Each tutorial starts with `include("_tutorial_helpers.jl")`. The file name starts
# with an underscore, so Quarto does not render it as a page. Nothing here is part
# of the TopOpt.jl API: the helpers only set up plotting and print diagnostics, so
# the tutorials can stay focused on topology optimization.

using TopOpt
using TopOpt.TopOptProblems: getdh
using LinearAlgebra, Printf, Statistics, Base64
using Zygote
using WGLMakie
using Bonito
using CairoMakie

"""
    tutorial_setup()

Use WGLMakie for the interactive `visualize(...; static=true)` viewers and make
their HTML self-contained when the page is rendered by Quarto. Two-dimensional
plots are drawn with CairoMakie and embedded as static PNG images (see
[`png`](@ref)), so they need neither WebGL nor a running Julia process.
"""
function tutorial_setup()
    WGLMakie.activate!(; resize_to=:parent)
    if haskey(ENV, "QUARTO_PROJECT_DIR")
        Bonito.Page(; exportable=true, offline=true)
    else
        Bonito.browser_display()
    end
    return nothing
end

display_app(app) = display(app)

# A PNG wrapper: returning one from a cell embeds the image in the page.
struct PNGImage
    bytes::Vector{UInt8}
end
Base.show(io::IO, ::MIME"image/png", p::PNGImage) = write(io, p.bytes)

"""
    png(fig)

Render a Makie figure with CairoMakie and return it as a static PNG.
"""
function png(fig)
    io = IOBuffer()
    CairoMakie.activate!()
    try
        show(io, MIME"image/png"(), fig)
    finally
        WGLMakie.activate!(; resize_to=:parent)
    end
    return PNGImage(take!(io))
end

# A static image with the interactive viewer folded away underneath it.
struct Viewer3D
    png::Vector{UInt8}
    app::Any
    alt::String
end

function Base.show(io::IO, ::MIME"text/html", v::Viewer3D)
    print(io, "<div class=\"viewer3d\"><img src=\"data:image/png;base64,")
    print(io, base64encode(v.png))
    print(io, "\" alt=\"", v.alt, "\" style=\"max-width:100%;\">")
    print(io, "<details><summary>Show interactive 3D viewer (needs WebGL)</summary>")
    show(io, MIME"text/html"(), v.app)
    print(io, "</details></div>")
    return nothing
end

"""
    show_scene(args...; alt="3D view", width=700, height=500, kwargs...)

Show a `visualize(args...; kwargs...)` scene as a static CairoMakie image, with
the interactive WGLMakie viewer behind a "Show interactive 3D viewer" toggle.
The image loads fast and works without WebGL; the viewer adds camera controls.
"""
function show_scene(args...; alt="3D view", width=700, height=500, kwargs...)
    io = IOBuffer()
    CairoMakie.activate!()
    try
        fig = visualize(args...; kwargs...)
        resize!(fig.scene, width, height)
        show(io, MIME"image/png"(), fig)
    finally
        WGLMakie.activate!(; resize_to=:parent)
    end
    app = visualize(args...; static=true, kwargs...)
    return Viewer3D(take!(io), app, alt)
end

"""
    cell_centroids(problem)

Element centroids, computed from the node coordinates of each cell. Selecting
cells by position (rather than by their index) does not depend on how the mesh
generator numbers the cells.
"""
function cell_centroids(problem)
    grid = getdh(problem).grid
    return [sum(grid.nodes[n].x for n in c.nodes) / length(c.nodes) for c in grid.cells]
end

"""
    cells_in_box(problem, xrange, yrange)

Indices of the cells whose centroid lies in `xrange × yrange` (2D).
"""
function cells_in_box(problem, xrange, yrange)
    cs = cell_centroids(problem)
    return findall(
        c -> first(xrange) <= c[1] <= last(xrange) && first(yrange) <= c[2] <= last(yrange),
        cs,
    )
end

"""
    density_image(problem, ρ)

Arrange the element values `ρ` of a structured 2D mesh as a matrix indexed by
(column, row), using the element centroids. Cells outside the mesh (for example
the cut-out of an L-beam) are `NaN`.
"""
function density_image(problem, ρ)
    cs = cell_centroids(problem)
    xs = sort(unique(round.(getindex.(cs, 1); digits=8)))
    ys = sort(unique(round.(getindex.(cs, 2); digits=8)))
    ix = Dict(x => i for (i, x) in enumerate(xs))
    iy = Dict(y => j for (j, y) in enumerate(ys))
    M = fill(NaN, length(xs), length(ys))
    for (e, c) in enumerate(cs)
        M[ix[round(c[1]; digits=8)], iy[round(c[2]; digits=8)]] = ρ[e]
    end
    return xs, ys, M
end

"""
    design_axis!(gridpos, problem, ρ; title="", colormap=:grays, colorrange=(0, 1))

Draw a 2D element field as an image (dark = solid by default).
"""
function design_axis!(
    gridpos, problem, ρ; title="", colormap=Reverse(:grays), colorrange=(0, 1)
)
    xs, ys, M = density_image(problem, ρ)
    ax = Axis(gridpos; title=title, aspect=DataAspect())
    hidedecorations!(ax)
    hidespines!(ax)
    hm = heatmap!(ax, xs, ys, M; colormap=colormap, colorrange=colorrange, nan_color=:white)
    return ax, hm
end

"""
    show_design(problem, ρ; title="", width=600)

A static PNG of one 2D design.
"""
function show_design(problem, ρ; title="", width=600, kwargs...)
    xs, ys, _ = density_image(problem, ρ)
    aspect = (ys[end] - ys[1] + 1) / (xs[end] - xs[1] + 1)
    fig = Figure(; size=(width, round(Int, width * aspect) + 60))
    design_axis!(fig[1, 1], problem, ρ; title=title, kwargs...)
    return png(fig)
end

"""
    design_strip(problem, designs, titles; width=1000)

Several 2D designs side by side, for example iterations of one run.
"""
function design_strip(
    problem, designs, titles; width=1000, ncols=length(designs), kwargs...
)
    xs, ys, _ = density_image(problem, designs[1])
    aspect = (ys[end] - ys[1] + 1) / (xs[end] - xs[1] + 1)
    nrows = cld(length(designs), ncols)
    w = width / ncols
    fig = Figure(; size=(width, round(Int, nrows * (w * aspect + 40)) + 20))
    for (k, (ρ, t)) in enumerate(zip(designs, titles))
        design_axis!(fig[cld(k, ncols), mod1(k, ncols)], problem, ρ; title=t, kwargs...)
    end
    return png(fig)
end

"""
    plot_history(series; xlabel="iteration", width=800, yscale=identity, xscale=identity, marks=Int[])

Plot named convergence histories, e.g.
`plot_history(["compliance" => c_hist, "volume fraction" => v_hist])`.
Each series gets its own panel, so quantities with different scales stay readable.
`yscale` is one scale for all panels or a vector with one per panel, e.g.
`[log10, identity]`. `xscale=log10` helps when the early iterations do most of the work.
`marks` draws dashed vertical lines, e.g. at the ends of continuation stages.
"""
function plot_history(
    series; xlabel="iteration", width=800, yscale=identity, xscale=identity, marks=Int[]
)
    n = length(series)
    fig = Figure(; size=(width, 220 * n))
    for (k, (name, vals)) in enumerate(series)
        ys = yscale isa AbstractVector ? yscale[k] : yscale  # one scale, or one per panel
        ax = Axis(
            fig[k, 1]; ylabel=name, xlabel=(k == n ? xlabel : ""), yscale=ys, xscale=xscale
        )
        lines!(ax, 1:length(vals), vals; linewidth=2)
        for m in marks
            vlines!(ax, m; color=(:gray, 0.6), linestyle=:dash)
        end
    end
    return png(fig)
end

"""
    density_histogram(fields; width=800)

Histograms of element values in [0, 1], one panel per named field.
"""
function density_histogram(fields; width=800, bins=0:0.05:1)
    fig = Figure(; size=(width, 230))
    for (k, (name, ρ)) in enumerate(fields)
        ax = Axis(
            fig[1, k]; title=name, xlabel="element value", ylabel=(k == 1 ? "elements" : "")
        )
        hist!(ax, clamp.(collect(ρ), 0, 1 - 1e-9); bins=bins)
    end
    return png(fig)
end

"""
    grayness(ρ; lo=0.1, hi=0.9)

Two common grayness measures of a density field in [0, 1]:
- `gray`: the share of elements with `lo < ρ < hi` (the 0.1/0.9 convention used
  throughout these tutorials and the book);
- `Mnd`: Sigmund's measure of non-discreteness, the mean of `4ρ(1 − ρ)`, which is
  0 for a 0/1 design and 1 for a uniform 0.5 field.
"""
function grayness(ρ; lo=0.1, hi=0.9)
    ρ = collect(ρ)
    return (gray=count(t -> lo < t < hi, ρ) / length(ρ), Mnd=mean(@. 4 * ρ * (1 - ρ)))
end

"""
    check_gradient(f, x; indices=..., h=1e-3)

Compare the reverse-mode gradient of the scalar function `f` (Zygote, which uses
the adjoint rules defined in TopOpt.jl) with central finite differences on a few
entries, and print the relative error. Use it whenever you build a new objective.

The step `h` matters. The central difference has a truncation error of order
`h²` and a rounding error of order `δ·|f|/h`, where `δ` is the relative accuracy of
each evaluation of `f`; with a linear solve inside `f`, `δ` is far larger than
machine epsilon. For compliance-type objectives `h` between `1e-3` and `1e-2`
works well; `h = 1e-6` gives visibly wrong differences on the small entries.
"""
function check_gradient(f, x; indices=round.(Int, range(1, length(x); length=5)), h=1e-3)
    g = Zygote.gradient(f, x)[1]
    println(" entry     adjoint/AD        finite diff.      rel. error")
    worst = 0.0
    for i in indices
        xp = copy(x)
        xm = copy(x)
        xp[i] += h
        xm[i] -= h
        fd = (f(xp) - f(xm)) / (2h)
        err = abs(g[i] - fd) / max(abs(fd), eps())
        worst = max(worst, err)
        @printf("%6d  %16.8e  %16.8e  %10.2e\n", i, g[i], fd, err)
    end
    @printf("largest relative error: %.2e\n", worst)
    return worst
end

"""
    Recorder(f, g)

A callback for `Nonconvex.optimize` that records, at every iteration, the design
and the values of `f` and `g` (for example the objective and the volume), plus the
wall time. Pass it as `callback=rec`.
"""
struct Recorder{F,G} <: Function
    f::F
    g::G
    xs::Vector{Vector{Float64}}
    fs::Vector{Float64}
    gs::Vector{Float64}
    t0::Float64
end
Recorder(f, g) = Recorder(f, g, Vector{Vector{Float64}}(), Float64[], Float64[], time())
function (r::Recorder)(sol; kwargs...)
    push!(r.xs, copy(sol.x))
    push!(r.fs, r.f(sol.x))
    push!(r.gs, r.g(sol.x))
    return nothing
end

"""
    report_run(r, rec)

Print iterations, function calls, wall time and the convergence state of an MMA run.
"""
function report_run(r, rec=nothing)
    @printf("iterations recorded: %d\n", rec === nothing ? -1 : length(rec.xs))
    hasproperty(r, :fcalls) &&
        println("objective/gradient evaluations (fcalls): ", r.fcalls)
    rec === nothing || @printf("wall time: %.1f s\n", time() - rec.t0)
    if hasproperty(r, :convstate) && r.convstate !== nothing
        cs = r.convstate
        println("convergence state:")
        for k in propertynames(cs)
            println("  ", rpad(String(k), 22), getproperty(cs, k))
        end
    end
    return nothing
end

"""
    connected_components(problem, ρ; threshold=0.5)

Count the connected solid regions of a 2D or 3D design. Two solid elements are
connected when they share a face (2 nodes in 2D, 4 in 3D); elements that touch
only at a corner (one-node hinges, a known artifact) count as disconnected.
Returns the component label of every element (0 for void) and the number of
components.
"""
function connected_components(problem, ρ; threshold=0.5)
    grid = getdh(problem).grid
    solid = collect(ρ) .> threshold
    nshare = length(grid.nodes[1].x) == 2 ? 2 : 4
    node_cells = Dict{Int,Vector{Int}}()
    for (e, c) in enumerate(grid.cells)
        solid[e] || continue
        for n in c.nodes
            push!(get!(node_cells, n, Int[]), e)
        end
    end
    parent = collect(1:length(grid.cells))
    find(i) = parent[i] == i ? i : (parent[i] = find(parent[i]))
    for (e, c) in enumerate(grid.cells)
        solid[e] || continue
        counts = Dict{Int,Int}()
        for n in c.nodes, o in node_cells[n]
            o > e && (counts[o] = get(counts, o, 0) + 1)
        end
        for (o, k) in counts
            k >= nshare && (parent[find(o)] = find(e))
        end
    end
    roots = Dict{Int,Int}()
    label = zeros(Int, length(grid.cells))
    for e in eachindex(label)
        solid[e] || continue
        label[e] = get!(roots, find(e), length(roots) + 1)
    end
    return label, length(roots)
end

"""
    problem_axis!(gridpos, problem; title="", arrowlength=0.12)

Draw a 2D problem: the mesh (excluded cells of a domain mask shaded), the
supports and the assembled load vector. A blue `▶` marks a node whose x
displacement is fixed, a blue `▲` one whose y displacement is fixed, and red
arrows show the nodal forces (scaled so the largest has `arrowlength` times the
domain size). Point loads and distributed pressures both appear, because the
arrows come from the assembled global load vector.
"""
function problem_axis!(gridpos, problem; title="", arrowlength=0.12)
    grid = getdh(problem).grid
    X = [n.x for n in grid.nodes]
    mask = TopOpt.TopOptProblems.getdomainmask(problem)
    ax = Axis(gridpos; title=title, aspect=DataAspect())
    hidedecorations!(ax)
    hidespines!(ax)
    for (e, c) in enumerate(grid.cells)
        # corner nodes only: the first 3 (triangles) or 4 (quadrilaterals)
        ncorner = length(c.nodes) in (3, 6) ? 3 : 4
        pts = [Point2f(X[n]...) for n in c.nodes[1:ncorner]]
        active = mask === nothing || mask[e] > 0
        poly!(
            ax,
            pts;
            color=(active ? (:gray85) : (:white)),
            strokecolor=:gray60,
            strokewidth=0.3,
        )
    end
    supports_and_loads!(ax, problem; arrowlength=arrowlength)
    return ax
end

"""
    deformed_axis!(gridpos, problem, u, ρ; scale=2.0, title="")

Draw the 2D element field `ρ` (dark = solid) on the mesh displaced by the nodal
vector `u`, given in the solver's DOF numbering (for example `solver.u` or the
`eigenvector` of an `EigenfrequencyFun`). The displacement is scaled so that
the largest nodal displacement is `scale` length units; the dashed line is the
undeformed outline.
"""
function deformed_axis!(
    gridpos, problem, u, ρ; scale=2.0, title="", colormap=Reverse(:grays)
)
    grid = getdh(problem).grid
    nd = problem.metadata.node_dofs
    U = [Vec2f(u[nd[1, n]], u[nd[2, n]]) for n in eachindex(grid.nodes)]
    s = scale / maximum(norm, U)
    X = [Point2f(grid.nodes[n].x...) + s * U[n] for n in eachindex(grid.nodes)]
    ax = Axis(gridpos; title=title, aspect=DataAspect())
    hidedecorations!(ax)
    hidespines!(ax)
    ncorner(c) = length(c.nodes) in (3, 6) ? 3 : 4
    polys = [X[collect(c.nodes[1:ncorner(c)])] for c in grid.cells]
    poly!(
        ax,
        polys;
        color=collect(ρ),
        colormap=colormap,
        colorrange=(0, 1),
        strokecolor=:gray70,
        strokewidth=0.3,
    )
    x0 = [n.x for n in grid.nodes]
    lo = Point2f(minimum(getindex.(x0, 1)), minimum(getindex.(x0, 2)))
    hi = Point2f(maximum(getindex.(x0, 1)), maximum(getindex.(x0, 2)))
    box = Point2f[lo, (hi[1], lo[2]), hi, (lo[1], hi[2]), lo]
    lines!(ax, box; color=:royalblue, linestyle=:dash, linewidth=1)
    return ax
end

"""
    supports_and_loads!(ax, problem; arrowlength=0.12)

Mark the supports and draw the assembled nodal forces of a 2D problem (used by
[`problem_axis!`](@ref) and [`truss_axis!`](@ref)). For a heat-conduction problem
(one DOF per node), blue squares mark the nodes held at a fixed temperature and
red dots the heat input, sized by the nodal heat load.
"""
function supports_and_loads!(ax, problem; arrowlength=0.12)
    X = [n.x for n in getdh(problem).grid.nodes]
    solver = FEASolver(DirectSolver, problem; xmin=1.0)
    solver()  # the load vector is assembled on the first solve
    f = solver.globalinfo.f
    node_dofs = problem.metadata.node_dofs
    pd = Set(problem.ch.prescribed_dofs)
    fixed(k, n) = node_dofs[k, n] in pd
    if size(node_dofs, 1) == 1
        # scalar (heat) problem: blue squares mark fixed-temperature nodes, red dots the heat
        # input, sized by the nodal heat load
        Tfix = [Point2f(X[n]...) for n in axes(node_dofs, 2) if fixed(1, n)]
        isempty(Tfix) || scatter!(ax, Tfix; marker=:rect, color=:royalblue, markersize=7)
        q = [f[node_dofs[1, n]] for n in axes(node_dofs, 2)]
        hot = [n for n in findall(!iszero, q) if !fixed(1, n)]  # a fixed temperature also enters f
        if !isempty(hot)
            dense = min(1.0, 25 / sqrt(length(hot)))  # smaller dots when many nodes are heated
            sz = dense .* (3 .+ 5 .* abs.(q[hot]) ./ maximum(abs, q[hot]))
            scatter!(ax, [Point2f(X[n]...) for n in hot]; color=(:red, 0.7), markersize=sz)
        end
        return ax
    end
    xs = [Point2f(X[n]...) for n in axes(node_dofs, 2) if fixed(1, n)]
    ys = [Point2f(X[n]...) for n in axes(node_dofs, 2) if fixed(2, n)]
    isempty(xs) || scatter!(ax, xs; marker=:rtriangle, color=:royalblue, markersize=9)
    isempty(ys) || scatter!(ax, ys; marker=:utriangle, color=:royalblue, markersize=9)
    F = [Vec2f(f[node_dofs[1, n]], f[node_dofs[2, n]]) for n in axes(node_dofs, 2)]
    loaded = findall(v -> norm(v) > 0, F)
    if !isempty(loaded)
        L = maximum(maximum(getindex.(X, k)) - minimum(getindex.(X, k)) for k in 1:2)
        s = arrowlength * L / maximum(norm, F[loaded])
        tips = [Point2f(X[n]...) for n in loaded]
        arrows2d!(ax, tips .- s .* F[loaded], s .* F[loaded]; color=:red)
    end
    return ax
end

"""
    truss_axis!(gridpos, problem; x=nothing, color=:black, maxwidth=6, threshold=1e-3,
                node_labels=false, bar_labels=false, title="")

Draw a 2D truss. Without `x`, every candidate bar is drawn thin (the ground
structure). With `x`, bar `i` is drawn with line width proportional to `x[i]`
and bars with `x[i] < threshold` are hidden. `color` is one color or a vector
with one entry per bar. Supports and loads are marked as in
[`problem_axis!`](@ref).
"""
function truss_axis!(
    gridpos,
    problem;
    x=nothing,
    color=:black,
    maxwidth=6,
    threshold=1e-3,
    node_labels=false,
    bar_labels=false,
    title="",
)
    grid = getdh(problem).grid
    X = [Point2f(n.x...) for n in grid.nodes]
    ax = Axis(gridpos; title=title, aspect=DataAspect())
    hidedecorations!(ax)
    hidespines!(ax)
    for (i, c) in enumerate(grid.cells)
        a, b = c.nodes
        col = color isa AbstractVector ? color[i] : color
        if x === nothing
            lines!(ax, [X[a], X[b]]; color=(:gray40), linewidth=0.8)
        elseif x[i] >= threshold
            lines!(ax, [X[a], X[b]]; color=col, linewidth=maxwidth * x[i] / maximum(x))
        end
        bar_labels && text!(
            ax,
            (X[a] + X[b]) / 2;
            text=string(i),
            fontsize=11,
            color=:darkgreen,
            align=(:center, :bottom),
        )
    end
    scatter!(ax, X; color=:black, markersize=4)
    node_labels && text!(ax, X; text=string.(eachindex(X)), fontsize=11, offset=(4, 4))
    supports_and_loads!(ax, problem)
    return ax
end

"""
    show_problems(problems, titles; width=1000, ncols=length(problems))

A gallery of 2D problems drawn with [`problem_axis!`](@ref), as a PNG.
"""
function show_problems(problems, titles; width=1000, ncols=length(problems), height=nothing)
    nrows = cld(length(problems), ncols)
    h = height === nothing ? round(Int, 0.45 * width / ncols * nrows) + 40 : height
    fig = Figure(; size=(width, h))
    for (k, (p, t)) in enumerate(zip(problems, titles))
        problem_axis!(fig[fld1(k, ncols), mod1(k, ncols)], p; title=t)
    end
    return png(fig)
end

"""
    heat_fields(problem, T, kcell)

Cell-wise temperature and heat flux of a 2D heat-conduction solution on a
rectangular mesh of bilinear cells. `T` is the solver's nodal temperature
vector (`solver.u`) and `kcell` the element conductivities. Returns
`(Tc, qx, qy)`: the cell-average temperature and the heat flux
q = −k ∇T evaluated at each cell center.
"""
function heat_fields(problem, T, kcell)
    grid = getdh(problem).grid
    nd = problem.metadata.node_dofs
    nc = length(grid.cells)
    Tc, qx, qy = zeros(nc), zeros(nc), zeros(nc)
    for (e, c) in enumerate(grid.cells)
        n = c.nodes  # counterclockwise from the bottom-left corner
        t = [T[nd[1, i]] for i in n[1:4]]
        x1, x3 = grid.nodes[n[1]].x, grid.nodes[n[3]].x
        hx, hy = x3[1] - x1[1], x3[2] - x1[2]
        Tc[e] = sum(t) / 4
        qx[e] = -kcell[e] * ((t[2] - t[1]) + (t[3] - t[4])) / (2hx)
        qy[e] = -kcell[e] * ((t[4] - t[1]) + (t[3] - t[2])) / (2hy)
    end
    return Tc, qx, qy
end

"""
    heat_panels(problem, ρ, T, kcell; width=1000, arrows_every=4)

Three panels for a heat-conduction result: the design, the temperature with
isotherms, and the heat-flux magnitude with flux arrows on a coarse grid.
"""
function heat_panels(
    problem,
    ρ,
    T,
    kcell;
    width=1000,
    arrows_every=4,
    titles=("design", "temperature T", "heat flux |q|"),
)
    Tc, qx, qy = heat_fields(problem, T, kcell)
    xs, ys, M = density_image(problem, ρ)
    _, _, MT = density_image(problem, Tc)
    _, _, Mq = density_image(problem, hypot.(qx, qy))
    _, _, Mqx = density_image(problem, qx)
    _, _, Mqy = density_image(problem, qy)
    aspect = (ys[end] - ys[1] + 1) / (xs[end] - xs[1] + 1)
    h = round(Int, width / 3 * aspect) + 70
    fig = Figure(; size=(width, h))
    ax1, _ = design_axis!(fig[1, 1], problem, ρ; title=titles[1])
    ax2 = Axis(fig[1, 2]; title=titles[2], aspect=DataAspect())
    hm = heatmap!(ax2, xs, ys, MT; colormap=:inferno)
    contour!(ax2, xs, ys, MT; levels=10, color=:white, linewidth=0.7)
    Colorbar(fig[2, 2], hm; vertical=false, flipaxis=false, height=8)
    ax3 = Axis(fig[1, 3]; title=titles[3], aspect=DataAspect())
    hq = heatmap!(ax3, xs, ys, Mq; colormap=:viridis)
    Colorbar(fig[2, 3], hq; vertical=false, flipaxis=false, height=8)
    I, J = 1:arrows_every:length(xs), 1:arrows_every:length(ys)
    pts = vec([Point2f(xs[i], ys[j]) for i in I, j in J])
    vs = vec([Vec2f(Mqx[i, j], Mqy[i, j]) for i in I, j in J])
    s = 0.8 * arrows_every * (xs[2] - xs[1]) / maximum(norm, vs)
    arrows2d!(ax3, pts, s .* vs; color=:white, shaftwidth=1, tipwidth=5, tiplength=4)
    for ax in (ax2, ax3)
        hidedecorations!(ax)
        hidespines!(ax)
    end
    return png(fig)
end

"""
    snapshot_iterations(n, k=4)

`k` iteration numbers spread geometrically over a run of `n` recorded
iterations (most runs change fastest early), always including the first and
the last.
"""
function snapshot_iterations(n, k=4)
    # geometric spacing: most runs change fastest in their first iterations
    its = unique(round.(Int, exp.(range(0, log(n); length=min(k, n)))))
    return if length(its) < min(k, n)
        unique(round.(Int, range(1, n; length=min(k, n))))
    else
        its
    end
end

"""
    run_overview(problem, rec; physical=identity, fname="objective",
                 gname="constraint", nsnap=4, width=1000, truss=false)

One figure that summarizes a run recorded with [`Recorder`](@ref): the problem
(supports and loads) and the history of `rec.fs` and `rec.gs` on the top row,
and `nsnap` designs spread over the run, ending with the final one, below.
`physical(x)` maps the recorded design variables to the field that is drawn
(for example the filtered density). Set `truss=true` for truss problems.
"""
function run_overview(
    problem,
    rec;
    physical=identity,
    fname="objective",
    gname="constraint",
    nsnap=4,
    width=1000,
    truss=false,
    fscale=identity,
)
    n = length(rec.xs)
    its = snapshot_iterations(n, nsnap)
    if truss
        X = [n.x for n in getdh(problem).grid.nodes]
        ext(k) = maximum(getindex.(X, k)) - minimum(getindex.(X, k))
        aspect = clamp(ext(2) / ext(1), 0.2, 1.0) + 0.1  # room for the load arrow
    else
        xs, ys, _ = density_image(problem, physical(rec.xs[1]))
        aspect = (ys[end] - ys[1] + 1) / (xs[end] - xs[1] + 1)
    end
    wsnap = width / length(its)
    htop = 260
    hbot = round(Int, wsnap * aspect) + 30
    fig = Figure(; size=(width, htop + hbot + 70))
    top = fig[1, 1] = GridLayout()
    if truss
        truss_axis!(top[1:2, 1], problem; title="problem")
    else
        problem_axis!(top[1:2, 1], problem; title="problem")
    end
    ax1 = Axis(top[1, 2]; ylabel=fname, yscale=fscale)
    lines!(ax1, 1:n, rec.fs; linewidth=2)
    ax2 = Axis(top[2, 2]; ylabel=gname, xlabel="iteration")
    lines!(ax2, 1:n, rec.gs; linewidth=2, color=:darkorange)
    for ax in (ax1, ax2)
        vlines!(ax, its; color=(:gray, 0.5), linestyle=:dash)
    end
    linkxaxes!(ax1, ax2)
    hidexdecorations!(ax1; grid=false)
    colsize!(top, 1, Relative(0.45))
    bot = fig[2, 1] = GridLayout()
    for (k, it) in enumerate(its)
        ρ = physical(rec.xs[it])
        t = it == n ? "iteration $it (final)" : "iteration $it"
        if truss
            truss_axis!(bot[1, k], problem; x=ρ, title=t, maxwidth=3)
        else
            design_axis!(bot[1, k], problem, ρ; title=t)
        end
    end
    rowsize!(fig.layout, 1, Fixed(htop))
    rowsize!(fig.layout, 2, Fixed(hbot))
    resize_to_layout!(fig)  # titles and axis labels protrude beyond the fixed rows
    return png(fig)
end
