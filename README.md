
<p align="center">
  <img src="assets/logo.png" width="360" alt="TopOpt.jl logo">
</p>

<h3 align="center">Topology optimization in Julia: continuum and truss, 2D and 3D</h3>

<p align="center">
  <b>Documentation</b> (<a href="https://topopt.dev/stable">stable</a>, <a href="https://topopt.dev/dev">dev</a>) ·
  <b>Tutorials</b> (<a href="https://topopt.dev/stable/tutorials/">stable</a>, <a href="https://topopt.dev/dev/tutorials/">dev</a>) ·
  <b>Theory book</b> (<a href="https://topopt.dev/stable/book/">stable</a>, <a href="https://topopt.dev/dev/book/">dev</a>) ·
  <a href="#how-to-cite"><b>Cite</b></a>
</p>

<p align="center">

[![Actions Status](https://github.com/JuliaTopOpt/TopOpt.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/juliatopopt/TopOpt.jl/actions)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.7631277-blue.svg)](https://doi.org/10.5281/zenodo.7631277)
[![codecov](https://codecov.io/gh/juliatopopt/TopOpt.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/juliatopopt/TopOpt.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-Blue-4473c9.svg)](https://github.com/invenia/BlueStyle)
[![JET](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)

</p>

**Topology optimization** chooses where to put material inside a design region
so that a structure performs as well as possible: stiffest for its weight,
coolest for its heat load, safest against buckling or stress failure.
TopOpt.jl gives you the whole loop in one package: a finite-element solver,
density, level-set and feature-mapping design descriptions, filters and
penalties, objectives
and constraints that are differentiable through automatic differentiation, and
a range of optimizers.

<p align="center">
  <img src="docs/src/assets/gifs/simp_cantilever.gif" width="760" alt="A SIMP run on a 90 by 30 cantilever: the gray initial design sharpens into a black-and-white truss-like structure as the compliance falls from 946 to 187 over 91 iterations.">
</p>

## Installation

```julia
using Pkg
Pkg.add("TopOpt")
```

Visualization loads automatically with [Makie](https://docs.makie.org): add
`Makie` and a backend such as `GLMakie`, then `using TopOpt, Makie, GLMakie`.

## Quick start

Minimize the compliance of a cantilever with 30% of the material:

```julia
using TopOpt

problem = PointLoadCantilever((60, 20), (1.0, 1.0), 1.0, 0.3, 1.0)  # elements, element size, E, ν, load
solver = FEASolver(DirectSolver, problem; xmin=1e-6, penalty=PowerPenaltyFun(3.0))

comp = ComplianceFun(solver)
vol = VolumeFun(solver; fraction=true)
filter = DensityFilterFun(solver; rmin=2.0)
obj = x -> comp(filter(PseudoDensities(x)))
constr = x -> vol(filter(PseudoDensities(x))) - 0.3

x0 = fill(0.3, length(solver.vars))
model = Model(obj)
addvar!(model, zeros(length(x0)), ones(length(x0)))
add_ineq_constraint!(model, constr)
result = optimize(model, MMA87(), x0)

using Makie, GLMakie
visualize(problem; topology=filter(PseudoDensities(result.minimizer)).x)
```

The gradients of `obj` and `constr` come from automatic differentiation, so you
can swap in a stress, buckling or displacement function, or write your own,
without deriving a sensitivity by hand.

## What's inside

| | |
|---|---|
| **Physics** | 2D/3D linear elasticity on continuum and truss meshes; heat conduction with flux and convective boundaries; total-Lagrangian nonlinear mechanics with hyperelasticity, deformation plasticity, and hyperelastic damage; meshes generated in code or imported from Abaqus/FreeCAD `.inp` files |
| **Design descriptions** | element densities (SIMP, RAMP, continuation), also in B-spline space; binary designs (BESO, GESO, TOBS); level sets, both a sharp boundary-evolution method and a differentiable signed-distance map; feature mapping with capsules and moving morphable components or voids (MMC/MMV) in 2D and 3D; multi-material |
| **Objectives and constraints** | compliance, volume, displacement, von Mises stress (linear and finite-strain, p-norm, ε-relaxation), linear and nonlinear buckling/stability, compliant mechanisms, critical load, thermal compliance; mean, per-scenario and reliability-based compliance under uncertain loads |
| **Regularization** | density and sensitivity filters, Heaviside, sigmoid, and threshold projections, fixed and non-design regions |
| **Optimizers** | MMA, Ipopt, NLopt, augmented Lagrangian and nonlinear SDP through [Nonconvex.jl](https://github.com/JuliaNonconvex/Nonconvex.jl); TOBS and Juniper for mixed-integer problems; BESO and GESO |
| **Solvers and output** | direct sparse factorization and preconditioned CG (assembled or matrix-free); interactive Makie visualization; VTK export and STL export of 3D level-set designs |

The complete, linked list is in the
[documentation](https://topopt.dev/stable/#features)
([dev](https://topopt.dev/dev/#features)).

<table>
  <tr>
    <td width="33%"><img src="docs/src/assets/gifs/heat_tree.gif" alt="A volume-to-point heat-conduction tree grows branches toward a sink on the left edge as the penalty is raised from 1 to 3."></td>
    <td width="33%"><img src="docs/src/assets/gifs/tobs_run.gif" alt="A TOBS run on a cantilever: every element is 0 or 1 at every iteration, with added elements in green and removed ones in red."></td>
    <td width="33%"><img src="docs/src/assets/gifs/levelset_front.gif" alt="Level-set fronts moving at constant normal speed: an expanding square rounds its corners, a shrinking square keeps them sharp, and two disks merge."></td>
  </tr>
  <tr>
    <td align="center">Heat conduction: a volume-to-point tree (<a href="https://topopt.dev/dev/book/09-heat.html">book</a>)</td>
    <td align="center">Binary design with TOBS (<a href="https://topopt.dev/dev/book/06-tobs.html">book</a>)</td>
    <td align="center">Level-set front propagation (<a href="https://topopt.dev/dev/book/12-levelset.html">book</a>)</td>
  </tr>
  <tr>
    <td width="33%"><img src="docs/src/assets/gifs/feature_mapping.gif" alt="Four moving morphable components slide, stretch and rotate from a crossing pattern into a braced frame; the element densities of MorphableComponentDensityMap follow the component outlines."></td>
    <td width="33%"><img src="docs/book/figures/feature-mapping/representation_compare.png" alt="The same cantilever optimized with element densities, a level set, three capsules and sixteen moving morphable components."></td>
    <td width="33%"><img src="docs/book/figures/feature-mapping/mmc3d_run.png" alt="The MMC3d MBB beam optimized with 24 moving morphable components in 3D, before and after, with the compliance and volume histories."></td>
  </tr>
  <tr>
    <td align="center">Feature mapping: components to densities (<a href="https://topopt.dev/dev/book/feature-mapping-compare.html">book</a>)</td>
    <td align="center">One problem, four design representations (<a href="https://topopt.dev/dev/book/feature-mapping-compare.html">book</a>)</td>
    <td align="center">Moving morphable components in 3D (<a href="https://topopt.dev/dev/book/feature-mapping-mmc.html">book</a>)</td>
  </tr>
</table>

<details>
<summary>More examples: 3D, trusses, interactive visualization</summary>

![gif1](https://user-images.githubusercontent.com/19524993/138464511-2685f3fe-e7c5-482e-8b06-43ab0fb82990.gif)
![gif2](https://user-images.githubusercontent.com/19524993/138464828-88f0ffcb-01f7-43b7-8d17-f5d201e95aa3.gif)
![gif3](https://user-images.githubusercontent.com/19524993/138464845-d0b289b7-0fe9-4408-be57-fe697b5d671e.gif)
![gif4](https://user-images.githubusercontent.com/19524993/167059067-f08502a8-c62d-4d62-a2df-e132efc5e25c.gif)

</details>

## Tutorials

The [tutorials](https://topopt.dev/stable/tutorials/)
([dev](https://topopt.dev/dev/tutorials/)) are complete, executed examples:
compliance and volume minimization, stress-, buckling- and stability-constrained
design, heat sinks, multi-material design, trusses in 2D and 3D, level-set
optimization, B-spline and feature-mapping design, hyperelasticity, nonlinear
stress and SAND blocks, and design under uncertainty.

## The theory book

[**Topology Optimization with TopOpt.jl**](https://topopt.dev/stable/book/)
([dev](https://topopt.dev/dev/book/)) explains
the mathematics of topology optimization and of the finite-element analysis
behind it. Each chapter states the theory in the notation the package uses,
illustrates it with computed figures and animations, and points to a tutorial
that runs it.

<p align="center">
  <img src="docs/book/figures/index/two_paradigms.png" width="720" alt="The same computed cantilever described two ways: element densities on the left and a signed-distance level-set function on the right, positive in the solid and negative in the void.">
</p>

The book treats densities and level sets from the start, adds a part on
feature mapping, and is
organized so that you can read only the parts you need:

<details>
<summary>Chapter map</summary>
<p align="center">
  <img src="docs/book/figures/index/chapter_dependencies.png" width="820" alt="Chapter dependency map of the book: foundations, density-based topology optimization, derivatives and optimizers, the level-set method, extensions and applications, and practice and reference.">
</p>
</details>

## How to cite

The DOI of the TopOpt.jl archive, `10.5281/zenodo.7631277`, is shared by the
software and the theory book. Use the entry that matches what you cite. The
book has a **Cite** button on every page that builds these entries for you, and
machine-readable metadata is in [`CITATION.cff`](CITATION.cff) and
[`CITATION.bib`](CITATION.bib).

<details>
<summary><b>The book</b></summary>

```bibtex
@book{TopOptBook,
  title={Topology Optimization with TopOpt.jl},
  author={Tarek, Mohamed and {The TopOpt.jl contributors}},
  edition={1},
  year={2026},
  doi={10.5281/zenodo.7631277},
  url={https://topopt.dev/v0.18.0/book/index.html}
}
```

A single chapter: use `@incollection` with the chapter number, for example
Chapter 6, *From Density to Stiffness*:

```bibtex
@incollection{TopOptBookCh6,
  title={From Density to Stiffness},
  author={Tarek, Mohamed and {The TopOpt.jl contributors}},
  booktitle={Topology Optimization with TopOpt.jl},
  chapter={6},
  edition={1},
  year={2026},
  doi={10.5281/zenodo.7631277},
  url={https://topopt.dev/v0.18.0/book/02-material.html}
}
```

</details>

<details>
<summary><b>The software</b> (cite together with the two conference papers)</summary>

```bibtex
@software{TopOptjl,
  title={TopOpt.jl},
  author={Tarek, Mohamed and Huang, Yijiang and Pereira, Lucas and Beckett, Joseph},
  version={0.18.0},
  year={2026},
  license={MIT},
  doi={10.5281/zenodo.7631277},
  url={https://github.com/JuliaTopOpt/TopOpt.jl}
}

@inproceedings{tarek2019topoptjl,
  title={TopOpt.jl: An efficient and high-performance package for topology optimization of continuum structures in the Julia programming language},
  author={Tarek, Mohamed},
  booktitle={Proceedings of the 13th World Congress of Structural and Multidisciplinary Optimization},
  year={2019}
}

@inproceedings{huang2021topoptjl,
  title={TopOpt.jl: Truss and Continuum Topology Optimization, Interactive Visualization, Automatic Differentiation and More},
  author={Huang, Yijiang and Tarek, Mohamed},
  booktitle={Proceedings of the 14th World Congress of Structural and Multidisciplinary Optimization},
  year={2021}
}
```

The [2021 paper](https://web.mit.edu/yijiangh/www/papers/topopt_jl_WCSMO2021.pdf) is freely available.

</details>

## Contribute

We welcome new contributors! See the
[open issues](https://github.com/JuliaTopOpt/TopOpt.jl/issues) for
beginner-friendly and research-oriented tasks, or open a new issue to discuss
your idea. Corrections to the theory book are welcome too: every page has a
**Report an issue** link.

## Questions?

Join us on the #topopt channel in the [Julia Slack](https://julialang.org/slack/),
or open an issue.
