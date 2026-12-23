# TopOpt.jl Tutorials

The executable Quarto tutorials are assembled into the online documentation at
[TopOpt.jl Tutorials](https://topopt.dev/stable/tutorials/).

When viewing a local Documenter build, the fully rendered tutorial pages are not
copied into `docs/build/tutorials/`; browse the tutorial sources in
`docs/tutorials/` or use the online site. The tutorial set covers:

- Density-based methods: SIMP, continuation SIMP, BESO, GESO, TOBS,
  penalties, projected filters, and compliance-constrained volume minimization
- Level-set design representations, canonical problems, domain masks,
  representation-aware BESO/GESO, and shared-FEA 2D/3D drivers compared with
  the faithful OpenLSTO translation
- Heat conduction: conductivity tree and heat sink benchmarks
- Stress and buckling: global stress, local stress, and buckling constraints
- Stochastic and reliability-based topology optimization
- Truss optimization in 2D and 3D, including stress and mixed-integer designs
- Solvers, preconditioners, Abaqus INP import, and VTK export
- Problem types, plane stress/strain, both L-beam mesh modes, and custom
  problem definitions

## Theory

The methods behind these tutorials are explained in the [theory book](../book/index.html). Each tutorial also links to the chapter that covers its method:

- Problem and standard formulation: [Chapter 5](../book/01-problem.html) (volume minimization)
- SIMP, continuation SIMP, penalties: [Chapter 6](../book/02-material.html)
- Projected density filter: [Chapter 7](../book/03-filters.html)
- Optimizers, BESO, GESO, simultaneous analysis: [Chapters 14–19](../book/05-optimizers.html)
- Stress constraints (local, global, truss): [Chapter 20](../book/07-stress.html)
- Buckling constraints: [Chapter 21](../book/08-buckling.html)
- TOBS: [Chapter 22](../book/06-tobs.html)
- Level-set method and design representation: [Chapters 8–12](../book/12-levelset.html)
- Heat conduction: [Chapter 23](../book/09-heat.html)
- Truss optimization: [Chapter 24](../book/10-truss.html)
- Multi-material design: [Chapter 25](../book/11-multimaterial.html)
- Stochastic and reliability-based design: [Chapter 26](../book/13-stochastic.html)
