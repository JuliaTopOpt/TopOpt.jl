# TopOpt.jl Tutorials

The executable Quarto tutorials are assembled into the online documentation at
[TopOpt.jl Tutorials](https://juliatopopt.github.io/TopOpt.jl/stable/tutorials/).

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
