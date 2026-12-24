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
- Heat conduction: conductivity tree, heat sink, and convection (Robin)
  boundary-condition benchmarks
- Stress and buckling: global stress, local stress, and buckling constraints
- Stochastic and reliability-based topology optimization
- Truss optimization in 2D and 3D, including stress and mixed-integer designs
- Solvers, preconditioners, Abaqus INP import, and VTK export
- Problem types, plane stress/strain, both L-beam mesh modes, and custom
  problem definitions

## Theory

```@raw html
<p>The methods behind these tutorials are explained in the <a href="../book/index.html">theory book</a>. Each tutorial also links to the chapter that covers its method:</p>
<ul>
<li>Problem and standard formulation: <a href="../book/01-problem.html">The Standard Problem</a> (volume minimization)</li>
<li>SIMP, continuation SIMP, penalties: <a href="../book/02-material.html">From Density to Stiffness</a></li>
<li>Projected density filter: <a href="../book/03-filters.html">Filters and Projections</a></li>
<li>Optimizers, BESO, GESO, simultaneous analysis: <a href="../book/05-optimizers.html">Optimizers</a> part</li>
<li>Stress constraints (local, global, truss): <a href="../book/07-stress.html">Stress Constraints</a> and <a href="../book/07b-stress-implementation.html">Stress Sensitivities and Implementation</a></li>
<li>Buckling constraints: <a href="../book/08-buckling.html">Buckling Constraints</a></li>
<li>TOBS: <a href="../book/06-tobs.html">Binary Optimization with TOBS</a></li>
<li>Level-set method and design representation: <a href="../book/12-levelset.html">The Level-Set Method</a> part</li>
<li>Heat conduction: <a href="../book/09-heat.html">Heat Conduction</a></li>
<li>Truss optimization: <a href="../book/10-truss.html">Truss Optimization</a></li>
<li>Multi-material design: <a href="../book/11-multimaterial.html">Multi-Material Design</a></li>
<li>Stochastic and reliability-based design: <a href="../book/13-stochastic.html">Stochastic and Reliability-Based Design</a></li>
</ul>
```
