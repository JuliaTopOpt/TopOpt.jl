# `Algorithms`

This sub-module of `TopOpt` defines topology-optimization-specific algorithms
(`BESO`, `GESO`). General-purpose nonlinear optimization (SIMP via `MMA87`/
`MMA02`, `TOBSAlg`, `IpoptAlg`, etc.) is handled through
[`Nonconvex.jl`](https://github.com/JuliaNonconvex/Nonconvex.jl), which
`TopOpt` re-exports. See the [Tutorials](../tutorials/index.md) for usage.

Both `BESO` and `GESO` accept an optional `representation` keyword
(defaulting to `DensityRepresentation(problem)`) and respect excluded cells
from `getdomainmask(problem)`. They operate on element-density design
variables; convert a `SignedDistanceDensityMap` with `DensityRepresentation(rep)`
if an equivalent element-density representation on the same problem and mask is
needed, and use the standard optimizer stack for optimization over nodal
level-set variables.

```@meta
CurrentModule = TopOpt.Algorithms
```

## Abstract type

```@docs
TopOptAlgorithm
```

## BESO

```@docs
BESO
```

## GESO

```@docs
GESO
```

