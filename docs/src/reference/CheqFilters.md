# `CheqFilters`

This sub-module of `TopOpt` defines the filters that regularize density-based
topology optimization: they suppress checkerboards and make the result
independent of the mesh. There are two families: **density filters** smooth
the design variables, and the analysis sees the filtered field; **sensitivity
filters** leave the design alone and smooth its gradient instead.

```@meta
CurrentModule = TopOpt.CheqFilters
```

## Choosing a filter

Every filter takes a radius `rmin` in mesh units. A switch selects the
weighting (`kernel`) and, for sensitivity filters, how the weights are
combined (`scheme`). The defaults reproduce earlier TopOpt.jl releases.

| What you want | Call | Source |
|---|---|---|
| TopOpt.jl default (BESO two-stage weights) | `DensityFilterFun(solver; rmin)` | [HuangXie2010](@cite) |
| Classic density filter, as in the 88-line code | `DensityFilterFun(solver; rmin, kernel=:cone)` | [BrunsTortorelli2001](@cite), [Bourdin2001](@cite), [Andreassen2011](@cite) |
| Gaussian weights | `DensityFilterFun(solver; rmin, kernel=:gaussian)` (σ = R/3) or `kernel=GaussianKernel(0.5)` (σ = R/2) | [BrunsTortorelli2003](@cite), [WangWang2005](@cite) |
| Moving average | `DensityFilterFun(solver; rmin, kernel=:constant)` | [Sigmund2007](@cite) |
| PDE (Helmholtz) filter, no neighbour search | `DensityFilterFun(solver; rmin, kernel=:helmholtz)` | [LazarovSigmund2011](@cite) |
| Edge-preserving density filter | `BilateralDensityFilterFun(solver; rmin, σr)` | [WangWang2005](@cite), [Sigmund2007](@cite) |
| Dilate / erode / open / close / close-open / open-close | `MorphologyFilterFun(solver; rmin, operation, β)` | [Sigmund2007](@cite), [SchevenelsSigmund2016](@cite) |
| Density filter + projection | `ProjectedDensityFilterFun(solver; rmin, projection, kernel)` with `HeavisideProjectionFun`, `ModifiedHeavisideProjectionFun` or `ThresholdProjectionFun` | [Guest2004](@cite), [Sigmund2007](@cite), [WangLazarovSigmund2011](@cite) |
| Original sensitivity filter (99/88-line codes) | `SensFilterFun(solver; rmin, kernel=:cone, scheme=:sigmund)` | [Sigmund1997](@cite) |
| Same on meshes with varying element size | `scheme=:sigmund_volume` | [Sigmund2007](@cite) |
| Borrvall's variant | `scheme=:borrvall` | [Borrvall2001](@cite) |
| Without density weighting / mean filter | `scheme=:plain` with `kernel=:cone` / `:constant` | [Sigmund2001b](@cite), [Sigmund2007](@cite) |
| Bilateral sensitivity filter | `scheme=:bilateral`, `σr` | [WangWang2005](@cite) |
| PDE sensitivity filter | `SensFilterFun(solver; rmin, kernel=:helmholtz, scheme=:sigmund)` | [LazarovSigmund2011](@cite) |
| BESO filter (default) | `SensFilterFun(solver; rmin)` | [HuangXie2010](@cite) |

For the same `rmin` the filters differ in reach: the two-stage filter has a
wider footprint than the cone filter, the Gaussian a narrower effective one,
and the Helmholtz filter matches the cone filter's second moment
(`r = rmin/(2√3)`). Not included: the modified SIMP interpolation of Guo and
Gu (2004), which [Sigmund2007](@cite) shows does not reduce to SIMP as the
radius goes to zero.

## Abstract types

```@docs
AbstractCheqFilter
AbstractSensFilter
AbstractDensityFilter
```

## Kernels

```@docs
AbstractFilterKernel
TwoStageKernel
ConeKernel
GaussianKernel
ConstantKernel
HelmholtzKernel
filter_kernel
element_weight_matrix
HelmholtzFilterOperator
```

## Density filters

```@docs
DensityFilterFun
ProjectedDensityFilterFun
MorphologyFilterFun
BilateralDensityFilterFun
```

## Sensitivity filter

```@docs
SensFilterFun
design_dependent
gradient!
```
