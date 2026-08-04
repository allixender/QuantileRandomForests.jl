```@meta
CurrentModule = QuantileRandomForests
```

# Prediction API

There are three ways to get predictions, from highest to lowest level.

| Call | Returns | Use when |
|------|---------|----------|
| `predict(mach, Xnew)` | `Vector` — the **median** (or the single configured quantile) | Standard MLJ point-prediction workflow. |
| `predict_quantiles(mach, Xnew; …)` | `Matrix{Float64}` `(n_samples, n_quantiles)` | Quantiles / intervals from a fitted machine. |
| `predict_quantiles(fr, X; quantiles, interpolation, weighted)` | `Matrix{Float64}` | Same, without MLJ — from a standalone fit result. |
| `predict_median(fr, X)` / `predict_median(mach, X)` | `Vector{Float64}` — the median | You want just the median. |

[`predict_quantiles`](@ref) and [`predict_median`](@ref) accept either a **fit result**
(the value returned by the standalone `fit!`, or `mach.fitresult`) or, when MLJBase is
loaded, the **machine** itself. The fit-result form keeps them usable without MLJ
loaded.

## Querying a fitted forest

Everything about the quantile computation can be changed per call. The forest is
fitted once; the quantiles you ask of it are free:

```julia
qs   = predict_quantiles(fr, X)                          # the model's default quantiles
q90  = predict_quantiles(fr, X; quantiles=[0.9])         # a different quantile, no refit
qlow = predict_quantiles(fr, X; interpolation=:nearest)  # a different interpolation, no refit
qpool = predict_quantiles(fr, X; weighted=false)         # pooled instead of weighted
```

The returned matrix has one column per requested quantile, in the order requested:
`qs[:, j]` is `quantiles[j]` for every sample.

## Input formats

`X` may be a real `AbstractMatrix` with **one sample per row**, or any Tables.jl table
(a `DataFrame`, a `NamedTuple` of columns, `MLJ.table(matrix)`, …). Tables are converted
to `Matrix{Float64}` internally — no manual `Float64.(MLJ.matrix(X))` is needed.

Column types must be numeric (`Continuous` or `Count`). Integer columns are fine, which
matters because that is exactly what a one-hot encoder produces. `OrderedFactor` and
other categorical scitypes are **not** accepted; encode them first.

## Machines vs. fit results

```julia
using MLJ, QuantileRandomForests

mach = machine(model, X, y); fit!(mach)

predict_quantiles(mach, X; quantiles=[0.05, 0.5, 0.95])            # machine + table
predict_quantiles(mach.fitresult, X; quantiles=[0.05, 0.5, 0.95])  # fitresult + table
predict_quantiles(mach.fitresult, Xmatrix; quantiles=…)            # fitresult + matrix
predict_median(mach, X)
```

The machine methods live in a package extension that loads automatically when MLJBase
is present (so also under plain `using MLJ`). The core package therefore keeps a light
dependency set and works with no MLJ installed at all.

!!! warning "Composite machines"
    Pipelines and `TunedModel`s do not expose an inner `QRFitResult`, so
    `predict_quantiles(composite_mach, X)` raises an error saying so. To get quantiles
    out of a tuned configuration, refit `report(tmach).best_model` on its own machine —
    see [MLJ workflows](@ref).

## Standalone fitting

```@docs; canonical=false
QuantileRandomForests.fit!
```

`QuantileRandomForests.fit!` is deliberately **not exported**: the name would collide
with MLJ's `fit!` for machines. Always call it qualified.

## NaN rows

If a query sample lands in a leaf with no in-bag training members in *every* tree, its
quantiles are `NaN`. This is rare and essentially only happens with tiny forests or
extreme subsampling; if you see it, raise `sampling_fraction` or `n_trees`.
