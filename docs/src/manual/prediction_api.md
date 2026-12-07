```@meta
CurrentModule = QuantileRandomForests
```

# Prediction API

From a single fitted forest you can query quantiles, the conditional mean, or both in a
single tree-traversal pass:

| Call | Returns | Use when |
|------|---------|----------|
| `predict(mach, Xnew)` | `Vector` — the **median** (or the single configured quantile) | Standard MLJ point-prediction workflow. |
| `predict_quantiles(fr_or_mach, X; quantiles, interpolation, weighted)` | `Matrix{Float64}` `(n_samples, n_quantiles)` | Quantiles / intervals. |
| `predict_mean_and_quantiles(fr_or_mach, X; quantiles, interpolation, weighted)` | `(; mean, quantiles)` | Both conditional mean and quantiles in **one pass** over the trees. |
| `predict_mean(fr_or_mach, X; weighted)` | `Vector{Float64}` — the conditional mean | Fast standard-RF mean without gathering or sorting. |
| `predict_median(fr_or_mach, X; interpolation, weighted)` | `Vector{Float64}` — the median | You want just the median. |

`predict_quantiles`, `predict_mean_and_quantiles`, `predict_mean`, and `predict_median`
accept either a **fit result** (the value returned by standalone `fit!`, or
`mach.fitresult`) or, when MLJBase is loaded, the **machine** itself. The fit-result
form keeps them usable without MLJ loaded.

## Single-pass mean + quantiles and fast conditional mean

```julia
μ, qs = predict_mean_and_quantiles(fr, X; quantiles=[0.05, 0.5, 0.95])
μ_only = predict_mean(fr, X)
```

With `weighted = true` (default), `predict_mean` equals `(1 / T) * sum_t mean(leaf_t(x))`
— the exact same conditional mean a standard `RandomForestRegressor` produces from the
same trees — while avoiding leaf-index gathering and sorting altogether (`O(T * depth)`).
With `MLJ`, you can also evaluate the conditional mean directly via
`evaluate(model, X, y; resampling=CV(), operation=predict_mean, measure=rmse)`.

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

### Column names are checked

When the forest was fitted on a **table**, the column names are stored in the fit result
(`fr.feature_names`). Every prediction path that receives a table checks them — MLJ
`predict(mach, X)`, `predict_quantiles`, `predict_mean`, `predict_median` and
`predict_mean_and_quantiles`, whether called with the machine or the fit result:

```julia
mach = machine(model, (a = xa, b = xb), y); fit!(mach)

predict(mach, (a = xa2, b = xb2))   # ✓ same columns, same order
predict(mach, (b = xb2, a = xa2))   # ArgumentError: columns in a different order
predict(mach, (a = xa2, c = xc2))   # ArgumentError: columns do not match
```

A reordered table would otherwise be converted column by column and give silently
wrong predictions. Select the columns in the training order (e.g.
`select(df, [:a, :b])`) before predicting. A plain matrix is taken as-is: the check is
skipped when either side has no names (fitted on a matrix, or predicting with one).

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

## Non-finite inputs and NaN rows

- **At fit time**, features and targets must be finite. `missing`, `NaN` or `Inf`
  anywhere in `X` or `y` raises an `ArgumentError` naming the first offending row and
  column. Impute or drop such rows first: DecisionTree.jl cannot split on `NaN` (every
  comparison is `false`), so fitting on it would silently produce a distorted forest.
- **At prediction time**, a row with any non-finite feature (`NaN`, `Inf`, e.g. raster
  nodata) yields `NaN` for every output of that row: all quantiles, the mean and the
  median. Other rows are unaffected, so a whole raster can be predicted in one call and
  nodata stays nodata. (Without this, a `NaN` feature would always take the right branch
  of every split and return a confident but meaningless value.) `missing` is still an
  error, because the table cannot be converted to a `Float64` matrix.
- **Empty leaves**: if a query sample lands in a leaf with no in-bag training members in
  *every* tree, its quantiles are `NaN` too. This is rare and essentially only happens
  with tiny forests or extreme subsampling; if you see it, raise `sampling_fraction` or
  `n_trees`.
