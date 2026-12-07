```@meta
CurrentModule = QuantileRandomForests
```

# API reference

```@index
```

## Module

```@docs
QuantileRandomForests
```

## Model

```@docs
QuantileRandomForestRegressor
```

## Fitting

```@docs
QuantileRandomForests.fit!
QuantileRandomForests.QRFitResult
QuantileRandomForests.FlatTree
```

## Prediction

```@docs
predict_quantiles
predict_mean_and_quantiles
predict_mean
predict_median
```

## Quantile primitive

```@docs
weighted_quantile
```

## MLJ interface

The model implements the following `MLJModelInterface` methods; consult the
[MLJ documentation](https://juliaai.github.io/MLJ.jl/) for their general contract.

| Method | Behaviour here |
|--------|----------------|
| `fit` | Grows the forest; returns `(QRFitResult, nothing, report)`. |
| `predict` | The **median**, or the single configured quantile. |
| `predict_mean` | Fast conditional mean (`E[Y | X = x]`) via precomputed leaf means. |
| `predict_median` | Median (`q = 0.5`), matching `predict` for multi-quantile models. |
| `reformat` / `selectrows` | Data front end: table → `Matrix{Float64}` once, folds as views. |
| `fitted_params` | `(trees, n_trees, n_train, quantiles)`. |
| `feature_importances` | Impurity-based, `Symbol => Float64`, descending, sums to 1. |
| `clean!` | Resets out-of-range hyperparameters with a message (does not throw). |
| `metadata_model` | `input_scitype = Table(Continuous, Count)`, `target_scitype = AbstractVector{Continuous}`. |

`report(mach)` carries `(features, n_trees, n_samples, n_features)`, where `features`
is the vector of input column names.

### Machine methods (package extension)

Loading MLJBase — which `using MLJ` does — activates
`QuantileRandomForestsMLJBaseExt` and adds:

```julia
predict_quantiles(mach::Machine, Xnew; quantiles, interpolation, weighted)
predict_mean_and_quantiles(mach::Machine, Xnew; quantiles, interpolation, weighted)
predict_mean(mach::Machine{QuantileRandomForestRegressor}, Xnew; weighted)
predict_median(mach::Machine{QuantileRandomForestRegressor}, Xnew; interpolation, weighted)
```

All extract the `QRFitResult` from the fitted machine and validate table column names and
order against `report(mach).features`. Composite machines (pipelines, tuned models) do
not expose a `QRFitResult`, so `predict_quantiles` / `predict_mean_and_quantiles` raise
an error naming the problem.
