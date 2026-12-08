```@meta
CurrentModule = QuantileRandomForests
```

# QuantileRandomForests.jl

A pure-Julia implementation of **Quantile Regression Forests**
([Meinshausen, 2006](https://www.jmlr.org/papers/v7/meinshausen06a.html)) with an
[MLJ](https://juliaai.github.io/MLJ.jl/) model interface.

Where an ordinary random forest predicts the **mean** of the training targets in each
leaf, a quantile regression forest **keeps the target values** that fall in each leaf
and reconstructs the conditional distribution ``F(y \mid x)`` from those values across
all trees. From that distribution you can read off **any quantile** — so a single
fitted forest gives you point predictions *and* prediction intervals.

- Multi-threaded fitting and prediction.
- Meinshausen-exact **weighted** quantiles (with an optional faster pooling mode).
- Five interpolation methods (`:linear`, `:lower`, `:higher`, `:midpoint`, `:nearest`).
- Full MLJ integration: `machine`, `fit!`, `predict`, `evaluate`, `CV`, tuning,
  pipelines, and `ConformalPrediction.jl`.

## Installation

The package is not registered; add it from GitHub, or by path for local development:

```julia
using Pkg
Pkg.add(url="https://github.com/allixender/QuantileRandomForests.jl")

# or, for local development
Pkg.develop(path="path/to/QuantileRandomForests.jl")
```

Requires **Julia ≥ 1.10** and **DecisionTree.jl 0.12**. To use the multi-threaded
fit/predict, start Julia with more than one thread:

```bash
julia -t auto          # or: JULIA_NUM_THREADS=4 julia
```

## Quick start

```julia
using MLJ, QuantileRandomForests

X, y = make_regression(1000, 5; noise=0.5, rng=42)

model = QuantileRandomForestRegressor(
    n_trees          = 200,
    min_samples_leaf = 10,
    quantiles        = [0.05, 0.5, 0.95],
    rng              = 42,
)

mach = machine(model, X, y)
fit!(mach)

ŷ  = predict(mach, X)                                       # median (point prediction)
qs = predict_quantiles(mach, X; quantiles=[0.05, 0.5, 0.95]) # (n_samples, 3)
```

Without MLJ:

```julia
using QuantileRandomForests

X = randn(500, 3)                      # rows = samples, columns = features
y = 2 .* X[:, 1] .+ 0.3 .* randn(500)

model  = QuantileRandomForestRegressor(n_trees=100, rng=1)
result = QuantileRandomForests.fit!(model, X, y)             # a QRFitResult
qs     = predict_quantiles(result, X; quantiles=[0.1, 0.5, 0.9])
```

## Where to go next

| Page | Contents |
|------|----------|
| [Hyperparameters](@ref) | Every knob, its default, and what it does. |
| [Prediction API](@ref) | Point predictions, quantiles, conditional mean, and when to use each. |
| [Quantile estimation](@ref) | Weighted vs. pooled quantiles, interpolation methods. |
| [How it works](@ref) | The fit/predict algorithm and its limitations. |
| [Performance and threading](@ref) | Parallelism, memory layout, tuning for size. |
| [Getting started](@ref) | Worked example: standalone and MLJ side by side. |
| [Prediction intervals](@ref) | Coverage, width, heteroscedastic noise, pinball loss. |
| [MLJ workflows](@ref) | Evaluation, tuning, importances, pipelines, serialization. |
| [Shapley values with ShapML](@ref) | Explaining the median, an upper quantile, and the interval width. |
| [API reference](@ref) | Docstrings for everything exported. |
| [Design notes](@ref) | Why the MLJ interface looks the way it does. |

## Reference

Nicolai Meinshausen, "Quantile Regression Forests", *Journal of Machine Learning
Research*, 7 (2006), 983–999.
<https://www.jmlr.org/papers/v7/meinshausen06a.html>
