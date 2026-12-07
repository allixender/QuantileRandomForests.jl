# QuantileRandomForests.jl

[![Docs (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://allixender.github.io/QuantileRandomForests.jl/dev/)
[![CI](https://github.com/allixender/QuantileRandomForests.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/allixender/QuantileRandomForests.jl/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A pure-Julia implementation of **Quantile Regression Forests** (Meinshausen, 2006)
with an [MLJ](https://juliaai.github.io/MLJ.jl/) model interface.

Where an ordinary random forest predicts the **mean** of the training targets in
each leaf, a quantile regression forest **keeps the target values** that fall in
each leaf and reconstructs the full conditional distribution `F(y | x)` from those
values across all trees. From that distribution you can read off **any quantile** —
so a single fitted forest gives you point predictions *and* prediction intervals /
uncertainty estimates.

- Multi-threaded fitting (`Threads.@threads`) and prediction (`Threads.@spawn`).
- Meinshausen-exact **weighted** quantiles (with a faster equal-weight pooling mode).
- Five interpolation methods (`:linear`, `:lower`, `:higher`, `:midpoint`, `:nearest`).
- Full MLJ integration: `machine`, `fit!`, `predict`, `evaluate`, `CV`, tuning,
  pipelines, and `ConformalPrediction.jl`.

---

## Table of contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Hyperparameters](#hyperparameters)
- [Prediction API](#prediction-api)
- [Documentation](#documentation)
- [Reference](#reference)

---

## Installation

The package is not registered; add it from GitHub, or by path for local development:

```julia
using Pkg
Pkg.add(url="https://github.com/allixender/QuantileRandomForests.jl")

# or
Pkg.develop(path="path/to/QuantileRandomForests.jl")
```

Dependencies (`DecisionTree`, `MLJModelInterface`, `StatsBase`, `Tables`, …) resolve
automatically. Requires **Julia ≥ 1.10** and **DecisionTree.jl 0.12**.

To use the multi-threaded fit/predict, start Julia with more than one thread:

```bash
julia -t auto          # or: JULIA_NUM_THREADS=4 julia
```

---

## Quick start

### With MLJ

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

ŷ = predict(mach, X)          # median (point prediction), length == nrows(X)

# Arbitrary quantiles — or conditional mean + quantiles in one pass — from the same forest:
qs    = predict_quantiles(mach, X; quantiles=[0.05, 0.5, 0.95])
μ, qs = predict_mean_and_quantiles(mach, X; quantiles=[0.05, 0.5, 0.95])
# qs[:, 1] = 5th pct   qs[:, 2] = median   qs[:, 3] = 95th pct   μ = conditional mean

feature_importances(mach)     # [:x1 => 0.62, :x3 => 0.11, …], descending
```

### Standalone (no MLJ)

```julia
using QuantileRandomForests, Random

X = randn(500, 3)                      # rows = samples, columns = features
y = 2 .* X[:, 1] .+ 0.3 .* randn(500)

model  = QuantileRandomForestRegressor(n_trees=100, rng=1)
result = QuantileRandomForests.fit!(model, X, y)     # returns a QRFitResult

qs    = predict_quantiles(result, X; quantiles=[0.1, 0.5, 0.9])
μ, qs = predict_mean_and_quantiles(result, X; quantiles=[0.1, 0.5, 0.9])
ŷ     = predict_median(result, X)
μ_rf  = predict_mean(result, X)
```

> `X` has **one sample per row**. Any real `AbstractMatrix` works, as does a Tables.jl
> table (e.g. a `DataFrame`) — it is converted to `Matrix{Float64}` internally.

---

## Hyperparameters

Set via keyword arguments to `QuantileRandomForestRegressor(; …)`.

| Name | Type | Default | Meaning |
|------|------|---------|---------|
| `n_trees` | `Int` | `100` | Number of trees in the forest. |
| `max_depth` | `Int` | `-1` | Maximum tree depth; `-1` = unlimited. |
| `min_samples_leaf` | `Int` | `5` | Minimum samples per leaf. Larger ⇒ smoother quantiles; Meinshausen suggests 5–20. |
| `min_samples_split` | `Int` | `2` | Minimum samples required to split a node. |
| `n_subfeatures` | `Int` | `0` | Features considered per split. `0` = all, `-1` = `round(sqrt(n_features))`. |
| `sampling_fraction` | `Float64` | `0.7` | Per-tree sample fraction. `< 1.0` ⇒ subsample **without** replacement; `≥ 1.0` ⇒ full bootstrap **with** replacement. |
| `quantiles` | `Vector{Float64}` | `[0.1, 0.5, 0.9]` | Default quantiles at predict time (overridable per call). |
| `interpolation` | `Symbol` | `:linear` | Interpolation between leaf values: `:linear`, `:lower`, `:higher`, `:midpoint`, `:nearest`. |
| `weighted` | `Bool` | `true` | `true` = Meinshausen-exact weighted quantiles; `false` = equal-weight pooling. |
| `keep_trees` | `Bool` | `true` | Keep the DecisionTree.jl tree objects (for `fitted_params`). Not needed for prediction or importances; `false` saves roughly 40 % of the fit result's memory. |
| `rng` | `Int` or `AbstractRNG` | `default_rng()` | Random seed or RNG (for reproducibility). |

Hyperparameters are validated by MLJ's `clean!`: out-of-range values are reset to
sane defaults with an explanatory message rather than erroring.

---

## Prediction API

There are four ways to get predictions from a single fitted forest:

| Call | Returns | Use when |
|------|---------|----------|
| `predict(mach, Xnew)` | `Vector` — the **median** (or the single configured quantile) | Standard MLJ point-prediction workflow. |
| `predict_quantiles(fr_or_mach, X; quantiles, interpolation, weighted)` | `Matrix{Float64}` `(n_samples, n_quantiles)` | Quantiles / intervals. |
| `predict_mean_and_quantiles(fr_or_mach, X; quantiles, interpolation, weighted)` | `(; mean, quantiles)` | Both conditional mean and quantiles in **one pass** over the trees. |
| `predict_mean(fr_or_mach, X; weighted)` | `Vector{Float64}` — the conditional mean | Fast standard-RF mean without gathering/sorting (`O(T * depth)`). |
| `predict_median(fr_or_mach, X; interpolation, weighted)` | `Vector{Float64}` — the median | You want just the median. |

`predict_quantiles`, `predict_mean_and_quantiles`, `predict_mean`, and `predict_median`
accept either a **fit result** (the value returned by standalone `fit!`, or
`mach.fitresult`) or, when MLJBase is loaded, the **machine** itself. The fit-result
form keeps them usable without MLJ loaded. Either way you can query any quantiles (and
the conditional mean) from a forest that was fitted once:

```julia
qs   = predict_quantiles(fr, Xm)                          # uses the model's default quantiles
q90  = predict_quantiles(fr, Xm; quantiles=[0.9])         # a different quantile, no refit
qlin = predict_quantiles(fr, Xm; interpolation=:nearest)  # a different interpolation, no refit
```

`X` may be a real `AbstractMatrix` or a Tables.jl table — no manual
`Float64.(MLJ.matrix(X))` conversion is needed.

**Input checks.** Training features and targets must be finite (`missing`, `NaN`, `Inf`
raise an `ArgumentError`). At prediction time, a row with a non-finite feature (e.g.
raster nodata) predicts `NaN` instead of a silently mis-routed value. A forest fitted on
a table stores its column names, and every prediction path — including MLJ
`predict(mach, X)` — rejects tables whose columns differ in name or order.

---

## Documentation

Full documentation — worked examples, the algorithm, and the API reference — is built
with [Documenter](https://documenter.juliadocs.org/) and
[Literate](https://fredrikekre.github.io/Literate.jl/):

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
# open docs/build/index.html
```

It covers:

| | |
|---|---|
| **Manual** | Hyperparameters · Prediction API · Quantile estimation (weighted vs. pooling, interpolation) · How it works · Performance and threading |
| **Examples** | Getting started · Prediction intervals (coverage, width, heteroscedastic noise, pinball loss) · Quantile options · MLJ workflows (evaluation, tuning, importances, pipelines, serialization) · Shapley values with ShapML (explaining the median, an upper quantile and the interval width) |
| **API reference** | Every exported function, plus the MLJ interface methods |

Design rationale, the MLJ interface-hardening record, implementation pitfalls and open
work live in **[misc/DESIGN.md](misc/DESIGN.md)**.

---

## Reference

Nicolai Meinshausen, "Quantile Regression Forests", *Journal of Machine Learning
Research*, 7 (2006), 983–999.
<https://www.jmlr.org/papers/v7/meinshausen06a.html>
