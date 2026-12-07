"""
    QuantileRandomForests

A pure-Julia implementation of **Quantile Regression Forests** (Meinshausen,
2006) with an [MLJ](https://juliaai.github.io/MLJ.jl/) model interface.

A standard random forest averages the mean target value in each leaf. A quantile
regression forest instead **keeps the training targets that fall in each leaf** and,
at prediction time, builds the empirical conditional distribution `F(y | x)` from
those values across all trees. This yields any conditional quantile — enabling
**prediction intervals** and **uncertainty estimates**, not just point predictions.

# Exports
- [`QuantileRandomForestRegressor`](@ref) — the model (an `MLJModelInterface.Deterministic`).
- [`predict_quantiles`](@ref) — predict arbitrary quantiles (the main non-MLJ entry point).
- [`predict_mean_and_quantiles`](@ref) — single-pass conditional mean + quantiles.
- [`predict_mean`](@ref) — fast conditional mean (`E[Y | X = x]`).
- [`predict_median`](@ref) — convenience for the median (`q = 0.5`).
- [`weighted_quantile`](@ref) — the underlying weighted-quantile primitive.

# Quick start (MLJ)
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

ŷ = predict(mach, X)                                     # median (point prediction)

# Arbitrary quantiles (or mean + quantiles in one pass) — pass the machine directly:
qs = predict_quantiles(mach, X; quantiles=[0.05, 0.5, 0.95])
#   qs[:, 1] = 5th pct   qs[:, 2] = median   qs[:, 3] = 95th pct
μ, qs = predict_mean_and_quantiles(mach, X; quantiles=[0.05, 0.5, 0.95])

feature_importances(mach)                                # impurity-based, descending
```

# Quick start (standalone, no MLJ)
```julia
using QuantileRandomForests, Random

X = randn(500, 3)
y = 2 .* X[:, 1] .+ 0.3 .* randn(500)

model  = QuantileRandomForestRegressor(n_trees=100, rng=1)
result = QuantileRandomForests.fit!(model, X, y)          # returns a QRFitResult
qs     = predict_quantiles(result, X; quantiles=[0.1, 0.5, 0.9])
```

# Threading
Fitting parallelizes over trees with `Threads.@threads`; prediction splits samples into
chunks handled by `Threads.@spawn`ed tasks. Start Julia with `JULIA_NUM_THREADS>1`
(or `julia -t auto`) to use it.

# Reference
Nicolai Meinshausen, "Quantile Regression Forests", *Journal of Machine Learning
Research*, 7 (2006), 983–999. <https://www.jmlr.org/papers/v7/meinshausen06a.html>
"""
module QuantileRandomForests

using DecisionTree
using MLJModelInterface
using Random
using StatsBase
using Tables

const MMI = MLJModelInterface

include("types.jl")
include("quantiles.jl")
include("tree_utils.jl")
include("fit.jl")
include("predict.jl")
include("mlj_interface.jl")

const predict_mean = MMI.predict_mean
const predict_median = MMI.predict_median

export QuantileRandomForestRegressor,
       predict_quantiles,
       predict_median,
       predict_mean,
       predict_mean_and_quantiles,
       weighted_quantile

end # module
