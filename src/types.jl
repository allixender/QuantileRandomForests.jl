"""
    QuantileRandomForestRegressor

A quantile regression forest (Meinshausen 2006). Trains a standard random forest
but retains, for every leaf, the *in-bag* training-sample indices that fall in it,
enabling prediction of arbitrary conditional quantiles at prediction time.

# Hyperparameters
- `n_trees::Int = 100`: Number of trees in the forest.
- `max_depth::Int = -1`: Maximum depth of each tree (`-1` = unlimited).
- `min_samples_leaf::Int = 5`: Minimum samples per leaf. Larger ⇒ smoother
  quantiles. Meinshausen (2006) recommends keeping this reasonably large (5–20).
- `min_samples_split::Int = 2`: Minimum samples required to split a node.
- `n_subfeatures::Int = 0`: Features considered per split. `0` = all features,
  `-1` = `round(sqrt(n_features))` (DecisionTree.jl convention).
- `sampling_fraction::Float64 = 0.7`: Per-tree sample fraction. `< 1.0` draws
  *without* replacement; `>= 1.0` draws a full bootstrap *with* replacement.
- `quantiles::Vector{Float64} = [0.1, 0.5, 0.9]`: Default quantiles to predict.
  Overridable at prediction time.
- `interpolation::Symbol = :linear`: Interpolation for quantiles between data
  points. One of `:linear`, `:lower`, `:higher`, `:midpoint`, `:nearest`.
- `weighted::Bool = true`: If `true`, use Meinshausen-exact weighted quantiles
  (sample `i` gets weight `(1/T) * sum_t 1(i in leaf_t) / |leaf_t|`). If `false`,
  pool leaf values with equal weight (correct only under uniform leaf sizes).
- `rng::Union{Int,AbstractRNG} = Random.GLOBAL_RNG`: Random seed or RNG.

# MLJ usage
```julia
using MLJ, QuantileRandomForests
model = QuantileRandomForestRegressor(n_trees=200, quantiles=[0.05, 0.5, 0.95], rng=42)
mach  = machine(model, X, y); fit!(mach)
ŷ     = predict(mach, X)                    # returns the median by default
```
Through MLJ, `predict` returns the **median** (or the single configured quantile
if `length(quantiles) == 1`), making the model a drop-in replacement for a
`RandomForestRegressor`. It also composes with `evaluate`, `CV`, `TunedModel`,
pipelines, and `ConformalPrediction.jl`.

# Predicting multiple quantiles
The full conditional distribution is exposed via [`predict_quantiles`](@ref), which
accepts the machine (when MLJBase is loaded) or the *fit result* (`mach.fitresult`, or
the value returned by the standalone `fit!`) so it can also be used without MLJ:
```julia
qs = predict_quantiles(mach, X; quantiles=[0.1, 0.5, 0.9])             # (n_samples, 3)
qs = predict_quantiles(mach.fitresult, X; quantiles=[0.1, 0.5, 0.9])   # same
```

# Notes
- Inputs must be numeric (`Continuous` or `Count`). Encode categoricals first
  (e.g. one-hot); `OrderedFactor` is not accepted.
- `feature_importances(mach)` reports impurity-based importances, descending.
- Missing values are not supported by the underlying `DecisionTree.jl`.
- `quantiles`, `interpolation`, and `weighted` can all be overridden per call in
  `predict_quantiles`, so a single fitted forest answers any quantile query.

See also [`predict_quantiles`](@ref), [`predict_median`](@ref).
"""
mutable struct QuantileRandomForestRegressor <: MMI.Deterministic
    n_trees::Int
    max_depth::Int
    min_samples_leaf::Int
    min_samples_split::Int
    n_subfeatures::Int
    sampling_fraction::Float64
    quantiles::Vector{Float64}
    interpolation::Symbol
    weighted::Bool
    rng::Union{Int,AbstractRNG}
end

function QuantileRandomForestRegressor(;
    n_trees::Int = 100,
    max_depth::Int = -1,
    min_samples_leaf::Int = 5,
    min_samples_split::Int = 2,
    n_subfeatures::Int = 0,
    sampling_fraction::Float64 = 0.7,
    quantiles::Vector{Float64} = [0.1, 0.5, 0.9],
    interpolation::Symbol = :linear,
    weighted::Bool = true,
    rng::Union{Int,AbstractRNG} = Random.GLOBAL_RNG,
)
    return QuantileRandomForestRegressor(
        n_trees, max_depth, min_samples_leaf, min_samples_split,
        n_subfeatures, sampling_fraction, quantiles, interpolation, weighted, rng,
    )
end

"""
Fitted result: the trees, per-tree leaf maps, and the shared training targets.

- `trees`: `Root{...}` objects from DecisionTree.jl (traverse via `tree.node`).
- `leaf_id_maps[t]`: `objectid(leaf) => integer_leaf_id` for tree `t`.
- `leaf_indices[t][leaf_id]`: original in-bag training indices (with multiplicity)
  that landed in that leaf.
- `y_train`: original training target values (indexed by the stored indices).
"""
struct QRFitResult
    trees::Vector{Any}
    leaf_id_maps::Vector{Dict{UInt64,Int}}
    leaf_indices::Vector{Vector{Vector{Int}}}
    y_train::Vector{Float64}
    quantiles::Vector{Float64}
    interpolation::Symbol
    weighted::Bool
end
