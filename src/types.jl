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
- `keep_trees::Bool = true`: Keep the `DecisionTree.jl` tree objects in the fit result
  (exposed via `fitted_params`). They are not needed for prediction or for
  `feature_importances` (computed at fit time either way), but take a large share of
  the fit result's memory (roughly 40 %, as they duplicate leaf contents); set `false`
  to drop them, e.g. for large forests or serialized models.
- `rng::Union{Int,AbstractRNG} = Random.default_rng()`: Random seed or RNG.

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
- Missing values are not supported by the underlying `DecisionTree.jl`, and training
  features must be finite (`NaN`/`Inf` raise an `ArgumentError` at fit time). At
  prediction time, a row with any non-finite feature yields `NaN` outputs for that row
  (e.g. raster nodata), never a silently routed value.
- When fitted on a table, the column names are stored and every table passed to a
  prediction function (including MLJ `predict`) must have the same columns in the same
  order; a mismatch raises an `ArgumentError`.
- `quantiles`, `interpolation`, and `weighted` can all be overridden per call in
  `predict_quantiles`, so a single fitted forest answers any quantile query.

See also [`predict_quantiles`](@ref), [`predict_median`](@ref), [`predict_mean`](@ref),
[`predict_mean_and_quantiles`](@ref).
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
    keep_trees::Bool
    rng::Union{Int,AbstractRNG}
end

function QuantileRandomForestRegressor(;
    n_trees::Int = 100,
    max_depth::Int = -1,
    min_samples_leaf::Int = 5,
    min_samples_split::Int = 2,
    n_subfeatures::Int = 0,
    sampling_fraction::Real = 0.7,
    quantiles = [0.1, 0.5, 0.9],
    interpolation::Symbol = :linear,
    weighted::Bool = true,
    keep_trees::Bool = true,
    rng::Union{Int,AbstractRNG} = Random.default_rng(),
)
    return QuantileRandomForestRegressor(
        n_trees, max_depth, min_samples_leaf, min_samples_split,
        n_subfeatures, Float64(sampling_fraction), collect(Float64, quantiles),
        interpolation, weighted, keep_trees, rng,
    )
end

"""
    FlatTree

Contiguous, serialization-safe routing representation of a `DecisionTree.jl` regression
tree for fast, allocation-free leaf lookup.

- `featid[i] > 0`: internal split node on feature `featid[i]` against `threshold[i]`,
  branching to `left[i]` (`x[f] < threshold[i]`) or `right[i]`.
- `featid[i] == 0`: leaf node whose 1-based leaf index is `left[i]`.
"""
struct FlatTree
    featid::Vector{Int32}
    threshold::Vector{Float64}
    left::Vector{Int32}
    right::Vector{Int32}
end

"""
Fitted result: the DecisionTree roots, flat routing trees, per-leaf training indices,
and the shared training targets.

- `trees`: `DecisionTree.Root` objects, exposed via `fitted_params`; empty when the model
  was fitted with `keep_trees = false`. Not used for prediction.
- `flat_trees`: contiguous [`FlatTree`](@ref) routing structures (safe under serialization
  and `deepcopy`).
- `leaf_indices[t][leaf_id]`: original in-bag training indices (with multiplicity)
  that landed in that leaf.
- `leaf_means[t][leaf_id]`: mean of `y_train` over `leaf_indices[t][leaf_id]` (`NaN` if
  empty).
- `y_train`: original training target values (indexed by the stored indices).
- `n_features`: number of input features seen at fit time.
- `feature_names`: column names of the training table, in order (empty when fitted on a
  plain matrix). Tables passed at prediction time are checked against them.
- `feature_importances`: impurity-based importances per feature (normalized per tree,
  averaged over trees), computed at fit time so they do not depend on `trees`.
"""
struct QRFitResult{R}
    trees::Vector{R}
    flat_trees::Vector{FlatTree}
    leaf_indices::Vector{Vector{Vector{Int}}}
    leaf_means::Vector{Vector{Float64}}
    y_train::Vector{Float64}
    n_features::Int
    feature_names::Vector{Symbol}
    feature_importances::Vector{Float64}
    quantiles::Vector{Float64}
    interpolation::Symbol
    weighted::Bool
end

function Base.show(io::IO, fr::QRFitResult)
    print(io, "QRFitResult(n_trees=", length(fr.flat_trees),
          ", n_train=", length(fr.y_train),
          ", n_features=", fr.n_features,
          ", quantiles=", fr.quantiles,
          ", interpolation=:", fr.interpolation,
          ", weighted=", fr.weighted, ")")
end
