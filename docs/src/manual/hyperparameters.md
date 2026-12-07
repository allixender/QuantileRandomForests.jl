```@meta
CurrentModule = QuantileRandomForests
```

# Hyperparameters

All of these are keyword arguments to `QuantileRandomForestRegressor(; …)`.

| Name | Type | Default | Meaning |
|------|------|---------|---------|
| `n_trees` | `Int` | `100` | Number of trees in the forest. |
| `max_depth` | `Int` | `-1` | Maximum tree depth; `-1` = unlimited. |
| `min_samples_leaf` | `Int` | `5` | Minimum samples per leaf. Larger ⇒ smoother quantiles; Meinshausen suggests 5–20. |
| `min_samples_split` | `Int` | `2` | Minimum samples required to split a node. |
| `n_subfeatures` | `Int` | `0` | Features considered per split. `0` = all, `-1` = `round(sqrt(n_features))`. |
| `sampling_fraction` | `Float64` | `0.7` | Per-tree sample fraction (`< 1.0` ⇒ subsample **without** replacement; `≥ 1.0` ⇒ full bootstrap **with** replacement; any `Real` accepted). |
| `quantiles` | `Vector{Float64}` | `[0.1, 0.5, 0.9]` | Default quantiles at predict time (any real iterable accepted; overridable per call). |
| `interpolation` | `Symbol` | `:linear` | Interpolation between leaf values: `:linear`, `:lower`, `:higher`, `:midpoint`, `:nearest`. |
| `weighted` | `Bool` | `true` | `true` = Meinshausen-exact weighted quantiles; `false` = equal-weight pooling. |
| `keep_trees` | `Bool` | `true` | Keep the DecisionTree.jl tree objects (for `fitted_params`). Not needed for prediction or importances; `false` saves roughly 40 % of the fit result's memory. |
| `rng` | `Int` or `AbstractRNG` | `default_rng()` | Random seed or RNG (for reproducibility). |

## Which ones matter

**`min_samples_leaf` is the one to tune.** It sets how many target values are
available in each leaf to estimate a quantile from. Too small and the tails are
noisy; too large and every quantile is dragged toward the marginal distribution.
It has far more influence on interval calibration than on the median. See
[Prediction intervals](@ref) for a sweep showing coverage and width as it varies.

**`n_trees`** mostly reduces the *variance* of the estimate — more trees means more
leaf values pooled per query. Returns diminish after a few hundred; cost is linear.

**`n_subfeatures`** trades tree decorrelation against per-tree fit quality. `0` (all
features) is the default here; `-1` gives the classic `sqrt(p)` random-forest
behaviour and is usually better when features are many and correlated.

**`sampling_fraction`** is not just a speed knob. Below `1.0` each tree sees a
subsample drawn *without* replacement; at `1.0` or above it is a full bootstrap
*with* replacement, and duplicate draws are kept with multiplicity — which is what
reproduces the bootstrap-count weighting of the original algorithm.

**`quantiles`, `interpolation` and `weighted`** are prediction-time settings that
happen to live on the model. They are stored in the fit result as defaults, but every
one of them can be overridden per call in [`predict_quantiles`](@ref) without
refitting. Setting them on the model only matters when something else drives
`predict` for you — a pipeline, `evaluate`, or a tuning loop.

**`keep_trees`** does not affect the model at all. The fitted forest is used for
prediction through compact routing arrays and per-leaf training indices; the original
`DecisionTree.Root` objects are kept only so that `fitted_params(mach).trees` can hand
them to you (to inspect splits, or to compute other importance measures later). They
duplicate the leaf contents and take roughly 40 % of the fit result's memory. Impurity
importances are computed at fit time either way. Set `keep_trees = false` for large
forests, or for models you serialize and ship.

!!! note "A single-quantile model"
    If `quantiles` has exactly one element, MLJ's `predict` returns *that* quantile
    instead of the median. This makes it possible to put, say, a 90th-percentile
    predictor inside a pipeline or a tuning loop that only understands point
    predictions.

## Validation

Hyperparameters are checked by MLJ's `clean!`, which **resets** out-of-range values to
sane defaults with an explanatory message rather than throwing:

| Check | On failure |
|-------|------------|
| `n_trees ≥ 1` | reset to `100` |
| `max_depth ≥ -1` | reset to `-1` |
| `min_samples_leaf ≥ 1` | reset to `5` |
| `min_samples_split ≥ 2` | reset to `2` |
| `n_subfeatures ≥ -1` | reset to `0` |
| `sampling_fraction` finite and `> 0` | reset to `0.7` |
| `interpolation ∈ {:linear, :lower, :higher, :midpoint, :nearest}` | reset to `:linear` |
| `quantiles` non-empty, finite, and every `q ∈ [0, 1]` | reset to `[0.1, 0.5, 0.9]` |
| integer `rng ≥ 0` | reset to `Random.default_rng()` |

```julia
model = QuantileRandomForestRegressor(n_trees=0, interpolation=:bogus)
MLJ.clean!(model)
# "n_trees must be ≥ 1; reset to 100. interpolation must be one of … reset to :linear. "
```

Constructing the model through `machine(model, X, y)` runs `clean!` for you and prints
the message at default verbosity.
