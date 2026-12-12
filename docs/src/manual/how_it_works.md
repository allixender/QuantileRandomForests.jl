```@meta
CurrentModule = QuantileRandomForests
```

# How it works

## The idea

A regression tree partitions the feature space; each leaf holds the training samples
that fall in its cell. An ordinary random forest throws that set away and keeps only
its **mean**. A quantile regression forest keeps the set — or rather, keeps *indices*
into the training targets — so that at prediction time it can rebuild the conditional
distribution

```math
\hat{F}(y \mid x) = \sum_i w_i(x) \, \mathbb{1}(y_i \le y)
```

where the weights ``w_i(x)`` come from how often sample ``i`` shares a leaf with the
query ``x``, normalized per tree. Any conditional quantile is then a quantile of
``\hat{F}``, and the mean of ``\hat{F}`` is exactly what a plain random forest would
have predicted.

## Fit

For each tree ``t``:

1. Draw a subsample of the training rows — *without* replacement if
   `sampling_fraction < 1`, otherwise a full bootstrap *with* replacement.
2. Grow a CART regression tree (MSE splits) on that subsample via `DecisionTree.jl`.
3. Flatten each tree into contiguous arrays ([`FlatTree`](@ref)) assigning a 1-based
   integer ID to each leaf.
4. Route the in-bag draws — **with multiplicity** — through the flat tree, recording per
   leaf the *original* training indices that land there.

Leaf membership is **in-bag**, matching the reference Python implementations
(scikit-garden, sklearn-quantile, Zillow's quantile-forest). A sample drawn ``k`` times
appears ``k`` times in its leaf's index list, which is what reproduces bootstrap-count
weighting.

The fit result stores the flat routing trees, per-tree `leaf_id => indices` and
`leaf_id => mean` vectors, one shared copy of the training targets, the impurity
importances (computed at fit time), and — unless `keep_trees = false` — the original
`DecisionTree.Root` trees for `fitted_params`.

## Predict

For each query ``x``:

- `predict_quantiles` drops ``x`` down every tree to a leaf, gathers that leaf's
  training targets with the weights described in [Quantile estimation](@ref), adds them
  into the distinct training targets (sorted once per call), and evaluates all requested
  quantiles in one ascending pass — no per-sample sort.
- `predict_mean` routes ``x`` through the flat trees and averages the precomputed
  `leaf_means` directly in ``O(T \cdot \text{depth})`` without gathering indices or
  sorting.
- `predict_mean_and_quantiles` accumulates the leaf-mean sum during the single quantile
  traversal pass, returning `(mean = ..., quantiles = ...)` with virtually zero extra cost.

## Storage

Leaves store **indices** into the shared `y_train`, never copies of the target values.
Each tree is flattened into contiguous arrays ([`FlatTree`](@ref)) for serialization-safe,
cache-friendly routing without `Dict` or `objectid` lookups, followed by a direct vector
index into `leaf_indices`.

## Limitations

- **No missing or non-finite training values** — `DecisionTree.jl` does not handle
  them; `missing`, `NaN` or `Inf` in `X` or `y` raise an `ArgumentError` at fit time.
  Impute or drop first. At prediction time, rows with non-finite features yield `NaN`
  (see [Prediction API](@ref)).
- **Columns by name and order** — a forest fitted on a table only accepts prediction
  tables with the same column names in the same order.
- **Numeric inputs only** (`Continuous` / `Count`) — encode categoricals before
  fitting. `OrderedFactor` is not accepted, though the reference DecisionTree interface
  takes it.
- **Single-output regression** — one target `y`; no multi-output.
- **Empty leaves** — if a query reaches leaves with no in-bag members in *every* tree
  (rare; tiny forests or extreme subsampling), that row's quantiles are `NaN`.
- **Deterministic, not probabilistic** — `predict` returns a point value rather than a
  distribution object. This is a deliberate design decision, so the model stays a
  drop-in replacement for `RandomForestRegressor`; see the
  [Design notes](@ref).
- **Extrapolation** — like any forest, predicted quantiles are bounded by the range of
  the training targets. The model cannot predict beyond what it has seen.

## Reference

Nicolai Meinshausen, "Quantile Regression Forests", *Journal of Machine Learning
Research*, 7 (2006), 983–999.
<https://www.jmlr.org/papers/v7/meinshausen06a.html>
