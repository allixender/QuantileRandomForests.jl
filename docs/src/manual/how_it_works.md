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
3. Assign integer IDs to the tree's leaves with a depth-first traversal.
4. Route the in-bag draws — **with multiplicity** — through the tree, recording per
   leaf the *original* training indices that land there.

Leaf membership is **in-bag**, matching the reference Python implementations
(scikit-garden, sklearn-quantile, Zillow's quantile-forest). A sample drawn ``k`` times
appears ``k`` times in its leaf's index list, which is what reproduces bootstrap-count
weighting.

The fit result is the trees, a per-tree `objectid(leaf) => leaf_id` map, a per-tree
`leaf_id => indices` vector, and one shared copy of the training targets.

## Predict

For each query ``x``: drop it down every tree to a leaf, gather that leaf's training
targets with the weights described in [Quantile estimation](@ref), and compute the
requested quantile(s) of the pooled weighted distribution. All requested quantiles come
from the same gathered values, so asking for ten quantiles costs barely more than
asking for one.

## Storage

Leaves store **indices** into the shared `y_train`, never copies of the target values.
Leaf resolution at predict time is a single `objectid` hash lookup followed by a direct
vector index — one hash per (sample, tree) pair, then a cache-friendly gather.

## Limitations

- **No missing values** — `DecisionTree.jl` does not handle them; impute or drop first.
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
