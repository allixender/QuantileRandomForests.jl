```@meta
CurrentModule = QuantileRandomForests
```

# Quantile estimation

Once a query has been routed to a leaf in every tree, all that is left is to compute a
quantile of the collected leaf values. Two settings govern that step: how the values
are **weighted**, and how the result is **interpolated** between two neighbouring
values. Both are prediction-time settings and can be changed per call.

## Weighted vs. pooling

For a query ``x``, let tree ``t`` route ``x`` to a leaf holding ``m_t`` in-bag training
samples, out of ``T`` trees.

**Weighted** (`weighted = true`, the default) is Meinshausen-exact. Each in-bag leaf
occurrence of training sample ``i`` gets weight

```math
w_i^{(t)} = \frac{1}{T \, m_t},
```

so every tree contributes total weight ``1/T``, split evenly among its leaf members.
The requested quantile is taken over the resulting weighted empirical distribution.
Samples drawn more than once by the bootstrap appear more than once, which reproduces
the bootstrap-count weighting of the original algorithm.

**Pooling** (`weighted = false`) pools all leaf values across trees and takes an
ordinary equal-weight quantile. That implicitly weights sample ``i`` by
``\sum_t \mathbb{1}(i \in \text{leaf}_t)`` **without** dividing by leaf size, so it
equals the weighted result **only when the contributing leaves are the same size**. It
is somewhat faster.

```julia
qw = predict_quantiles(fr, X; weighted=true)    # exact (default)
qp = predict_quantiles(fr, X; weighted=false)   # pooled approximation
```

Prefer the default unless you have profiled, need the extra speed, and know your leaves
are roughly uniform in size. Both paths run through the same
[`weighted_quantile`](@ref) routine (pooling simply passes equal weights), so the
interpolation semantics are identical either way.

## Interpolation methods

When the requested quantile falls between two sorted values ``lo < hi`` with
interpolation fraction `frac`:

| Method | Result |
|--------|--------|
| `:linear` (default) | `lo + frac * (hi - lo)` |
| `:lower` | `lo` |
| `:higher` | `hi` |
| `:midpoint` | `(lo + hi) / 2` |
| `:nearest` | `lo` if `frac < 0.5` else `hi` |

```julia
predict_quantiles(fr, X; quantiles=[0.6], interpolation=:lower)
predict_quantiles(fr, X; quantiles=[0.6], interpolation=:higher)
```

At a fixed quantile, `:lower ≤ :linear ≤ :higher` always holds. With hundreds of trees
the pooled distribution is fine-grained and the five methods barely differ; the choice
matters for small forests, large `min_samples_leaf`, or discrete targets, where
`:lower` / `:higher` give a conservative bracket.

## Plotting position

The underlying weighted quantile uses a **Hazen-type plotting position**
(`cumw - w/2`), matching the reference QRF implementations (scikit-garden,
sklearn-quantile). With equal weights it reduces to a standard percentile, and differs
slightly from NumPy's — and `Statistics.quantile`'s — type-7 definition. That is a
difference of convention, not an error: it is what makes results comparable with the
Python quantile-forest implementations.

## The primitive

The routine is exported and usable on its own:

```julia
weighted_quantile([1.0, 2, 3, 4], [1.0, 1, 1, 1], 0.5)          # 2.5
weighted_quantile([10.0, 20.0], [1.0, 3.0], 0.5)                # 17.5 (20.0 has 3x weight)
weighted_quantile([1.0, 2, 3, 4], ones(4), 0.9; method=:higher) # 4.0
```

Weights must be non-negative. Empty input or a non-positive total weight returns `NaN`;
a single value is returned unchanged. See [Quantile options: weighting and
interpolation](@ref) for a worked comparison, and the [API reference](@ref) for the
full docstring.
