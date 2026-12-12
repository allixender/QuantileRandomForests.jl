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
are roughly uniform in size. Both paths respect the same Hazen plotting position and
five interpolation methods, with the pooling path skipping weight storage and cumulative
weight normalization.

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

At a fixed quantile, `:lower ≤ :linear ≤ :higher` always holds; if `q` falls **exactly**
on a plotting position `p[k]`, all five methods return `v[k]` directly. With hundreds
of trees the pooled distribution is fine-grained and the five methods barely differ; the
choice matters for small forests, large `min_samples_leaf`, or discrete targets, where
`:lower` / `:higher` give a conservative bracket.

## Plotting position

The underlying weighted quantile uses a **Hazen-type plotting position**
(`cumw - w/2`), matching the reference QRF implementations (scikit-garden,
sklearn-quantile). With equal weights it reduces to a standard percentile, and differs
slightly from NumPy's — and `Statistics.quantile`'s — type-7 definition. That is a
difference of convention, not an error.

Prediction evaluates this definition without sorting per sample (since 0.2.2). It keeps, per
distinct training target, the total weight and the smallest and largest single weight. Those
fix the plotting positions of the first and last pair in that target's run of equal values,
and nothing in between matters. Pooled quantiles (`weighted = false`) are bit-identical to the
sort-based definition. Weighted quantiles agree up to floating-point summation order: within
~1e-10 for `:linear`. Methods that jump exactly on a plotting position (`:lower`, `:higher`,
`:nearest`, `:midpoint`) can pick the neighbouring value when `q` lands within rounding of
one. `weighted_quantile` itself still sorts its inputs.

## The primitive

The routine is exported and usable on its own:

```julia
weighted_quantile([1.0, 2, 3, 4], [1.0, 1, 1, 1], 0.5)              # 2.5
weighted_quantile([10.0, 20.0], [1.0, 3.0], 0.5)                    # 17.5 (20.0 has 3x weight)
weighted_quantile([1.0, 2, 3, 4], ones(4), 0.9; method=:higher)     # 4.0
weighted_quantile([1.0, 2, 3, 4], ones(4), [0.1, 0.5, 0.9])         # sorts once
```

Weights must be finite and non-negative, and quantiles must be finite in `[0, 1]`.
Zero-weight entries are ignored. Empty input, all-zero weights, or any positive-weight
`NaN` value returns `NaN`; a single positive-weight value is returned unchanged. See
[Quantile options: weighting and interpolation](@ref) for a worked comparison, and the
[API reference](@ref) for the full docstring.
