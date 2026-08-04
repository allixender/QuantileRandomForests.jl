# # Quantile options: weighting and interpolation
#
# Two settings control *how* a quantile is read off the leaf values: `weighted`
# (which empirical distribution is used) and `interpolation` (how to interpolate
# between two neighbouring values). Both can be changed per prediction call, without
# refitting.

using QuantileRandomForests
using Random, Statistics

rng = MersenneTwister(5)
X = randn(rng, 1000, 3)
y = X[:, 1] .^ 2 .+ 0.4 .* randn(rng, 1000)

model = QuantileRandomForestRegressor(n_trees = 200, min_samples_leaf = 8, rng = 5)
fr = QuantileRandomForests.fit!(model, X, y)

Xnew = randn(MersenneTwister(6), 200, 3);

# ## Weighted (default) vs. pooling
#
# For a query `x`, let tree `t` route it to a leaf holding `mₜ` in-bag training
# samples, over `T` trees:
#
# * **`weighted = true`** (Meinshausen-exact, the default) — each in-bag leaf
#   occurrence of training sample `i` gets weight `1 / (T · mₜ)`. Every tree
#   contributes total weight `1/T`, split evenly among its leaf members.
# * **`weighted = false`** (pooling) — all leaf values across trees are pooled and
#   given equal weight. That implicitly weights sample `i` by how many leaves it
#   appears in, *without* dividing by leaf size, so it equals the exact result only
#   when the contributing leaves happen to be the same size. It is somewhat faster.

qw = predict_quantiles(fr, Xnew; weighted = true)
qp = predict_quantiles(fr, Xnew; weighted = false)

round.(maximum(abs.(qw .- qp), dims = 1), digits = 4)

# The two agree closely here but not exactly, and the discrepancy grows with the
# spread of leaf sizes. Prefer the default unless profiling says the pooling path is
# worth the approximation.

# ## Interpolation methods
#
# When the requested quantile falls between two sorted leaf values `lo < hi` with
# interpolation fraction `frac`:
#
# | Method | Result |
# |--------|--------|
# | `:linear` (default) | `lo + frac * (hi - lo)` |
# | `:lower` | `lo` |
# | `:higher` | `hi` |
# | `:midpoint` | `(lo + hi) / 2` |
# | `:nearest` | `lo` if `frac < 0.5` else `hi` |

for m in (:lower, :linear, :midpoint, :higher, :nearest)
    q = predict_quantiles(fr, Xnew; quantiles = [0.6], interpolation = m)
    println(rpad(m, 10), " mean = ", round(mean(q), digits = 5))
end

# At a fixed quantile the ordering `:lower ≤ :linear ≤ :higher` always holds:

ql = predict_quantiles(fr, Xnew; quantiles = [0.6], interpolation = :lower)
qn = predict_quantiles(fr, Xnew; quantiles = [0.6], interpolation = :linear)
qh = predict_quantiles(fr, Xnew; quantiles = [0.6], interpolation = :higher)
all(ql .<= qn .<= qh)

# With hundreds of trees each contributing several leaf values, the pooled
# distribution is fine-grained and the methods differ only marginally. The choice
# matters for small forests, large `min_samples_leaf`, or discrete targets, where
# `:lower` / `:higher` give you a conservative bracket.

# ## The `weighted_quantile` primitive
#
# The weighted-quantile routine the forest uses internally is exported and usable on
# its own:

weighted_quantile([1.0, 2, 3, 4], [1.0, 1, 1, 1], 0.5)

# Unequal weights shift the result toward the heavier values — here `20.0` carries
# three times the weight of `10.0`:

weighted_quantile([10.0, 20.0], [1.0, 3.0], 0.5)

#-

weighted_quantile([1.0, 2, 3, 4], ones(4), 0.9; method = :higher)

# It uses a Hazen-type plotting position (`cumw - w/2`), matching the reference QRF
# implementations (scikit-garden, sklearn-quantile). With equal weights it reduces to
# a standard percentile, which differs slightly from NumPy's / `Statistics.quantile`'s
# type-7 definition — a difference of one plotting-position convention, not a bug:

v = collect(1.0:10.0)
[(q,
  round(weighted_quantile(v, ones(10), q), digits = 3),
  round(quantile(v, q), digits = 3)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]

# Edge cases: empty input or non-positive total weight give `NaN`; a single value is
# returned as-is.

(weighted_quantile(Float64[], Float64[], 0.5),
 weighted_quantile([3.0], [1.0], 0.9),
 weighted_quantile([1.0, 2.0], [0.0, 0.0], 0.5))
