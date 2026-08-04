# # Prediction intervals
#
# The point of a quantile regression forest is the interval, not the point. This
# example checks that the intervals are calibrated (empirical coverage matches the
# nominal level) and shows how they adapt to input-dependent noise.

using QuantileRandomForests
using Random, Statistics

# ## Calibration on a homoscedastic problem

rng = MersenneTwister(123)
Xtr = randn(rng, 1500, 2)
ytr = sin.(Xtr[:, 1]) .+ 0.3 .* randn(rng, 1500)
Xte = randn(rng, 1000, 2)
yte = sin.(Xte[:, 1]) .+ 0.3 .* randn(rng, 1000)

model = QuantileRandomForestRegressor(n_trees = 300, min_samples_leaf = 10, rng = 123)
fr = QuantileRandomForests.fit!(model, Xtr, ytr)

qs = predict_quantiles(fr, Xte; quantiles = [0.05, 0.5, 0.95])
lower, med, upper = qs[:, 1], qs[:, 2], qs[:, 3]

coverage = mean((yte .>= lower) .& (yte .<= upper))
round(coverage, digits = 3)

# A nominal 90% interval should cover ≈ 0.90 of held-out points. The average width
# tells you how much that coverage costs:

round(mean(upper .- lower), digits = 3)

# Coverage and width are the two numbers to report together — an interval can always
# be made to cover more by getting wider, so neither is meaningful alone.

# ## Several interval levels at once
#
# Every level comes out of the *same* fitted forest, so nested intervals are free:

levels = [(0.25, 0.75), (0.1, 0.9), (0.05, 0.95), (0.025, 0.975)]
qgrid = predict_quantiles(fr, Xte; quantiles = collect(Iterators.flatten(levels)))

for (k, (lo, hi)) in enumerate(levels)
    l, u = qgrid[:, 2k-1], qgrid[:, 2k]
    nominal = hi - lo
    emp = mean((yte .>= l) .& (yte .<= u))
    println("nominal ", rpad(round(nominal, digits = 3), 6),
            " empirical ", rpad(round(emp, digits = 3), 6),
            " mean width ", round(mean(u .- l), digits = 3))
end

# ## Heteroscedastic noise
#
# The forest does not assume constant variance: the width of the interval is
# estimated locally from the leaf values, so it grows where the data is noisy.

rng2 = MersenneTwister(7)
Xh = reshape(range(-3, 3, length = 2000) |> collect, :, 1)
σ(x) = 0.1 + 0.6 * abs(x)
yh = sin.(Xh[:, 1]) .+ σ.(Xh[:, 1]) .* randn(rng2, 2000)

frh = QuantileRandomForests.fit!(
    QuantileRandomForestRegressor(n_trees = 300, min_samples_leaf = 20, rng = 7),
    Xh, yh,
)

Xq = reshape([-2.5, -1.0, 0.0, 1.0, 2.5], :, 1)
qh = predict_quantiles(frh, Xq; quantiles = [0.05, 0.5, 0.95])

for (i, x) in enumerate(Xq)
    println("x = ", rpad(x, 5),
            " interval width ", rpad(round(qh[i, 3] - qh[i, 1], digits = 2), 6),
            " (2 * 1.645 * σ(x) = ", round(2 * 1.645 * σ(x), digits = 2), ")")
end

# The estimated widths track `2 · 1.645 · σ(x)`, the width of the true 90% Gaussian
# interval, without ever being told that the noise is Gaussian or that its scale
# depends on `x`.

# ## What controls interval quality
#
# * `min_samples_leaf` — the dominant knob. Each leaf must hold enough targets to
#   estimate a tail quantile; too small and the extreme quantiles are noisy, too
#   large and they are smoothed toward the marginal distribution. Meinshausen
#   suggests 5–20; tune it if coverage is off.
# * `n_trees` — more trees means more leaf values pooled per query, which mostly
#   reduces the *variance* of the quantile estimate. Diminishing after a few hundred.
# * `sampling_fraction` — smaller subsamples decorrelate trees but leave fewer
#   values per leaf.
#
# A quick sweep over `min_samples_leaf`, holding everything else fixed:

for msl in (2, 5, 10, 25, 50)
    f = QuantileRandomForests.fit!(
        QuantileRandomForestRegressor(n_trees = 200, min_samples_leaf = msl, rng = 99),
        Xtr, ytr,
    )
    q = predict_quantiles(f, Xte; quantiles = [0.05, 0.95])
    cov = mean((yte .>= q[:, 1]) .& (yte .<= q[:, 2]))
    println("min_samples_leaf = ", rpad(msl, 3),
            " coverage ", rpad(round(cov, digits = 3), 6),
            " mean width ", round(mean(q[:, 2] .- q[:, 1]), digits = 3))
end

# ## Pinball loss
#
# Coverage only checks the interval as a whole. The pinball (quantile) loss scores
# each quantile separately and is the proper scoring rule to tune against:

pinball(y, q̂, q) = mean(@. max(q * (y - q̂), (q - 1) * (y - q̂)))

for (j, q) in enumerate([0.05, 0.5, 0.95])
    println("q = ", rpad(q, 5), " pinball = ",
            round(pinball(yte, qs[:, j], q), digits = 4))
end
