# # Shapley values with ShapML
#
# [ShapML.jl](https://github.com/nredell/ShapML.jl) computes stochastic, feature-level
# Shapley values for *any* model: all it needs is a function that maps a `DataFrame` of
# features to a one-column `DataFrame` of predictions. Because a fitted MLJ machine
# accepts a `DataFrame` directly, wiring a `QuantileRandomForestRegressor` into ShapML
# takes a two-line wrapper.
#
# A quantile forest adds something a mean regressor cannot: you can explain **any
# conditional quantile**, or the **width of a prediction interval**, not just the point
# prediction. This page explains both — *what drives the prediction* and *what drives
# the uncertainty* — on data where the answer is known.

using MLJ, QuantileRandomForests
using ShapML, DataFrames
using Random, Statistics

# ## Data with a known structure
#
# Four features, each with a distinct role:
#
# * `x1` — strong linear effect on the location of `y`,
# * `x2` — non-linear (sinusoidal) effect on the location,
# * `x3` — **no effect on the location**, but it scales the noise: large `x3` means a
#   wide conditional distribution,
# * `x4` — pure noise, no effect at all.

rng = MersenneTwister(7)
n = 1500
df = DataFrame(x1 = randn(rng, n), x2 = randn(rng, n),
               x3 = rand(rng, n), x4 = randn(rng, n))
y = 2.0 .* df.x1 .+ 1.5 .* sin.(2 .* df.x2) .+ (0.2 .+ 2.0 .* df.x3) .* randn(rng, n)

model = QuantileRandomForestRegressor(n_trees = 150, min_samples_leaf = 10, rng = 42)
mach = machine(model, df, y)
fit!(mach, verbosity = 0)

# ## Prediction wrappers
#
# ShapML calls `predict_function(model, data)` with a `DataFrame` that has the same
# columns as `explain`, and expects a one-column `DataFrame` back. Three wrappers: the
# median (what `predict` returns), the 90th percentile, and the width of the central
# 80 % prediction interval.

predict_median_df(m, data) = DataFrame(y_pred = predict(m, data))

predict_q90_df(m, data) =
    DataFrame(y_pred = vec(predict_quantiles(m, data; quantiles = [0.9])))

function predict_width_df(m, data)
    qs = predict_quantiles(m, data; quantiles = [0.1, 0.9])
    return DataFrame(y_pred = qs[:, 2] .- qs[:, 1])
end

# Column order matters: the machine stores the training column names and every
# prediction path checks them, so if ShapML ever handed back reordered columns you would
# get an `ArgumentError` rather than silently wrong Shapley values.

# ## Explaining the median
#
# `explain` holds the instances to explain; `reference` is the background sample the
# Shapley values are measured against (its mean prediction becomes the `intercept`).
# `sample_size` is the number of Monte Carlo permutations per feature and instance —
# larger is more precise and proportionally slower.

explain   = df[1:60, :]
reference = df[61:260, :]

shap_median = ShapML.shap(explain = explain, reference = reference, model = mach,
                          predict_function = predict_median_df,
                          sample_size = 40, seed = 1)
first(shap_median, 5)

# The result is in long format: one row per instance × feature, with the mean Shapley
# value (`shap_effect`), its Monte Carlo standard deviation, and the intercept.
# Global importance is the mean absolute Shapley value per feature:

global_importance(shap) = sort(
    combine(groupby(shap, :feature_name), :shap_effect => (x -> mean(abs, x)) => :mean_abs_shap),
    :mean_abs_shap, rev = true)

global_importance(shap_median)

# As designed, `x1` and `x2` drive the median, while `x3` and `x4` barely move it. Compare
# with the forest's impurity-based importances, which agree on the ranking of the
# location features:

feature_importances(mach)

# ## Explaining the uncertainty
#
# Now explain the **interval width** `q90 − q10` instead of the median. This is where a
# quantile forest earns its keep: the width is a property of the whole conditional
# distribution, and a mean or median model has nothing to say about it.

shap_width = ShapML.shap(explain = explain, reference = reference, model = mach,
                         predict_function = predict_width_df,
                         sample_size = 40, seed = 1)
global_importance(shap_width)

# The ranking flips: `x3`, irrelevant for the median, becomes the most important feature
# for the interval width, as the data were generated. `x1` and `x2` still contribute,
# for a forest-specific reason: where the location changes quickly, a leaf mixes
# training targets with different centres, which widens the estimated interval. `x4`
# stays at the noise floor.
#
# Per instance, the sign tells the direction — large `x3` widens the interval, small
# `x3` narrows it, so feature value and Shapley value are strongly correlated:

w3 = filter(:feature_name => ==("x3"), shap_width)
cor(w3.feature_value, w3.shap_effect)

# ## Explaining an upper quantile
#
# An upper quantile mixes both: it moves with the location (`x1`, `x2`) *and* with the
# spread (`x3`), because a wider distribution pushes the 90th percentile up.

shap_q90 = ShapML.shap(explain = explain, reference = reference, model = mach,
                       predict_function = predict_q90_df,
                       sample_size = 40, seed = 1)
global_importance(shap_q90)

# ## A single instance
#
# For one instance, the intercept plus the Shapley values approximately reconstruct that
# instance's prediction (approximately, because the values are Monte Carlo estimates;
# `reconcile_instance = true` in ShapML forces the sum to match exactly).

i = 1
one = filter(:index => ==(i), shap_median)
(prediction = predict(mach, explain[i:i, :])[1],
 intercept_plus_shap = one.intercept[1] + sum(one.shap_effect))

# ## Practical notes
#
# * **Cost.** ShapML evaluates the model on roughly
#   `sample_size × n_features × n_explain × 2` synthetic rows. Quantile prediction sorts
#   leaf values for every row, so explaining the conditional **mean** with
#   `predict_mean` is several times faster when the mean is what you need:
#   `predict_function = (m, d) -> DataFrame(y_pred = predict_mean(m, d))`.
# * **One forest, many targets.** All three explanations above reuse the same fitted
#   machine; only the prediction wrapper changes.
# * **Not additive across quantiles.** Shapley values of `q90` minus those of `q10` equal
#   those of the width only up to Monte Carlo noise, because each run samples its own
#   permutations; compute the width directly, as above.
# * **Correlated features.** ShapML perturbs features by sampling from `reference`
#   independently of the other features, which can create unrealistic feature
#   combinations when features are strongly correlated. Interpret with care in that case.
# * **Non-finite rows.** Synthetic rows are drawn from `explain` and `reference`, so keep
#   both free of `NaN`/`Inf`: rows with non-finite features predict `NaN`, which would
#   propagate into the Shapley values.
