# # MLJ workflows
#
# `QuantileRandomForestRegressor` is an `MLJModelInterface.Deterministic` model with
# a full data front end, so everything MLJ can do with a regressor works here:
# resampling, tuning, pipelines, feature importances. This page walks through the
# ones you are most likely to reach for.

using MLJ, QuantileRandomForests
using Random, Statistics
import StatisticalMeasures: rmse, mae

rng = MersenneTwister(2024)
Xm = randn(rng, 1000, 5)
y = 2 .* Xm[:, 1] .- 1.5 .* Xm[:, 2] .+ 0.5 .* Xm[:, 3] .^ 2 .+ 0.4 .* randn(rng, 1000)
X = MLJ.table(Xm; names = [:a, :b, :c, :d, :e])

model = QuantileRandomForestRegressor(n_trees = 150, min_samples_leaf = 5, rng = 42)

# ## Cross-validated evaluation
#
# `predict` returns the median, so any deterministic regression measure applies.
# Because the median is the L1-optimal point predictor (and the mean is the
# L2-optimal one), this model tends to look better on `mae` than on `rmse` —
# markedly so on skewed targets. Judge it on `mae` or on pinball loss.

e = evaluate(model, X, y; resampling = CV(nfolds = 5, rng = 1),
             measures = [rmse, mae], verbosity = 0)
e.measurement

# ## Hyperparameter tuning
#
# Nothing special is required — the model exposes ordinary hyperparameters and
# composes with `TunedModel`.

r_leaf = range(model, :min_samples_leaf, lower = 2, upper = 30)
r_frac = range(model, :sampling_fraction, lower = 0.5, upper = 1.0)

tuned = TunedModel(
    model      = model,
    range      = [r_leaf, r_frac],
    resampling = CV(nfolds = 3, rng = 1),
    measure    = mae,
    tuning     = Grid(resolution = 4),
)

tmach = machine(tuned, X, y)
fit!(tmach, verbosity = 0)

rep = report(tmach)
(rep.best_model.min_samples_leaf, round(rep.best_model.sampling_fraction, digits = 2))

# The tuned machine predicts like any other, but note that a *composite* machine
# (tuned model, pipeline) does not expose the inner `QRFitResult` — so
# `predict_quantiles(tmach, X)` raises an error that says exactly that. To get
# quantiles from a tuned configuration, refit the best model on its own:

best = rep.best_model
bmach = machine(best, X, y)
fit!(bmach, verbosity = 0)
predict_quantiles(bmach, X; quantiles = [0.1, 0.5, 0.9])[1:5, :]

# ## Feature importances
#
# Impurity-based, descending, summing to 1. Column names come from the table via the
# data front end.

mach = machine(model, X, y)
fit!(mach, verbosity = 0)
feature_importances(mach)

# ## Train/test split with `partition`

train, test = partition(eachindex(y), 0.7, shuffle = true, rng = 11)

mach2 = machine(model, X, y)
fit!(mach2, rows = train, verbosity = 0)

Xtest = selectrows(X, test)
ŷ = predict(mach2, Xtest)
qs = predict_quantiles(mach2, Xtest; quantiles = [0.05, 0.95])

(mae = round(mae(ŷ, y[test]), digits = 3),
 coverage = round(mean((y[test] .>= qs[:, 1]) .& (y[test] .<= qs[:, 2])), digits = 3))

# ## Pipelines
#
# The model accepts `Continuous` and `Count` columns. Anything else — categoricals in
# particular — has to be encoded first, which is what pipelines are for:
#
# ```julia
# OneHotEncoder = @load OneHotEncoder pkg=MLJTransforms
# pipe = OneHotEncoder(drop_last = false) |>
#        QuantileRandomForestRegressor(n_trees = 200, rng = 1)
# mach = machine(pipe, Xtable, y)
# fit!(mach)
# ```
#
# A `Standardizer` in front of the forest is harmless but pointless: trees are
# invariant to monotone rescaling of individual features.

# ## Serialization
#
# MLJ's `MLJ.save` / `machine(file)` round-trip works, because the fit result is a
# plain Julia struct of trees and index vectors.

path = joinpath(mktempdir(), "qrf.jls")
MLJ.save(path, mach)
mach_loaded = machine(path)
maximum(abs.(predict(mach_loaded, X) .- predict(mach, X)))

# ## Which quantile does `predict` return?
#
# By default the median. If the model was configured with exactly *one* quantile,
# `predict` returns that one instead — handy when you want a machine that predicts,
# say, the 90th percentile inside a pipeline or a tuning loop that only understands
# point predictions.

m90 = QuantileRandomForestRegressor(n_trees = 150, quantiles = [0.9], rng = 42)
m90ach = machine(m90, X, y)
fit!(m90ach, verbosity = 0)

ŷ90 = predict(m90ach, X)
mean(y .<= ŷ90)      # ≈ 0.9 in-sample
