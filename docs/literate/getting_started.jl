# # Getting started
#
# This example fits a quantile regression forest twice on the same data — once
# through the standalone API (no MLJ needed) and once through MLJ — and shows that
# both give you the same thing: a forest you can query for *any* quantile.

using QuantileRandomForests
using Random, Statistics

# ## A toy regression problem
#
# One sample per **row** of `X`. The target is a nonlinear function of the first
# feature plus noise; the remaining features are irrelevant, which is a useful
# sanity check for feature importances later on.

rng = MersenneTwister(42)
Xtrain = randn(rng, 800, 4)
ytrain = sin.(2 .* Xtrain[:, 1]) .+ 0.5 .* Xtrain[:, 2] .+ 0.3 .* randn(rng, 800)

Xtest = randn(rng, 200, 4)
ytest = sin.(2 .* Xtest[:, 1]) .+ 0.5 .* Xtest[:, 2] .+ 0.3 .* randn(rng, 200)

size(Xtrain), size(ytrain)

# ## Standalone fit
#
# `QuantileRandomForests.fit!` is *not* exported (the name would clash with MLJ's
# `fit!`), so it is always called qualified. It returns a `QRFitResult`.

model = QuantileRandomForestRegressor(
    n_trees          = 200,
    min_samples_leaf = 10,
    rng              = 42,
)

fr = QuantileRandomForests.fit!(model, Xtrain, ytrain)

# ## Predicting
#
# `predict_median` gives a point prediction, `predict_quantiles` gives a
# `(n_samples, n_quantiles)` matrix.

ŷ = predict_median(fr, Xtest)
round(cor(ŷ, ytest), digits = 3)

# The same fitted forest answers any quantile query — no refit:

qs = predict_quantiles(fr, Xtest; quantiles = [0.1, 0.5, 0.9])
qs[1:5, :]

# Quantiles are monotone by construction, so the columns never cross:

all(qs[:, 1] .<= qs[:, 2] .<= qs[:, 3])

# ## The same thing through MLJ
#
# The model is an `MLJModelInterface.Deterministic`, so it slots into the usual
# `machine` / `fit!` / `predict` workflow. MLJ wants a *table*, so we wrap the
# matrix with `MLJ.table`.

using MLJ

Xtrain_t = MLJ.table(Xtrain)
Xtest_t  = MLJ.table(Xtest)

mach = machine(model, Xtrain_t, ytrain)
fit!(mach, verbosity = 0)

ŷ_mlj = predict(mach, Xtest_t)
round(cor(ŷ_mlj, ytest), digits = 3)

# `predict` returns the **median**, which makes the model a drop-in replacement for
# an ordinary `RandomForestRegressor`. It agrees with the standalone path:

maximum(abs.(ŷ_mlj .- ŷ))

# For quantiles, pass the machine straight to `predict_quantiles` (this works
# because MLJ loads MLJBase, which activates the package extension):

qs_mlj = predict_quantiles(mach, Xtest_t; quantiles = [0.1, 0.5, 0.9])
qs_mlj[1:5, :]

# ## Feature importances
#
# Impurity-based, sorted descending, summing to 1. Features 1 and 2 carry the
# signal; 3 and 4 are noise.

feature_importances(mach)

# ## What is stored
#
# `fitted_params` exposes the forest; `report` carries the column names and the
# fit dimensions.

fp = fitted_params(mach)
(fp.n_trees, fp.n_train, fp.quantiles)

#-

report(mach).features
