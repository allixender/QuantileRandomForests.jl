# NB: input_scitype / target_scitype are declared via `metadata_model` at the
# bottom of this file — do not also define them by hand (that triggers a
# method-overwrite error during precompilation).

# ---- data front end ----
#
# `reformat` converts the user's table to a Float64 matrix ONCE (at machine
# construction); `selectrows` then serves each resampling fold as a cheap `view`.
# Without these, `evaluate`/`TunedModel` would row-subset the table and rebuild a
# matrix on every fold. The trailing `features` element carries column names through
# to the fit result (and `report`, where `feature_importances` picks them up).
#
# Predict side: MLJBase passes only the *first* element of `reformat(model, Xnew)` to
# `predict`, so the column names travel inside a single `_NamedFeatures` wrapper. That
# lets `predict(mach, Xnew)` check them against the training table instead of silently
# using reordered columns.

"""Prediction-side front-end data: the feature matrix plus the table's column names."""
struct _NamedFeatures{M<:AbstractMatrix{<:Real}}
    X::M
    names::Vector{Symbol}
end

MMI.reformat(::QuantileRandomForestRegressor, X, y) =
    (_matrix64(X), float(y), _feature_names(X))

MMI.selectrows(::QuantileRandomForestRegressor, I, Xmatrix,
               y::AbstractVector{<:Real}, features::AbstractVector{Symbol}) =
    (view(Xmatrix, I, :), view(y, I), features)

MMI.reformat(::QuantileRandomForestRegressor, X) =
    (_NamedFeatures(_matrix64(X), _feature_names(X)),)

MMI.selectrows(::QuantileRandomForestRegressor, I, nf::_NamedFeatures) =
    (_NamedFeatures(view(nf.X, I, :), nf.names),)

# `predict(mach; rows=...)` with cached data selects rows of the *training* matrix.
MMI.selectrows(::QuantileRandomForestRegressor, I, Xmatrix::AbstractMatrix) =
    (view(Xmatrix, I, :),)

# Unwrap for prediction, checking names against the training table on the way.
_unwrap_features(fr::QRFitResult, X::AbstractMatrix) = X
function _unwrap_features(fr::QRFitResult, nf::_NamedFeatures)
    _check_feature_names(fr.feature_names, nf.names)
    return nf.X
end

# ---- fit ----
# Receives the reformatted `(Xmatrix, y, features)` — never the raw table.

function MMI.fit(model::QuantileRandomForestRegressor, verbosity::Int,
                 Xmatrix, y, features)
    fitresult = _fit_qrf(model, Xmatrix, y; feature_names = features)
    report = (
        features   = features,
        n_trees    = model.n_trees,
        n_samples  = length(y),
        n_features = size(Xmatrix, 2),
    )
    cache = nothing
    return fitresult, cache, report
end

# ---- predict ----
# Returns the MEDIAN by default (drop-in for RandomForestRegressor). If the model
# was configured with a single quantile, return that quantile instead.
# `Xdata` is the front-end output: a `_NamedFeatures` (names checked) or a plain matrix.

function MMI.predict(::QuantileRandomForestRegressor, fitresult::QRFitResult, Xdata)
    Xmatrix = _unwrap_features(fitresult, Xdata)
    if length(fitresult.quantiles) == 1
        return vec(predict_quantiles(fitresult, Xmatrix; quantiles=fitresult.quantiles))
    else
        return MMI.predict_median(fitresult, Xmatrix)
    end
end

MMI.predict_median(::QuantileRandomForestRegressor, fitresult::QRFitResult, Xdata) =
    MMI.predict_median(fitresult, _unwrap_features(fitresult, Xdata))

MMI.predict_mean(::QuantileRandomForestRegressor, fitresult::QRFitResult, Xdata) =
    MMI.predict_mean(fitresult, _unwrap_features(fitresult, Xdata))

# ---- feature importances ----

"""
    _impurity_importances(trees, n_features) -> Vector{Float64}

Forest-level impurity importances, replicating `DecisionTree._build_forest`: normalize
each tree's `featim` to sum 1, add them up, divide by the tree count. We hold a plain
`Vector` of `Root`s rather than a `DecisionTree.Ensemble`, so the aggregation is done
here rather than read off `Ensemble.featim`.

Differs from DecisionTree in one degenerate case: a tree with no splits has
`sum(featim) == 0`, and normalizing it yields `NaN`s that would poison the whole
vector. Such trees are skipped. The divisor stays the full tree count, matching
DecisionTree's convention.
"""
function _impurity_importances(trees, n_features::Int)
    fi = zeros(Float64, n_features)
    isempty(trees) && return fi
    for tree in trees
        ti = DecisionTree.impurity_importance(tree; normalize=true)
        (isempty(ti) || !all(isfinite, ti)) && continue
        fi .+= ti
    end
    return fi ./ length(trees)
end

MMI.reports_feature_importances(::Type{<:QuantileRandomForestRegressor}) = true

function MMI.feature_importances(::QuantileRandomForestRegressor,
                                 fitresult::QRFitResult, report)
    features = isempty(report.features) ?
        [Symbol("x", j) for j in 1:fitresult.n_features] : report.features
    fi = _impurity_importances(fitresult.trees, length(features))
    pairs = Pair.(features, fi)
    sort!(pairs, by = p -> -last(p))     # descending, as MLJDecisionTreeInterface does
    return pairs
end

# ---- fitted_params ----

function MMI.fitted_params(::QuantileRandomForestRegressor, fitresult::QRFitResult)
    return (
        trees     = fitresult.trees,
        n_trees   = length(fitresult.trees),
        n_train   = length(fitresult.y_train),
        quantiles = fitresult.quantiles,
    )
end

# ---- clean! (hyperparameter validation) ----

function MMI.clean!(model::QuantileRandomForestRegressor)
    msg = ""
    if model.n_trees < 1
        model.n_trees = 100
        msg *= "n_trees must be ≥ 1; reset to 100. "
    end
    if model.max_depth < -1
        model.max_depth = -1
        msg *= "max_depth must be ≥ -1; reset to -1. "
    end
    if model.min_samples_leaf < 1
        model.min_samples_leaf = 5
        msg *= "min_samples_leaf must be ≥ 1; reset to 5. "
    end
    if model.min_samples_split < 2
        model.min_samples_split = 2
        msg *= "min_samples_split must be ≥ 2; reset to 2. "
    end
    if model.n_subfeatures < -1
        model.n_subfeatures = 0
        msg *= "n_subfeatures must be ≥ -1; reset to 0. "
    end
    if !isfinite(model.sampling_fraction) || model.sampling_fraction <= 0.0
        model.sampling_fraction = 0.7
        msg *= "sampling_fraction must be finite and > 0; reset to 0.7. "
    end
    if !(model.interpolation in INTERPOLATION_METHODS)
        model.interpolation = :linear
        msg *= "interpolation must be one of $(INTERPOLATION_METHODS); reset to :linear. "
    end
    if isempty(model.quantiles) || any(q -> !isfinite(q) || q < 0.0 || q > 1.0, model.quantiles)
        model.quantiles = [0.1, 0.5, 0.9]
        msg *= "All quantiles must be non-empty, finite, and in [0, 1]; reset to [0.1, 0.5, 0.9]. "
    end
    if model.rng isa Int && model.rng < 0
        model.rng = Random.default_rng()
        msg *= "Integer rng seed must be ≥ 0; reset to Random.default_rng(). "
    end
    return msg
end

# ---- registry metadata ----

MMI.metadata_pkg(
    QuantileRandomForestRegressor;
    package_name    = "QuantileRandomForests",
    package_uuid    = "2e69eaf7-1715-4384-a12f-1ea01acc1719",
    package_url     = "https://github.com/allixender/QuantileRandomForests.jl",
    is_pure_julia   = true,
    package_license = "MIT",
    is_wrapper      = false,
)

MMI.metadata_model(
    QuantileRandomForestRegressor;
    # Count is accepted as well as Continuous: `_matrix64` converts integer columns
    # (exactly what a one-hot encoder produces) to Float64. OrderedFactor is NOT
    # claimed — that would need MMI.int conversion, which we do not do.
    input_scitype    = MMI.Table(MMI.Continuous, MMI.Count),
    target_scitype   = AbstractVector{MMI.Continuous},
    supports_weights = false,
    load_path        = "QuantileRandomForests.QuantileRandomForestRegressor",
    human_name       = "Quantile Random Forest Regressor",
)
