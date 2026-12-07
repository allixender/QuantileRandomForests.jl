function _validate_model(model::QuantileRandomForestRegressor)
    model.n_trees >= 1 || throw(ArgumentError(
        "n_trees must be ≥ 1, got $(model.n_trees)"))
    model.max_depth >= -1 || throw(ArgumentError(
        "max_depth must be ≥ -1, got $(model.max_depth)"))
    model.min_samples_leaf >= 1 || throw(ArgumentError(
        "min_samples_leaf must be ≥ 1, got $(model.min_samples_leaf)"))
    model.min_samples_split >= 2 || throw(ArgumentError(
        "min_samples_split must be ≥ 2, got $(model.min_samples_split)"))
    model.n_subfeatures >= -1 || throw(ArgumentError(
        "n_subfeatures must be ≥ -1, got $(model.n_subfeatures)"))
    (isfinite(model.sampling_fraction) && model.sampling_fraction > 0.0) ||
        throw(ArgumentError(
            "sampling_fraction must be finite and > 0, got $(model.sampling_fraction)"))
    _check_interpolation(model.interpolation)
    !isempty(model.quantiles) || throw(ArgumentError("quantiles must not be empty"))
    for q in model.quantiles
        _check_quantile(q)
    end
    (model.rng isa Int && model.rng < 0) && throw(ArgumentError(
        "integer rng seed must be ≥ 0, got $(model.rng)"))
    return nothing
end

"""
    _fit_qrf(model, X, y; feature_names=Symbol[]) -> QRFitResult

Pure fitting logic (no model mutation) — safe for both MLJ and standalone use.
Trees are grown in parallel with `Threads.@threads`; each tree gets an independent
RNG for thread safety.

`X` may be any `AbstractMatrix` of reals and `y` any real `AbstractVector` — including
the `SubArray`s produced by `MMI.selectrows` during resampling, so no copy of the
feature matrix is made per fold. Only `y` is materialised (it is stored in the result).

`feature_names` (the training table's column names, if any) is stored in the result so
prediction tables can be checked against it.
"""
function _fit_qrf(model::QuantileRandomForestRegressor,
                  X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                  feature_names::AbstractVector{Symbol} = Symbol[])
    _validate_model(model)
    n, p = size(X)
    n >= 1 || throw(ArgumentError("X must have at least 1 row"))
    p >= 1 || throw(ArgumentError("X must have at least 1 column (feature)"))
    length(y) == n || throw(DimensionMismatch(
        "X has $n rows but y has $(length(y)) elements"))
    (isempty(feature_names) || length(feature_names) == p) || throw(DimensionMismatch(
        "got $(length(feature_names)) feature names for $p feature columns"))
    # DecisionTree.jl does not handle NaN (comparisons are always false, so such samples
    # all fall to the right branch); reject non-finite features rather than fit garbage.
    bad = findfirst(x -> !isfinite(x), X)
    bad === nothing || throw(ArgumentError(
        "X must contain only finite values (no NaN or Inf), found $(X[bad]) at " *
        "row $(bad[1]), column $(bad[2]). Impute or drop non-finite values first."))
    # Materialise y once: DecisionTree needs floats, and the fit result stores it.
    # `convert` is a no-op when y is already a Vector{Float64}, so `copy` below keeps
    # the result owning its data without allocating twice for the SubArray case.
    yf = convert(Vector{Float64}, y)
    all(isfinite, yf) || throw(ArgumentError(
        "y must contain only finite values (no NaN or Inf)"))
    y_owned = yf === y ? copy(yf) : yf

    # `DecisionTree.build_tree` rejects negative `n_subfeatures`, so resolve `-1` here.
    n_subfeat = if model.n_subfeatures == -1
        max(1, round(Int, sqrt(p)))
    elseif model.n_subfeatures > p
        throw(ArgumentError(
            "n_subfeatures ($(model.n_subfeatures)) exceeds number of features ($p)"))
    else
        model.n_subfeatures
    end

    base = model.rng isa AbstractRNG ? model.rng : Random.MersenneTwister(model.rng)
    # One independent RNG per tree — never share an RNG across threads.
    rngs = [Random.MersenneTwister(rand(base, UInt64)) for _ in 1:model.n_trees]
    n_sub = max(1, round(Int, model.sampling_fraction * n))

    trees      = Vector{Any}(undef, model.n_trees)
    flat_trees = Vector{FlatTree}(undef, model.n_trees)
    leaf_idx   = Vector{Vector{Vector{Int}}}(undef, model.n_trees)
    leaf_means = Vector{Vector{Float64}}(undef, model.n_trees)

    Threads.@threads for t in 1:model.n_trees
        b = model.sampling_fraction >= 1.0 ?
            rand(rngs[t], 1:n, n) :                                  # bootstrap w/ replacement
            StatsBase.sample(rngs[t], 1:n, n_sub; replace=false)     # subsample w/o replacement

        tree, ft, lm, lmeans = build_tree_and_map(
            X, yf, b,
            model.max_depth, model.min_samples_leaf, model.min_samples_split,
            n_subfeat, rngs[t],
        )
        trees[t]      = tree
        flat_trees[t] = ft
        leaf_idx[t]   = lm
        leaf_means[t] = lmeans
    end

    typed_trees = [t for t in trees]
    # Importances need the trees; compute them now so they survive `keep_trees = false`.
    featim = _impurity_importances(typed_trees, p)
    model.keep_trees || (typed_trees = empty(typed_trees))
    return QRFitResult(typed_trees, flat_trees, leaf_idx, leaf_means, y_owned, p,
                       collect(Symbol, feature_names), featim,
                       copy(model.quantiles), model.interpolation, model.weighted)
end

"""
    fit!(model::QuantileRandomForestRegressor, X, y) -> QRFitResult

Standalone (non-MLJ) fit. `X` is a feature matrix with **one sample per row** — any
`AbstractMatrix` of reals, or a Tables.jl table (e.g. a `DataFrame`), which is
converted to `Matrix{Float64}`. `y` is the target vector.

Features and targets must be finite: `missing`, `NaN` and `Inf` raise an
`ArgumentError`. When `X` is a table its column names are stored in the result, and
tables passed to the prediction functions later must have the same columns in the same
order.

```julia
result = QuantileRandomForests.fit!(model, X, y)
qs     = predict_quantiles(result, Xtest; quantiles=[0.1, 0.5, 0.9])
```
"""
fit!(model::QuantileRandomForestRegressor, X::AbstractMatrix{<:Real},
     y::AbstractVector{<:Real}) = _fit_qrf(model, X, y)

fit!(model::QuantileRandomForestRegressor, X, y::AbstractVector{<:Real}) =
    _fit_qrf(model, _matrix64(X), y; feature_names = _feature_names(X))
