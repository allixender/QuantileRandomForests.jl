"""
    _fit_qrf(model, X, y) -> QRFitResult

Pure fitting logic (no model mutation) — safe for both MLJ and standalone use.
Trees are grown in parallel with `Threads.@threads`; each tree gets an independent
RNG for thread safety.

`X` may be any `AbstractMatrix` of reals and `y` any real `AbstractVector` — including
the `SubArray`s produced by `MMI.selectrows` during resampling, so no copy of the
feature matrix is made per fold. Only `y` is materialised (it is stored in the result).
"""
function _fit_qrf(model::QuantileRandomForestRegressor,
                  X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n = size(X, 1)
    length(y) == n || throw(DimensionMismatch(
        "X has $n rows but y has $(length(y)) elements"))
    # Materialise y once: DecisionTree needs floats, and the fit result stores it.
    # `convert` is a no-op when y is already a Vector{Float64}, so `copy` below keeps
    # the result owning its data without allocating twice for the SubArray case.
    yf = convert(Vector{Float64}, y)
    y_owned = yf === y ? copy(yf) : yf
    base = model.rng isa AbstractRNG ? model.rng : Random.MersenneTwister(model.rng)
    # One independent RNG per tree — never share an RNG across threads.
    rngs = [Random.MersenneTwister(rand(base, UInt64)) for _ in 1:model.n_trees]
    n_sub = max(1, round(Int, model.sampling_fraction * n))

    trees    = Vector{Any}(undef, model.n_trees)
    id_maps  = Vector{Dict{UInt64,Int}}(undef, model.n_trees)
    leaf_idx = Vector{Vector{Vector{Int}}}(undef, model.n_trees)

    Threads.@threads for t in 1:model.n_trees
        b = model.sampling_fraction >= 1.0 ?
            rand(rngs[t], 1:n, n) :                                  # bootstrap w/ replacement
            StatsBase.sample(rngs[t], 1:n, n_sub; replace=false)     # subsample w/o replacement

        tree, idm, lm = build_tree_and_map(
            X, yf, b,
            model.max_depth, model.min_samples_leaf, model.min_samples_split,
            model.n_subfeatures, rngs[t],
        )
        trees[t]    = tree
        id_maps[t]  = idm
        leaf_idx[t] = lm
    end

    return QRFitResult(trees, id_maps, leaf_idx, y_owned,
                       copy(model.quantiles), model.interpolation, model.weighted)
end

"""
    fit!(model::QuantileRandomForestRegressor, X, y) -> QRFitResult

Standalone (non-MLJ) fit. `X` is a feature matrix with **one sample per row** — any
`AbstractMatrix` of reals, or a Tables.jl table (e.g. a `DataFrame`), which is
converted to `Matrix{Float64}`. `y` is the target vector.

```julia
result = QuantileRandomForests.fit!(model, X, y)
qs     = predict_quantiles(result, Xtest; quantiles=[0.1, 0.5, 0.9])
```
"""
fit!(model::QuantileRandomForestRegressor, X::AbstractMatrix{<:Real},
     y::AbstractVector{<:Real}) = _fit_qrf(model, X, y)

fit!(model::QuantileRandomForestRegressor, X, y::AbstractVector{<:Real}) =
    _fit_qrf(model, _matrix64(X), y)
