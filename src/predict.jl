function _validate_predict_args(fr::QRFitResult, X::AbstractMatrix{<:Real})
    ns, p = size(X)
    p == fr.n_features || throw(DimensionMismatch(
        "X has $p features, but the fitted forest expects $(fr.n_features)"))
    return ns
end

function _validate_quantile_args(quantiles, interpolation::Symbol)
    _check_interpolation(interpolation)
    qs = collect(Float64, quantiles)
    for q in qs
        _check_quantile(q)
    end
    return qs
end

@inline function _nan_row!(out::Matrix{Float64}, s::Int)
    @inbounds for j in axes(out, 2)
        out[s, j] = NaN
    end
    return nothing
end

# Table (or non-Real matrix) input: check column names against the training table, then
# convert to `Matrix{Float64}`.
function _prepare_X(fr::QRFitResult, X)
    _check_feature_names(fr.feature_names, _feature_names(X))
    return _matrix64(X)
end

function _predict_chunk!(
    out::Matrix{Float64},
    mean_out::Union{Nothing,Vector{Float64}},
    lo::Int,
    hi::Int,
    fr::QRFitResult,
    X::AbstractMatrix{<:Real},
    qs::Vector{Float64},
    interpolation::Symbol,
    weighted::Bool,
)
    T = length(fr.flat_trees)
    p = fr.n_features
    x_buf = Vector{Float64}(undef, p)
    flat_trees = fr.flat_trees
    leaf_indices = fr.leaf_indices
    leaf_means = fr.leaf_means
    y_train = fr.y_train

    n_train = length(y_train)

    # Per-task dense accumulators indexed by training sample, reset after every query via
    # the `touched` list (O(touched), not O(n_train)). See "grouped evaluation" in
    # quantiles.jl for why this gives the same quantiles as sorting every occurrence.
    if weighted
        wsum = zeros(Float64, n_train)              # summed occurrence weight
        mmin = fill(typemax(Int32), n_train)        # smallest leaf size -> largest weight
        mmax = zeros(Int32, n_train)                # largest leaf size -> smallest weight
        touched = Int[]
        groups = _WGroup[]
        pfirst = Float64[]
        plast = Float64[]
        for s in lo:hi
            if !_load_row!(x_buf, X, s)                 # non-finite feature -> NaN row
                _nan_row!(out, s)
                mean_out === nothing || (@inbounds mean_out[s] = NaN)
                continue
            end
            msum = 0.0
            n_nonempty = 0
            for t in 1:T
                lid = _find_leaf_id(flat_trees[t], x_buf)
                L = @inbounds leaf_indices[t][lid]
                m = length(L)
                m == 0 && continue
                if mean_out !== nothing
                    msum += @inbounds leaf_means[t][lid]
                    n_nonempty += 1
                end
                w = 1.0 / (T * m)
                m32 = Int32(m)
                @inbounds for i in L
                    wsum[i] == 0.0 && push!(touched, i)
                    wsum[i] += w
                    m32 < mmin[i] && (mmin[i] = m32)
                    m32 > mmax[i] && (mmax[i] = m32)
                end
            end
            if mean_out !== nothing
                @inbounds mean_out[s] = n_nonempty == 0 ? NaN : msum / n_nonempty
            end
            empty!(groups)
            @inbounds for i in touched
                push!(groups, (y_train[i], wsum[i], 1.0 / (T * mmax[i]), 1.0 / (T * mmin[i])))
                wsum[i] = 0.0
                mmin[i] = typemax(Int32)
                mmax[i] = Int32(0)
            end
            empty!(touched)
            _weighted_quantiles_from_groups!(out, s, groups, pfirst, plast, qs, interpolation)
        end
    else
        cnt = zeros(Int32, n_train)                 # occurrence count per training sample
        touched = Int[]
        groups = Tuple{Float64,Int}[]
        cend = Int[]
        for s in lo:hi
            if !_load_row!(x_buf, X, s)                 # non-finite feature -> NaN row
                _nan_row!(out, s)
                mean_out === nothing || (@inbounds mean_out[s] = NaN)
                continue
            end
            ysum = 0.0
            ntotal = 0
            for t in 1:T
                lid = _find_leaf_id(flat_trees[t], x_buf)
                L = @inbounds leaf_indices[t][lid]
                m = length(L)
                m == 0 && continue
                if mean_out !== nothing
                    ysum += @inbounds leaf_means[t][lid] * m
                end
                ntotal += m
                @inbounds for i in L
                    cnt[i] == 0 && push!(touched, i)
                    cnt[i] += Int32(1)
                end
            end
            if mean_out !== nothing
                @inbounds mean_out[s] = ntotal == 0 ? NaN : ysum / ntotal
            end
            empty!(groups)
            @inbounds for i in touched
                push!(groups, (y_train[i], Int(cnt[i])))
                cnt[i] = Int32(0)
            end
            empty!(touched)
            _unweighted_quantiles_from_groups!(out, s, groups, cend, qs, interpolation)
        end
    end
    return nothing
end

function _predict_mean_chunk!(
    out::Vector{Float64},
    lo::Int,
    hi::Int,
    fr::QRFitResult,
    X::AbstractMatrix{<:Real},
    weighted::Bool,
)
    T = length(fr.flat_trees)
    p = fr.n_features
    x_buf = Vector{Float64}(undef, p)
    flat_trees = fr.flat_trees
    leaf_means = fr.leaf_means

    if weighted
        for s in lo:hi
            if !_load_row!(x_buf, X, s)                 # non-finite feature -> NaN
                @inbounds out[s] = NaN
                continue
            end
            msum = 0.0
            n_nonempty = 0
            for t in 1:T
                lid = _find_leaf_id(flat_trees[t], x_buf)
                mu = @inbounds leaf_means[t][lid]
                isnan(mu) && continue
                msum += mu
                n_nonempty += 1
            end
            @inbounds out[s] = n_nonempty == 0 ? NaN : msum / n_nonempty
        end
    else
        leaf_indices = fr.leaf_indices
        for s in lo:hi
            if !_load_row!(x_buf, X, s)                 # non-finite feature -> NaN
                @inbounds out[s] = NaN
                continue
            end
            ysum = 0.0
            ntotal = 0
            for t in 1:T
                lid = _find_leaf_id(flat_trees[t], x_buf)
                m = @inbounds length(leaf_indices[t][lid])
                m == 0 && continue
                ysum += @inbounds leaf_means[t][lid] * m
                ntotal += m
            end
            @inbounds out[s] = ntotal == 0 ? NaN : ysum / ntotal
        end
    end
    return nothing
end

"""
    predict_quantiles(fr::QRFitResult, X;
                      quantiles=fr.quantiles,
                      interpolation=fr.interpolation,
                      weighted=fr.weighted) -> Matrix{Float64}

For each row of `X` (one sample per row), compute the requested conditional
quantiles from the fitted forest. Returns a `(n_samples, n_quantiles)` matrix whose
column `j` holds `quantiles[j]` for every sample.

`fr` is a [`QRFitResult`](@ref) — the value returned by the standalone `fit!`, or
`mach.fitresult` from an MLJ machine. Taking the fit result directly (rather than
the machine) keeps this function usable without MLJ loaded; when MLJBase *is* loaded
you can also pass the machine itself (see below).

`X` may be any `AbstractMatrix` of reals (rows = samples) or a Tables.jl table such as
a `DataFrame`, which is converted internally — no manual `Float64.(MLJ.matrix(X))`
needed. With MLJBase loaded, `predict_quantiles(mach, Xnew)` works directly on a
fitted machine.

# Keyword arguments
- `quantiles`: iterable of quantiles to compute, each in `[0, 1]`. Defaults to the
  quantiles the model was configured with, but any set can be requested from the same
  fitted forest.
- `interpolation`: one of `:linear` (default), `:lower`, `:higher`, `:midpoint`,
  `:nearest` — how to interpolate between bracketing leaf values.
- `weighted`: `true` (default) uses Meinshausen-exact weights — each in-bag leaf
  occurrence gets weight `1 / (T * m_t)`, where `T` is the number of trees and `m_t`
  the query's leaf size in tree `t`. `false` pools all leaf values with equal weight
  (faster, skipping weight bookkeeping, but only equal to the exact result when leaf
  sizes are uniform).

# Input checks and `NaN` rows
- If `fr` was fitted on a table, a table `X` must have the same column names in the same
  order, otherwise an `ArgumentError` is thrown (a plain matrix is taken as-is).
- A row with any non-finite feature (`NaN`, `Inf`, e.g. raster nodata) yields `NaN` for
  every quantile of that row. Other rows are unaffected.
- A sample that reaches a leaf with no in-bag training members in *every* tree also
  yields `NaN` (rare; typically only with tiny forests or extreme subsampling).

# Example — prediction intervals
```julia
result = QuantileRandomForests.fit!(model, Xtrain, ytrain)
qs = predict_quantiles(result, Xtest; quantiles=[0.05, 0.5, 0.95])
lower, median, upper = qs[:, 1], qs[:, 2], qs[:, 3]
# 90% prediction interval is [lower, upper]; coverage ≈ mean(lower .<= ytest .<= upper)
```

# Performance
Samples are split into contiguous chunks, one `Threads.@spawn`ed task per chunk (when
multiple threads and rows are available). Each task owns reusable scratch buffers and
copies each query row into an L1-contiguous buffer, traverses [`FlatTree`](@ref) routing
arrays, and sorts gathered values **once per sample** for all requested quantiles.

See also [`predict_mean_and_quantiles`](@ref), [`predict_mean`](@ref),
[`predict_median`](@ref), [`QuantileRandomForestRegressor`](@ref).
"""
function predict_quantiles(
    fr::QRFitResult,
    X::AbstractMatrix{<:Real};
    quantiles = fr.quantiles,
    interpolation::Symbol = fr.interpolation,
    weighted::Bool = fr.weighted,
)
    ns = _validate_predict_args(fr, X)
    qs = _validate_quantile_args(quantiles, interpolation)
    nq = length(qs)
    out = Matrix{Float64}(undef, ns, nq)
    (ns == 0 || nq == 0) && return out

    nchunks = max(1, min(Threads.nthreads(), ns))
    if nchunks == 1
        _predict_chunk!(out, nothing, 1, ns, fr, X, qs, interpolation, weighted)
    else
        chunk = cld(ns, nchunks)
        @sync for lo in 1:chunk:ns
            hi = min(lo + chunk - 1, ns)
            Threads.@spawn _predict_chunk!(
                out, nothing, lo, hi, fr, X, qs, interpolation, weighted,
            )
        end
    end

    return out
end

# Table input (DataFrame, NamedTuple of columns, …) or non-Real matrix: check column names
# against the training table, convert, then dispatch above.
# Dispatch note: the `AbstractMatrix{<:Real}` method above is strictly more specific,
# so real matrices never reach this one.
predict_quantiles(fr::QRFitResult, X; kwargs...) =
    predict_quantiles(fr, _prepare_X(fr, X); kwargs...)

"""
    predict_median(fr::QRFitResult, X;
                   interpolation=fr.interpolation,
                   weighted=fr.weighted) -> Vector{Float64}

Convenience wrapper that predicts only the median (`q = 0.5`) and returns a plain
vector (one value per row of `X`). Equivalent to
`vec(predict_quantiles(fr, X; quantiles=(0.5,), interpolation, weighted))`. This is what
MLJ `predict` returns by default.

`X` accepts the same inputs as [`predict_quantiles`](@ref) — a real `AbstractMatrix`
or a Tables.jl table.

# Example
```julia
result = QuantileRandomForests.fit!(model, X, y)
ŷ = predict_median(result, Xtest)
```
See also [`predict_quantiles`](@ref), [`predict_mean`](@ref).
"""
function MMI.predict_median(
    fr::QRFitResult,
    X::AbstractMatrix{<:Real};
    interpolation::Symbol = fr.interpolation,
    weighted::Bool = fr.weighted,
)
    return vec(predict_quantiles(
        fr, X; quantiles = (0.5,), interpolation = interpolation, weighted = weighted,
    ))
end

MMI.predict_median(fr::QRFitResult, X; kwargs...) =
    MMI.predict_median(fr, _prepare_X(fr, X); kwargs...)

"""
    predict_mean(fr::QRFitResult, X; weighted=fr.weighted) -> Vector{Float64}

Predict the conditional mean `E[Y | X = x]` for each row of `X` using the precomputed
leaf means stored in `fr`.

When `weighted = true` (default), this computes the exact Meinshausen-weighted mean
`(1 / T) * sum_t mean(leaf_t(x))` — identical to a standard random forest built on the
same trees. When `weighted = false`, it computes the pooled average across all in-bag leaf
members.

Because `predict_mean` traverses each tree in `O(T * depth)` without gathering leaf
indices or sorting, it is much faster than quantile prediction when only the conditional
mean is needed.

Input checks match [`predict_quantiles`](@ref): table columns must match the training
table, and rows with any non-finite feature yield `NaN`.

See also [`predict_mean_and_quantiles`](@ref), [`predict_quantiles`](@ref),
[`predict_median`](@ref).
"""
function MMI.predict_mean(
    fr::QRFitResult,
    X::AbstractMatrix{<:Real};
    weighted::Bool = fr.weighted,
)
    ns = _validate_predict_args(fr, X)
    out = Vector{Float64}(undef, ns)
    ns == 0 && return out

    nchunks = max(1, min(Threads.nthreads(), ns))
    if nchunks == 1
        _predict_mean_chunk!(out, 1, ns, fr, X, weighted)
    else
        chunk = cld(ns, nchunks)
        @sync for lo in 1:chunk:ns
            hi = min(lo + chunk - 1, ns)
            Threads.@spawn _predict_mean_chunk!(out, lo, hi, fr, X, weighted)
        end
    end
    return out
end

MMI.predict_mean(fr::QRFitResult, X; kwargs...) =
    MMI.predict_mean(fr, _prepare_X(fr, X); kwargs...)

"""
    predict_mean_and_quantiles(fr::QRFitResult, X;
                               quantiles=fr.quantiles,
                               interpolation=fr.interpolation,
                               weighted=fr.weighted) -> (; mean, quantiles)

Compute both the conditional mean (`Vector{Float64}`) and conditional quantiles
(`Matrix{Float64}`) in a **single tree-traversal pass** over the forest.

Returns a named tuple `(mean = ..., quantiles = ...)`, supporting both field access
(`res.mean`, `res.quantiles`) and destructuring (`μ, qs = predict_mean_and_quantiles(...)`).
Results match calling [`predict_mean`](@ref) and [`predict_quantiles`](@ref) separately,
including the input checks and `NaN` rows for non-finite features.

# Example
```julia
result = QuantileRandomForests.fit!(model, Xtrain, ytrain)
μ, qs = predict_mean_and_quantiles(result, Xtest; quantiles=[0.05, 0.5, 0.95])
```

See also [`predict_mean`](@ref), [`predict_quantiles`](@ref), [`predict_median`](@ref).
"""
function predict_mean_and_quantiles(
    fr::QRFitResult,
    X::AbstractMatrix{<:Real};
    quantiles = fr.quantiles,
    interpolation::Symbol = fr.interpolation,
    weighted::Bool = fr.weighted,
)
    ns = _validate_predict_args(fr, X)
    qs = _validate_quantile_args(quantiles, interpolation)
    nq = length(qs)
    q_out = Matrix{Float64}(undef, ns, nq)
    ns == 0 && return (mean = Float64[], quantiles = q_out)
    nq == 0 && return (mean = MMI.predict_mean(fr, X; weighted = weighted), quantiles = q_out)

    mean_out = Vector{Float64}(undef, ns)
    nchunks = max(1, min(Threads.nthreads(), ns))
    if nchunks == 1
        _predict_chunk!(q_out, mean_out, 1, ns, fr, X, qs, interpolation, weighted)
    else
        chunk = cld(ns, nchunks)
        @sync for lo in 1:chunk:ns
            hi = min(lo + chunk - 1, ns)
            Threads.@spawn _predict_chunk!(
                q_out, mean_out, lo, hi, fr, X, qs, interpolation, weighted,
            )
        end
    end
    return (mean = mean_out, quantiles = q_out)
end

predict_mean_and_quantiles(fr::QRFitResult, X; kwargs...) =
    predict_mean_and_quantiles(fr, _prepare_X(fr, X); kwargs...)
