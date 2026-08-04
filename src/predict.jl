"""
    predict_quantiles(fr::QRFitResult, X::Matrix{Float64};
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
- `quantiles`: quantiles to compute, each in `[0, 1]`. Defaults to the quantiles the
  model was configured with, but any set can be requested from the same fitted forest.
- `interpolation`: one of `:linear` (default), `:lower`, `:higher`, `:midpoint`,
  `:nearest` — how to interpolate between bracketing leaf values.
- `weighted`: `true` (default) uses Meinshausen-exact weights — each in-bag leaf
  occurrence gets weight `1 / (T * m_t)`, where `T` is the number of trees and `m_t`
  the query's leaf size in tree `t`. `false` pools all leaf values with equal weight
  (faster, but only equal to the exact result when leaf sizes are uniform).

A sample that reaches a leaf with no in-bag training members in *every* tree yields
`NaN` for that row (rare; typically only with tiny forests or extreme subsampling).

# Example — prediction intervals
```julia
result = QuantileRandomForests.fit!(model, Xtrain, ytrain)
qs = predict_quantiles(result, Xtest; quantiles=[0.05, 0.5, 0.95])
lower, median, upper = qs[:, 1], qs[:, 2], qs[:, 3]
# 90% prediction interval is [lower, upper]; coverage ≈ mean(lower .<= ytest .<= upper)
```

# Performance
Samples are split into contiguous chunks, one `Threads.@spawn`ed task per chunk. Each
task owns a reusable `(values, weights)` buffer pair (no per-sample heap allocation);
each leaf lookup is a single `objectid` hash plus a direct vector index.

See also [`predict_median`](@ref), [`QuantileRandomForestRegressor`](@ref).
"""
function predict_quantiles(
    fr::QRFitResult,
    X::AbstractMatrix{<:Real};
    quantiles::AbstractVector{<:Real} = fr.quantiles,
    interpolation::Symbol = fr.interpolation,
    weighted::Bool = fr.weighted,
)
    ns = size(X, 1)
    nq = length(quantiles)
    T  = length(fr.trees)
    out = Matrix{Float64}(undef, ns, nq)

    # Split the samples into contiguous chunks, one task each. Buffers are allocated
    # *inside* the task, so they are owned by it: `threadid()` must never be used to
    # index shared buffers — a task may migrate between threads, and `threadid()` can
    # exceed `nthreads()` when Julia is started with an interactive pool (`-t N,M`).
    nchunks = max(1, min(Threads.nthreads(), ns))
    chunk = cld(ns, nchunks)

    @sync for lo in 1:chunk:ns
        hi = min(lo + chunk - 1, ns)
        Threads.@spawn begin
            vb = Float64[]
            wb = Float64[]
            for s in lo:hi
                x = view(X, s, :)
                empty!(vb); empty!(wb)

                for t in 1:T
                    leaf = _find_leaf(fr.trees[t].node, x)
                    id = get(fr.leaf_id_maps[t], objectid(leaf), 0)
                    id == 0 && continue
                    L = fr.leaf_indices[t][id]
                    m = length(L)
                    m == 0 && continue
                    w = weighted ? 1.0 / (T * m) : 1.0
                    @inbounds for i in L
                        push!(vb, fr.y_train[i])
                        push!(wb, w)
                    end
                end

                if isempty(vb)
                    @inbounds for j in 1:nq
                        out[s, j] = NaN
                    end
                else
                    @inbounds for (j, q) in enumerate(quantiles)
                        out[s, j] = weighted_quantile(vb, wb, q; method=interpolation)
                    end
                end
            end
        end
    end

    return out
end

# Table input (DataFrame, NamedTuple of columns, …): convert, then dispatch above.
# Dispatch note: the `AbstractMatrix{<:Real}` method above is strictly more specific,
# so matrices never reach this one.
predict_quantiles(fr::QRFitResult, X; kwargs...) =
    predict_quantiles(fr, _matrix64(X); kwargs...)

"""
    predict_median(fr::QRFitResult, X) -> Vector{Float64}

Convenience wrapper that predicts only the median (`q = 0.5`) and returns a plain
vector (one value per row of `X`). Equivalent to
`predict_quantiles(fr, X; quantiles=[0.5])[:, 1]`. This is what the MLJ `predict`
returns by default.

`X` accepts the same inputs as [`predict_quantiles`](@ref) — a real `AbstractMatrix`
or a Tables.jl table.

# Example
```julia
result = QuantileRandomForests.fit!(model, X, y)
ŷ = predict_median(result, Xtest)
```
See also [`predict_quantiles`](@ref).
"""
predict_median(fr::QRFitResult, X::AbstractMatrix{<:Real}) =
    predict_quantiles(fr, X; quantiles=[0.5])[:, 1]

predict_median(fr::QRFitResult, X) = predict_median(fr, _matrix64(X))
