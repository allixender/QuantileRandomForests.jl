"""
    weighted_quantile(vals, wts, q; method=:linear) -> Float64

Weighted quantile of `vals` with (non-negative) weights `wts` at `q ∈ [0, 1]`.

Adapted from scikit-garden's `weighted_percentile` (Hazen-type plotting position,
`cumw - w/2`). Reduces to a standard percentile when weights are equal. This
intentionally differs slightly from numpy's type-7 quantile; it matches the
reference QRF implementations.

`method` controls interpolation between the two bracketing sorted values:
- `:linear`   — `lo + frac * (hi - lo)`
- `:lower`    — `lo`
- `:higher`   — `hi`
- `:midpoint` — `(lo + hi) / 2`
- `:nearest`  — `lo` if `frac < 0.5` else `hi`

Returns `NaN` for empty input or non-positive total weight. This is the primitive
the forest uses internally; it is exported for direct use and testing.

# Examples
```julia
julia> weighted_quantile([1.0, 2, 3, 4], [1.0, 1, 1, 1], 0.5)   # equal weights
2.5

julia> weighted_quantile([10.0, 20.0], [1.0, 3.0], 0.5)         # 20.0 carries 3x weight
17.5

julia> weighted_quantile([1.0, 2, 3, 4], ones(4), 0.9; method=:higher)
4.0
```
"""
function weighted_quantile(vals::AbstractVector{<:Real}, wts::AbstractVector{<:Real},
                           q::Real; method::Symbol=:linear)
    n = length(vals)
    n == 0 && return NaN
    n == 1 && return float(vals[1])

    perm = sortperm(vals)
    v = @inbounds vals[perm]
    w = @inbounds wts[perm]

    cumw = cumsum(w)
    total = cumw[end]
    total <= 0 && return NaN

    # Normalized plotting positions in (0, 1).
    p = (cumw .- w ./ 2) ./ total

    start = searchsortedlast(p, q)      # largest k with p[k] <= q; 0 if none
    start == n && return float(v[end])
    start == 0 && return float(v[1])

    @inbounds begin
        lo = float(v[start]); hi = float(v[start + 1])
        method === :lower    && return lo
        method === :higher   && return hi
        method === :midpoint && return (lo + hi) / 2
        denom = p[start + 1] - p[start]
        frac = denom == 0 ? 0.0 : (q - p[start]) / denom
        method === :nearest && return frac < 0.5 ? lo : hi
        return lo + frac * (hi - lo)    # :linear
    end
end

const INTERPOLATION_METHODS = (:linear, :lower, :higher, :midpoint, :nearest)
